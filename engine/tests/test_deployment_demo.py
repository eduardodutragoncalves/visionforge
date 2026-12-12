"""Check GPU worker reservation without requiring a CUDA device."""

import json
from io import BytesIO
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Lock
from time import monotonic, sleep
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

pytest.importorskip("cv2")
pytest.importorskip("flask")
np = pytest.importorskip("numpy")

from engine.runners import deployment_demo  # noqa: E402
from engine.runners.deployment_rules import BoxStyle, InferenceRules, RulesStore, draw_label, draw_outline  # noqa: E402


class DummyRuntimes:
    devices = {device: {"id": device, "label": device} for device in ("cpu", "cuda:0", "cuda:1")}

    @staticmethod
    def get(device, worker):
        return SimpleNamespace(device=device, worker=worker)

    @classmethod
    def load(cls, slots, sample=None, progress=None, confidence=deployment_demo.DEFAULT_CONFIDENCE):
        return [cls.get(*slot) for slot in slots]

    @staticmethod
    def discard(slots):
        pass


def await_jobs(jobs, ids):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        snapshots = jobs.snapshot(ids)
        if all(job["status"] in {"completed", "failed"} for job in snapshots.values()):
            return snapshots
        sleep(0.01)
    pytest.fail(f"Jobs still active: {snapshots}")


def test_image_queue_spreads_workers_across_selected_gpus(tmp_path, monkeypatch):
    gate = Event()
    started = SimpleQueue()
    jobs = deployment_demo.InferenceJobs(tmp_path / "uploads", tmp_path / "outputs", DummyRuntimes)

    def annotate(runtime, source, output, confidence, box_area, *, rules):
        started.put(runtime)
        assert gate.wait(5)
        output.write_text(f"{runtime.device}/{runtime.worker}/{confidence}")

    monkeypatch.setattr(deployment_demo, "annotate_image", annotate)
    ids = []
    try:
        for confidence in (0, 0.25, 0.5, 0.75, 1):
            info = jobs.submit("frame.jpg", BytesIO(b"image"), ("cuda:0", "cuda:1"), workers_per_gpu=2,
                               confidence=confidence)
            ids.append(info["id"])
        for _ in range(4):
            started.get(timeout=5)
        snapshots = jobs.snapshot(ids)
        assert [item["status"] for item in snapshots.values()] == ["processing"] * 4 + ["queued"]
        assert [snapshots[item]["devices"] for item in ids[:4]] == [["cuda:0"], ["cuda:1"], ["cuda:0"], ["cuda:1"]]
    finally:
        gate.set()
        finished = await_jobs(jobs, ids)
    assert {job["status"] for job in finished.values()} == {"completed"}
    assert {(jobs.outputs / finished[item]["output_url"].split("/")[-1]).read_text() for item in ids[:4]} == {
        "cuda:0/0/0.0", "cuda:1/0/0.25", "cuda:0/1/0.5", "cuda:1/1/0.75",
    }
    assert finished[ids[-1]]["confidence"] == 1
    assert (jobs.outputs / finished[ids[-1]]["output_url"].split("/")[-1]).read_text().endswith("/1.0")


def test_video_can_reserve_multiple_workers_on_one_gpu(tmp_path, monkeypatch):
    gate = Event()
    started = Event()
    jobs = deployment_demo.InferenceJobs(tmp_path / "uploads", tmp_path / "outputs", DummyRuntimes)

    def annotate(runtimes, source, output, update, confidence, box_area, *, rules, annotations_path):
        assert [(runtime.device, runtime.worker) for runtime in runtimes] == [("cuda:1", 0), ("cuda:1", 1)]
        started.set()
        assert gate.wait(5)
        result = output.with_suffix(".webm")
        result.write_bytes(b"annotated")
        return result

    monkeypatch.setattr(deployment_demo, "annotate_video", annotate)
    job_id = jobs.submit("clip.mp4", BytesIO(b"video"), ("cuda:1",), split_video=True, workers_per_gpu=2)["id"]
    try:
        assert started.wait(5)
        info = jobs.snapshot([job_id])[job_id]
        assert info["workers"] == 2
        assert info["devices"] == ["cuda:1"]
    finally:
        gate.set()
        finished = await_jobs(jobs, [job_id])
    assert finished[job_id]["status"] == "completed"


@pytest.mark.parametrize("device,workers", [("cuda:0", "0"), ("cuda:0", "17"), ("cuda:0", "2.5"), ("cpu", "2")])
def test_invalid_worker_counts_are_rejected_before_upload(tmp_path, device, workers):
    app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes)
    with app.test_client() as client:
        response = client.post(f"/api/jobs?filename=frame.jpg&device={device}&workers_per_gpu={workers}",
                               data=b"image", content_type="application/octet-stream")
    assert response.status_code == 400
    assert not list((tmp_path / "demo_uploads").iterdir())


@pytest.mark.parametrize("confidence", ["-0.01", "1.01", "NaN", "inf", "invalid", ""])
def test_invalid_confidence_is_rejected_before_upload(tmp_path, confidence):
    app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes)
    with app.test_client() as client:
        response = client.post("/api/jobs", query_string={"filename": "frame.jpg", "conf": confidence},
                               data=b"image", content_type="application/octet-stream")
    assert response.status_code == 400
    assert "Confidence" in response.json["error"]
    assert not list((tmp_path / "demo_uploads").iterdir())


@pytest.mark.parametrize("fields,expected", [({}, 0.25), ({"conf": "0"}, 0), ({"conf": "1"}, 1)])
def test_multipart_job_reports_filters(tmp_path, monkeypatch, fields, expected):
    app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes)
    monkeypatch.setattr(deployment_demo, "annotate_image", lambda *args, **kwargs: None)
    with app.test_client() as client:
        assert client.get("/api/jobs").json["default_confidence"] == 0.25
        response = client.post("/api/jobs", data={"file": (BytesIO(b"image"), "frame.jpg"),
                                                 "min_box_area": "0.05", "max_box_area": "0.15", **fields})
        assert response.status_code == 202
        job_id = response.json["id"]
        assert response.json["confidence"] == expected
        job = client.get(f"/api/jobs/{job_id}").json
        assert (job["confidence"], job["min_box_area"], job["max_box_area"]) == (expected, 0.05, 0.15)


@pytest.mark.parametrize("limits", [("0.15", "0.05"), ("-0.1", "1"), ("0", "1.01"), ("nan", "1"), ("", "1")])
def test_invalid_box_limits_are_rejected_before_upload(tmp_path, limits):
    app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes)
    with app.test_client() as client:
        response = client.post("/api/jobs", query_string={"filename": "frame.jpg",
                                                         "min_box_area": limits[0], "max_box_area": limits[1]},
                               data=b"image", content_type="application/octet-stream")
    assert response.status_code == 400
    assert "Bounding-box area" in response.json["error"]
    assert not list((tmp_path / "demo_uploads").iterdir())


def test_classification_uses_confidence_without_box_area_controls(tmp_path):
    app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes, model_task="classify")
    with app.test_client() as client:
        assert not client.get("/api/jobs").json["box_area_filter"]
        assert 'id="area-picker"' not in client.get("/").get_data(as_text=True)
        response = client.post("/api/jobs", data={"file": (BytesIO(b"image"), "frame.jpg"), "min_box_area": "0.05"})
        assert response.status_code == 400

    result = SimpleNamespace(orig_img=np.zeros((10, 10, 3), np.uint8), plot=lambda: "plotted", names={0: "example"},
                             probs=SimpleNamespace(top5=[0], top5conf=np.array([0.8])))
    assert deployment_demo.plot_result(result, 0.8, deployment_demo.DEFAULT_BOX_AREA) == ("plotted", True)
    annotated, matched = deployment_demo.plot_result(result, 0.9, deployment_demo.DEFAULT_BOX_AREA)
    assert annotated is result.orig_img and not matched


def test_forwarded_job_keeps_the_filters_and_timeline(tmp_path, monkeypatch):
    from flask import Flask, send_from_directory

    outputs = tmp_path / "remote" / "server_outputs"
    server = Flask(__name__)
    deployment_demo.register_job_routes(server, outputs.parent / "server_uploads", outputs, DummyRuntimes)
    stored = RulesStore(tmp_path)
    stored.write(InferenceRules.parse({"classes": {"1": {"confidence": 0.4, "box_style": {"shape": "corners"}}}}))
    timeline = {"fps": 10, "frames": 2, "matched_frames": 1, "ranges": [[1, 2]]}

    @server.get("/outputs/<filename>")
    def download(filename):
        return send_from_directory(outputs, filename)

    def annotate(runtimes, source, output, update, confidence, box_area, *, rules, annotations_path):
        assert confidence == 0.7 and box_area == deployment_demo.BoxArea(0.05, 0.15)
        assert rules.candidate_confidence == 0.4 and rules.classes[1]["box_style"]["shape"] == "corners"
        update(frames=2, total_frames=2, timeline=timeline,
               class_index=[{"class_id": 1, "class_name": "Goalkeeper", "ranges": [[1, 2]]}])
        annotations_path.write_text(json.dumps({"frame": 1, "boxes": [[1, 0.25, 0.25, 0.5, 0.5]]}) + "\n")
        output = output.with_suffix(".mp4")
        output.write_bytes(b"annotated")
        return output

    monkeypatch.setattr(deployment_demo, "annotate_video", annotate)
    from threading import Thread

    from werkzeug.serving import make_server

    http = make_server("127.0.0.1", 0, server, threaded=True)
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes, server_url=f"http://127.0.0.1:{http.server_port}",
                                              rules_store=stored)
        with app.test_client() as client:
            queued = client.post("/api/jobs?filename=clip.mp4&conf=0.7&min_box_area=0.05&max_box_area=0.15",
                                 data=b"video", content_type="application/octet-stream")
            assert queued.status_code == 202
            deadline = monotonic() + 5
            while monotonic() < deadline:
                job = client.get(f"/api/jobs/{queued.json['id']}").json
                if job["status"] in {"completed", "failed"}:
                    break
                sleep(0.01)
            assert job["status"] == "completed", job
            assert job["timeline"] == timeline
            assert job["applied_filters"]["classes"][0]["max_box_area"] == 0.15
            assert client.get(job["output_url"]).data == b"annotated"
            assert job["clip_classes"] == [{"class_id": 1, "class_name": "Goalkeeper", "matched_frames": 1}]
            assert job["clip_yolo"] is True
            assert not list((outputs.parent / "server_uploads").glob("*.mp4"))
            assert (tmp_path / "demo_uploads" / f"{job['id']}.mp4").read_bytes() == b"video"
            annotations = client.get(f"/api/jobs/{job['id']}/class-index/annotations")
            assert json.loads(annotations.data) == {"frame": 1, "boxes": [[1, 0.25, 0.25, 0.5, 0.5]]}
    finally:
        http.shutdown()
        thread.join()
        http.server_close()


@pytest.mark.parametrize("api_url", [None, "http://127.0.0.1:43170"])
def test_integration_guide_uses_the_current_demo_and_prediction_addresses(tmp_path, api_url):
    app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes, api_url=api_url)
    prediction_address = api_url or "http://127.0.0.1:8090"
    with app.test_client() as client:
        dashboard = client.get("/", base_url="http://127.0.0.1:43171").get_data(as_text=True)
        assert "Integrate this deployment" in dashboard
        assert f"{prediction_address}/predict" in dashboard
        assert "http://127.0.0.1:43171/api/jobs/JOB_ID" in dashboard
        assert ("python inference_server.py --host" in dashboard) == (api_url is None)
        monitor = client.get("/?job=" + "a" * 32).get_data(as_text=True)
        assert "<body data-monitor>" in monitor
        assert "Back to demo" in monitor


@pytest.mark.parametrize("shape,marked,clear", [
    ("rectangle", (50, 20), (40, 40)), ("rounded", (50, 20), (20, 20)),
    ("ellipse", (50, 20), (20, 20)), ("corners", (25, 20), (50, 20)),
])
def test_class_box_shapes_render_in_the_requested_color(shape, marked, clear):
    image = np.zeros((100, 100, 3), np.uint8)
    draw_outline(image, (20, 20, 80, 80), {"shape": shape, "color": "#ff0000", "thickness": 2})
    assert image[marked[1], marked[0]].tolist() == [0, 0, 255]
    assert not image[clear[1], clear[0]].any()


def test_label_fonts_change_the_rendered_text_and_default_to_compact_size():
    style = BoxStyle.parse({"shape": "ellipse"})
    assert (style.font_family, style.font_size) == ("sans", 18)
    boxes = (32, 100, 65, 130)
    small, large, serif = (np.zeros((160, 360, 3), np.uint8) for _ in range(3))
    for image, family, size in ((small, "sans", 12), (large, "sans", 30), (serif, "serif", 30)):
        draw_label(image, boxes, "goleirão 0.75", (0, 216, 255), {"font_family": family, "font_size": size})
    assert np.count_nonzero(large) > 3 * np.count_nonzero(small)
    assert not np.array_equal(large, serif)
    assert not large[100:].any(), "the label should sit above the box when space permits"
    for invalid in ({"font_family": "unknown"}, {"font_size": 0}, {"font_size": 97}, {"font_size": True}):
        with pytest.raises(ValueError, match="label font|Label size"):
            BoxStyle.parse(invalid)


def test_saved_class_rules_apply_to_the_demo_and_prediction_api(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.engine.results import Results

    names = {0: "Goalkeeper", 1: "Ball"}
    (tmp_path / "model.json").write_text(json.dumps({"classes": names}), encoding="utf-8")
    frame = np.zeros((100, 100, 3), np.uint8)
    _, encoded = deployment_demo.cv2.imencode(".jpg", frame)
    raw = torch.tensor([
        [10, 10, 60, 30, 0.60, 0],  # 10%, allowed by the class's lower confidence.
        [10, 10, 60, 40, 0.95, 0],  # 15%, above the class's maximum.
        [10, 10, 30, 30, 0.95, 0],  # 4%, below the inherited minimum.
        [20, 35, 60, 85, 0.85, 1],  # 20%, allowed by the class's higher maximum.
        [20, 35, 40, 85, 0.85, 1],  # 10%, below the class's minimum.
        [20, 35, 60, 85, 0.65, 1],  # 20%, below the inherited confidence.
    ])
    confidences = []

    class Runtime:
        device = "cpu"

        def predict(self, source, conf, **kwargs):
            confidences.append(conf)
            return [Results(frame, "frame.jpg", names, boxes=raw[raw[:, 4] >= conf])]

    class Runtimes(DummyRuntimes):
        @classmethod
        def get(cls, device, worker):
            return Runtime()

    demo = deployment_demo.create_demo_app(tmp_path, Runtimes, model_task="detect").test_client()
    config = {
        "defaults": {"confidence": 0.7, "min_box_area": 0.05, "max_box_area": 0.15},
        "classes": {
            "0": {"confidence": 0.4, "max_box_area": 0.12,
                  "box_style": {"shape": "ellipse", "color": "#ff0000", "thickness": 3, "label": False,
                                "font_family": "serif", "font_size": 16}},
            "1": {"min_box_area": 0.15, "max_box_area": 0.35,
                  "box_style": {"shape": "corners", "color": "#00ff00", "thickness": 3, "label": False,
                                "font_family": "mono", "font_size": 24}},
        },
    }
    assert demo.get("/api/inference-settings").json["classes"] == [{"id": key, "name": name} for key, name in names.items()]
    fonts = demo.get("/api/inference-settings").json["label_fonts"]
    assert demo.get("/fonts/" + fonts["serif"]["file"]).data.startswith(b"\x00\x01\x00\x00")
    assert demo.put("/api/inference-settings", json=config, headers={"Origin": "https://other.invalid"}).status_code == 403
    assert demo.put("/api/inference-settings", json={"classes": {"9": {"confidence": 0.3}}}).status_code == 400
    saved = demo.put("/api/inference-settings", json=config)
    assert saved.status_code == 200 and saved.json["settings"] == config

    # A separate Flask app reads the persisted file rather than the demo's state.
    api = deployment_demo.create_inference_app(tmp_path, Runtimes, Runtime, "detect").test_client()
    result = api.post("/predict", data={"file": (BytesIO(encoded.tobytes()), "frame.jpg")})
    assert result.status_code == 200, result.json
    assert [(p["class_id"], p["box_style"]["shape"]) for p in result.json["predictions"]] == [(1, "corners"), (0, "ellipse")]
    assert [(p["box_style"]["font_family"], p["box_style"]["font_size"]) for p in result.json["predictions"]] == [
        ("mono", 24), ("serif", 16),
    ]
    assert [p["box_area_ratio"] for p in result.json["predictions"]] == pytest.approx([0.2, 0.1])
    assert result.json["applied_filters"]["classes"][0] == {
        "class_id": 0, "class_name": "Goalkeeper", "confidence": 0.4, "min_box_area": 0.05, "max_box_area": 0.12,
    }
    assert confidences == [0.4]
    annotated = deployment_demo.cv2.imdecode(np.frombuffer(api.get(result.json["output_url"]).data, np.uint8), 1)
    assert int(annotated[10, 35, 2]) > 150 and int(annotated[35, 24, 1]) > 150
    upload = demo.post("/api/jobs", data={"file": (BytesIO(encoded.tobytes()), "frame.jpg")})
    assert upload.status_code == 202 and upload.json["class_rules"] == 2
    config["classes"]["0"]["max_box_area"] = 0.08
    assert demo.put("/api/inference-settings", json=config).status_code == 200
    deadline = monotonic() + 5
    while monotonic() < deadline:
        job = demo.get(f"/api/jobs/{upload.json['id']}").json
        if job["status"] in {"completed", "failed"}:
            break
        sleep(0.01)
    assert job["status"] == "completed", job
    assert job["applied_filters"] == result.json["applied_filters"]
    assert demo.get(job["output_url"]).data == api.get(result.json["output_url"]).data


class FrameRuntime:
    """Stand-in predictor that fails if two threads use it at once."""

    def __init__(self):
        self.busy = Lock()
        self.calls = 0
        self.confidences = set()

    def predict(self, source, **kwargs):
        assert self.busy.acquire(blocking=False), "runtime used by two threads at once"
        try:
            self.calls += 1
            self.confidences.add(kwargs["conf"])
            sleep(0.002 * (int(source[0, 0, 0]) % 3))  # Uneven latency would reorder a naive pool.
            return [SimpleNamespace(plot=lambda: source)]
        finally:
            self.busy.release()


def write_clip(path, count, size=(64, 48), step=1):
    writer = deployment_demo.cv2.VideoWriter(str(path), deployment_demo.cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    assert writer.isOpened()
    for index in range(count):
        writer.write(np.full((size[1], size[0], 3), index * step, np.uint8))
    writer.release()


def test_parallel_frames_keep_order_and_share_every_runtime():
    runtimes = [FrameRuntime() for _ in range(4)]
    frames = [np.full((2, 2, 3), index, np.uint8) for index in range(50)]
    result = list(deployment_demo.annotated_frames(runtimes, iter(frames), confidence=0.81))
    assert [int(frame[0, 0, 0]) for frame, _, _ in result] == list(range(50))
    assert sum(runtime.calls for runtime in runtimes) == 50
    assert all(runtime.calls for runtime in runtimes)
    assert all(runtime.confidences == {0.81} for runtime in runtimes)


@pytest.mark.parametrize("use_ffmpeg", [True, False])
def test_video_is_written_completely(tmp_path, monkeypatch, use_ffmpeg):
    if use_ffmpeg and not deployment_demo.ffmpeg_h264():
        pytest.skip("ffmpeg with libx264 is not installed")
    if not use_ffmpeg:
        monkeypatch.setattr(deployment_demo, "ffmpeg_h264", lambda: None)
    source = tmp_path / "clip.avi"
    write_clip(source, 40)
    updates = {}
    output = deployment_demo.annotate_video(
        [FrameRuntime() for _ in range(3)], source, tmp_path / "out", lambda **values: updates.update(values))
    assert output.suffix == (".mp4" if use_ffmpeg else ".webm")
    assert updates["frames"] == updates["total_frames"] == 40
    assert updates["timeline"] == {"fps": 10, "frames": 40, "matched_frames": 0, "ranges": []}
    capture = deployment_demo.cv2.VideoCapture(str(output))
    written = 0
    while capture.read()[0]:
        written += 1
    capture.release()
    assert written == 40


def test_box_area_filters_predictions_at_inclusive_boundaries(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.engine.results import Results

    original = np.zeros((1080, 2048, 3), np.uint8)
    predictions = torch.tensor([
        [0, 0, 512, 216, 0.70, 0],       # Exactly 5% and at the confidence threshold.
        [0, 0, 512, 648, 0.95, 1],       # Exactly 15%.
        [0, 0, 512, 215, 0.95, 2],       # Too small.
        [0, 0, 512, 649, 0.95, 3],       # Too large.
        [0, 0, 512, 432, 0.69, 4],       # Valid area, insufficient confidence.
        [-512, 0, 512, 432, 0.95, 5],    # 10% of the image is inside the visible box.
    ])
    result = Results(original, "frame.jpg", {index: str(index) for index in range(6)}, boxes=predictions)
    monkeypatch.setattr(Results, "plot", lambda self: self.boxes.cls.int().tolist())
    plotted, matched = deployment_demo.plot_result(result, 0.7, deployment_demo.BoxArea(0.05, 0.15))
    assert plotted == [0, 1, 5] and matched


def test_parallel_video_job_reports_ranges_for_the_boxes_actually_drawn(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.engine.results import Results

    considered_matches = {0, 1, 4, 7}

    class Runtime:
        def predict(self, source, **kwargs):
            index = round(int(source[0, 0, 0]) / 24)
            width = 20 if index != 3 else 20.01
            confidence = 0.8 if index in considered_matches or index == 3 else 0.6
            boxes = torch.tensor([[0, 0, width, 20, confidence, 0]])
            return [Results(source, "frame.jpg", {0: "example"}, boxes=boxes)]

    # Encode a detectable marker only into the frames actually plotted with a box.
    monkeypatch.setattr(Results, "plot", lambda self: np.full_like(self.orig_img, 230 if len(self.boxes) else 20))
    source = tmp_path / "clip.avi"
    write_clip(source, 8, size=(100, 100), step=24)
    updates = {}
    rules = InferenceRules.parse({"defaults": {"confidence": 0.7}, "classes": {"0": {"max_box_area": 0.04}}})
    output = deployment_demo.annotate_video(
        [Runtime() for _ in range(3)], source, tmp_path / "out", lambda **values: updates.update(values),
        rules=rules,
    )
    assert updates["timeline"] == {"fps": 10, "frames": 8, "matched_frames": 4, "ranges": [[0, 2], [4, 5], [7, 8]]}
    assert updates["class_index"] == [{"class_id": 0, "class_name": "example", "ranges": [[0, 2], [4, 5], [7, 8]]}]
    capture = deployment_demo.cv2.VideoCapture(str(output))
    try:
        encoded = [capture.read()[1] for _ in range(8)]
        assert {index for index, frame in enumerate(encoded) if frame.mean() > 100} == considered_matches
    finally:
        capture.release()


def test_saved_clip_uses_original_frames_once_in_source_order(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.engine.results import Results

    names = {0: "Goalkeeper", 1: "Referee", 2: "Bottle"}

    class Runtime:
        device = "cpu"

        def predict(self, source, **kwargs):
            index = round(int(source[0, 0, 0]) / 24)
            boxes = []
            if index in {1, 2, 4}:
                boxes.append([0, 0, 20, 20, 0.8, 0])
            if index in {2, 5, 7}:
                boxes.append([-5, 10, 40 if index == 7 else 20, 30, 0.85, 1])
            if index in {0, 6}:
                boxes.append([0, 0, 20, 20, 0.6 if index == 6 else 0.85, 2])
            return [Results(source, "frame.jpg", names, boxes=torch.tensor(boxes).reshape(-1, 6))]

    class Runtimes(DummyRuntimes):
        @classmethod
        def get(cls, device, worker):
            return Runtime()

    monkeypatch.setattr(Results, "plot", lambda self: np.full_like(self.orig_img, 230))
    (tmp_path / "model.json").write_text(json.dumps({"classes": names}), encoding="utf-8")
    clip = tmp_path / "input.avi"
    write_clip(clip, 8, size=(100, 100), step=24)

    def wait_for(client, path):
        deadline = monotonic() + 8
        while monotonic() < deadline:
            result = client.get(path).json
            if result["status"] in {"completed", "failed"}:
                assert result["status"] == "completed", result
                return result
            sleep(0.01)
        pytest.fail(f"Job did not complete: {path}")

    def first_pixels(payload, suffix):
        path = tmp_path / ("downloaded" + suffix)
        path.write_bytes(payload)
        capture = deployment_demo.cv2.VideoCapture(str(path))
        values = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    return values
                values.append(round(float(frame.mean()) / 24))
        finally:
            capture.release()

    app = deployment_demo.create_demo_app(tmp_path, Runtimes, model_task="detect")
    with app.test_client() as client:
        settings = {"defaults": {"confidence": 0.7}, "classes": {"1": {"max_box_area": 0.04}}}
        assert client.put("/api/inference-settings", json=settings).status_code == 200
        submitted = client.post("/api/jobs", data={"file": (BytesIO(clip.read_bytes()), "input.avi")})
        assert submitted.status_code == 202
        location = f"/api/jobs/{submitted.json['id']}"
        job = wait_for(client, location)
        assert [(item["class_name"], item["matched_frames"]) for item in job["clip_classes"]] == [
            ("Goalkeeper", 3), ("Referee", 2), ("Bottle", 1),
        ]
        assert job["timeline"]["matched_frames"] == 5
        assert job["clip_yolo"] is True
        annotated = first_pixels(client.get(job["output_url"]).data, Path(job["output_url"]).suffix)
        assert len(annotated) == 8 and min(annotated) >= 9

    # A new demo instance can list and export the saved video after the original process has closed.
    app = deployment_demo.create_demo_app(tmp_path, Runtimes, model_task="detect")
    with app.test_client() as client:
        assert client.get("/api/jobs/results").json[0]["id"] == job["id"]
        assert client.get("/api/jobs/results", base_url="http://other.invalid").status_code == 403
        assert client.post(location + "/clips", json={"class_ids": []}).status_code == 400
        assert client.post(location + "/clips", json={"class_ids": [9]}).status_code == 400
        query = client.post(location + "/clips", json={"class_ids": [1, 0, 1]})
        assert query.status_code == 202
        exported = wait_for(client, f"{location}/clips/{query.json['id']}")
        assert exported["frames"] == 4
        suffix = Path(exported["output_url"]).suffix
        download = client.get(exported["download_url"])
        assert download.headers["Content-Disposition"] == f"attachment; filename=input-selected-frames{suffix}"
        assert first_pixels(download.data, suffix) == [1, 2, 4, 5]
        repeated = client.post(location + "/clips", json={"class_ids": [0, 1]})
        assert repeated.status_code == 200 and repeated.json["output_url"] == exported["output_url"]

        def download_archive(mode, selected):
            response = client.post(location + "/clips", json={"class_ids": selected, "format": mode})
            assert response.status_code == 202
            archive = wait_for(client, f"{location}/clips/{response.json['id']}")
            downloaded = client.get(archive["download_url"])
            assert downloaded.headers["Content-Disposition"] == f"attachment; filename=input-{mode}.zip"
            return ZipFile(BytesIO(downloaded.data))

        with download_archive("images", [0, 1]) as archive:
            image_names = [f"images/frame_{index:08d}.jpg" for index in (2, 3, 5, 6)]
            assert archive.namelist() == image_names
            images = [deployment_demo.cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), 1) for name in image_names]
            assert [round(float(image.mean()) / 24) for image in images] == [1, 2, 4, 5]
        with download_archive("yolo", [2, 1]) as archive:
            assert archive.read("classes.txt").decode().splitlines() == ["Referee", "Bottle"]
            assert [name for name in archive.namelist() if name.startswith("images/")] == [
                f"images/frame_{index:08d}.jpg" for index in (1, 3, 6)
            ]
            assert archive.read("labels/frame_00000001.txt") == b"1 0.10000000 0.10000000 0.20000000 0.20000000\n"
            assert archive.read("labels/frame_00000003.txt") == b"0 0.10000000 0.20000000 0.20000000 0.20000000\n"
            assert archive.read("labels/frame_00000006.txt") == archive.read("labels/frame_00000003.txt")
        (tmp_path / "demo_uploads" / (job["id"] + ".detections.jsonl")).unlink()
        assert client.post(location + "/clips", json={"class_ids": [0], "format": "yolo"}).status_code == 400
        assert client.post(location + "/clips", json={"class_ids": [0, 1], "format": "images"}).status_code == 200


def test_video_reports_encoder_failure(tmp_path, monkeypatch):
    class BrokenWriter:
        def write(self, frame):
            raise RuntimeError("encoder failed")

        def release(self):
            pass

    monkeypatch.setattr(deployment_demo, "open_video_writer",
                        lambda base, fps, width, height: (base.with_suffix(".mp4"), BrokenWriter()))
    source = tmp_path / "clip.avi"
    write_clip(source, 60)
    with pytest.raises(RuntimeError, match="encoder failed"):
        deployment_demo.annotate_video([FrameRuntime(), FrameRuntime()], source, tmp_path / "out", lambda **values: None)


class MemoryRuntimes(deployment_demo.DemoRuntimes):
    """Real loading logic over fake 8 GB cards where each worker takes 2 GB."""

    def __init__(self, free):
        self.runtimes = {}
        self.worker_cost = {}
        self.devices = {device: {"id": device, "label": device.upper()} for device in free}
        self.free = dict(free)
        self.fail = None

    def memory(self, device):
        return (self.free[device], 8 * deployment_demo.GIB) if device in self.free else None

    def get(self, device, worker):
        if (device, worker) not in self.runtimes:
            if self.fail:
                raise RuntimeError(self.fail)
            self.free[device] -= 2 * deployment_demo.GIB
            self.runtimes[device, worker] = SimpleNamespace(device=device, worker=worker, predict=lambda **kwargs: [])
        return self.runtimes[device, worker]


def gpu_slots(workers, devices=("cuda:0", "cuda:1")):
    return [(device, index) for index in range(workers) for device in devices]


def test_workers_are_limited_by_free_gpu_memory():
    gib = deployment_demo.GIB
    pool = MemoryRuntimes({"cuda:0": 8 * gib, "cuda:1": 5 * gib})
    loaded = pool.load(gpu_slots(8), sample="frame")
    # 2 GB per worker plus the reserve: three fit in 8 GB and two in 5 GB.
    assert [(runtime.device, runtime.worker) for runtime in loaded] == [
        ("cuda:0", 0), ("cuda:1", 0), ("cuda:0", 1), ("cuda:1", 1), ("cuda:0", 2)]
    assert pool.load(gpu_slots(8), sample="frame") == loaded


def test_full_gpus_fail_with_the_free_memory_in_the_message():
    pool = MemoryRuntimes({"cuda:0": deployment_demo.GIB, "cuda:1": deployment_demo.GIB})
    with pytest.raises(RuntimeError, match=r"CUDA:0 has 1\.0 GB free of 8\.0 GB"):
        pool.load(gpu_slots(2), sample="frame")
    assert not pool.runtimes


def test_allocation_failure_while_loading_keeps_the_loaded_workers():
    gib = deployment_demo.GIB
    pool = MemoryRuntimes({"cuda:0": 8 * gib})
    first = pool.load(gpu_slots(1, ("cuda:0",)), sample="frame")
    pool.fail = "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"
    assert pool.load(gpu_slots(3, ("cuda:0",)), sample="frame") == first
    pool.fail = "model file is corrupt"
    with pytest.raises(RuntimeError, match="corrupt"):
        pool.load(gpu_slots(3, ("cuda:0",)), sample="frame")


def test_job_reports_the_workers_that_fit(tmp_path, monkeypatch):
    gib = deployment_demo.GIB
    pool = MemoryRuntimes({"cuda:0": 5 * gib})
    jobs = deployment_demo.InferenceJobs(tmp_path / "uploads", tmp_path / "outputs", lambda: pool)
    used = []

    def annotate(runtimes, source, output, update, confidence, box_area, *, rules, annotations_path):
        used.extend(runtimes)
        result = output.with_suffix(".mp4")
        result.write_bytes(b"annotated")
        return result

    monkeypatch.setattr(deployment_demo, "annotate_video", annotate)
    monkeypatch.setattr(deployment_demo, "first_frame", lambda source: "frame")
    job_id = jobs.submit("clip.mp4", BytesIO(b"video"), ("cuda:0",), split_video=True, workers_per_gpu=8)["id"]
    finished = await_jobs(jobs, [job_id])[job_id]
    assert finished["status"] == "completed"
    assert finished["workers"] == len(used) == 2
    # Between jobs only the first worker keeps its GPU memory.
    deadline = monotonic() + 5
    while len(pool.runtimes) > 1 and monotonic() < deadline:
        sleep(0.01)
    assert list(pool.runtimes) == [("cuda:0", 0)]
