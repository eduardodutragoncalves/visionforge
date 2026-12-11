"""Check GPU worker reservation without requiring a CUDA device."""

from io import BytesIO
from queue import SimpleQueue
from threading import Event, Lock
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
pytest.importorskip("flask")
np = pytest.importorskip("numpy")

from engine.runners import deployment_demo  # noqa: E402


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

    def annotate(runtime, source, output, confidence):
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

    def annotate(runtimes, source, output, update, confidence):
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
def test_multipart_job_reports_confidence(tmp_path, monkeypatch, fields, expected):
    app = deployment_demo.create_demo_app(tmp_path, DummyRuntimes)
    monkeypatch.setattr(deployment_demo, "annotate_image", lambda runtime, source, output, confidence: None)
    with app.test_client() as client:
        assert client.get("/api/jobs").json["default_confidence"] == 0.25
        response = client.post("/api/jobs", data={"file": (BytesIO(b"image"), "frame.jpg"), **fields})
        assert response.status_code == 202
        job_id = response.json["id"]
        assert response.json["confidence"] == expected
        assert client.get(f"/api/jobs/{job_id}").json["confidence"] == expected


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


def write_clip(path, count, size=(64, 48)):
    writer = deployment_demo.cv2.VideoWriter(str(path), deployment_demo.cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    assert writer.isOpened()
    for index in range(count):
        writer.write(np.full((size[1], size[0], 3), index, np.uint8))
    writer.release()


def test_parallel_frames_keep_order_and_share_every_runtime():
    runtimes = [FrameRuntime() for _ in range(4)]
    frames = [np.full((2, 2, 3), index, np.uint8) for index in range(50)]
    result = list(deployment_demo.annotated_frames(runtimes, iter(frames), confidence=0.81))
    assert [int(frame[0, 0, 0]) for frame in result] == list(range(50))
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
    capture = deployment_demo.cv2.VideoCapture(str(output))
    written = 0
    while capture.read()[0]:
        written += 1
    capture.release()
    assert written == 40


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

    def annotate(runtimes, source, output, update, confidence):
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
