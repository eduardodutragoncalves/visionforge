"""Train the model of a VisionForge training package.

Runs on any machine with Python, a GPU and Ultralytics (Google Colab, Kaggle,
RunPod, another workstation). It needs nothing from VisionForge itself:

    pip install ultralytics
    python vf_train.py --output-dir /path/with/free/space

The run resumes from the last checkpoint when it is started again with the same
output directory. At the end it writes `visionforge_results_<package>.zip`, the
file to import back into VisionForge.
"""

import argparse
import json
import platform
import sys
import time
import zipfile
from pathlib import Path


def write_results(output_dir, package_dir, package, details):
    archive = output_dir / f"visionforge_results_{package['package_id']}.zip"
    partial = archive.with_suffix(".partial")
    run_dir = output_dir / "yolo_run"
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as target:
        target.write(package_dir / "vf_package.json", "vf_package.json")
        target.writestr("vf_result.json", json.dumps(details, indent=2))
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                # Weights are already compressed; storing them is much faster.
                method = zipfile.ZIP_STORED if path.suffix == ".pt" else zipfile.ZIP_DEFLATED
                target.write(path, Path("yolo_run", path.relative_to(run_dir)).as_posix(), method)
    partial.replace(archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description="Train a VisionForge training package.")
    parser.add_argument("--package-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir", default="visionforge_output")
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 or 0,1 or cpu. Default: first GPU.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the epochs of the package.")
    parser.add_argument("--batch", type=int, default=None, help="Override the batch size of the package.")
    parser.add_argument("--workers", type=int, default=None, help="Data loader workers.")
    args = parser.parse_args()

    package_dir = Path(args.package_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    package = json.loads((package_dir / "vf_package.json").read_text(encoding="utf-8"))
    training = package["training"]
    task = package["task"]

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Ultralytics is not installed. Run: pip install ultralytics")

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "0"
    else:
        device = "cpu"
        print("WARNING: no CUDA GPU was found, so training runs on the CPU and will be slow.\n"
              "On Colab or Kaggle, enable a GPU accelerator in the notebook settings.", flush=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    dataset = package_dir / "dataset"
    if task == "classify":
        data = str(dataset)
    else:
        # JSON is valid YAML. The absolute path keeps Ultralytics from looking in its own datasets folder.
        splits = {split: f"{split}/images" for split in ("train", "val", "test") if (dataset / split / "images").is_dir()}
        splits.setdefault("val", splits["train"])
        data_yaml = output_dir / "data.yaml"
        data_yaml.write_text(json.dumps({
            "path": str(dataset), **splits,
            "names": {str(index): name for index, name in enumerate(package["classes"])},
        }, indent=2), encoding="utf-8")
        data = str(data_yaml)

    epochs = args.epochs or training["epochs"]
    last = output_dir / "yolo_run" / "weights" / "last.pt"
    started = time.time()
    print(f"VisionForge package {package['package_id']}: task={task} model={training['model']} "
          f"epochs={epochs} device={device}" + (f" ({gpu})" if gpu else ""), flush=True)
    if last.is_file():
        print(f"Resuming from {last}", flush=True)
        YOLO(str(last)).train(resume=True)
    else:
        bundled = package_dir / training["model"]
        options = {
            "data": data, "project": str(output_dir), "name": "yolo_run", "exist_ok": True,
            "epochs": epochs, "batch": args.batch or training["batch"], "imgsz": training["imgsz"],
            "device": device, "task": task,
        }
        if args.workers is not None:
            options["workers"] = args.workers
        YOLO(str(bundled) if bundled.is_file() else training["model"]).train(**options)

    if not (output_dir / "yolo_run" / "weights" / "best.pt").is_file():
        sys.exit("Training finished without a best.pt model, so there is nothing to import.")
    archive = write_results(output_dir, package_dir, package, {
        "package_id": package["package_id"],
        "duration_seconds": round(time.time() - started),
        "device": device,
        "gpu": gpu,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
    })
    print(f"\nDone. Import this file in VisionForge (Train > Import results):\n{archive}", flush=True)


if __name__ == "__main__":
    main()
