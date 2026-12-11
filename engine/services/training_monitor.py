"""Bound the amount of worker output read on each monitor refresh."""

import json
import math
import re
from pathlib import Path

_LOG_LINE = re.compile(r"^\[([^\]]+)\]\s*(?:\[(DEBUG|INFO|WARNING|ERROR|CRITICAL)\]\s*)?(.*)$")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _tail_lines(path: Path, max_bytes: int) -> list[bytes]:
    try:
        with path.open("rb") as file:
            size = file.seek(0, 2)
            offset = max(0, size - max_bytes)
            file.seek(offset)
            lines = file.read(max_bytes).split(b"\n")
    except OSError:
        return []
    # Skip the record intersecting the starting offset and any unfinished write.
    return lines[bool(offset):-1]


def read_run_observations(run_dir: Path) -> dict:
    metrics = {}
    for line in _tail_lines(run_dir / "metrics.jsonl", 512 * 1024):
        try:
            metric = json.loads(line)
        except (UnicodeError, ValueError):
            continue
        if not isinstance(metric, dict):
            continue
        epoch = metric.get("epoch")
        if (not isinstance(epoch, (int, float)) or isinstance(epoch, bool)
                or not math.isfinite(epoch) or int(epoch) != epoch or epoch < 0):
            continue
        epoch = int(epoch)
        clean = {key: value for key, value in metric.items()
                 if not isinstance(value, float) or math.isfinite(value)}
        metrics[epoch] = {**metrics.get(epoch, {}), **clean}

    logs = []
    for line in _tail_lines(run_dir / "logs.txt", 96 * 1024)[-400:]:
        text = _ANSI.sub("", line.decode("utf-8", errors="replace")).strip()
        if not text:
            continue
        match = _LOG_LINE.match(text)
        timestamp, level, message = match.groups() if match else (None, None, text)
        # Older logs stored the complete event in the text stream.
        if message.startswith("VF_EVENT:"):
            try:
                event = json.loads(message.removeprefix("VF_EVENT:").strip())
                if event.get("type") != "train/logs":
                    continue
                level = event["payload"].get("level")
                message = event["payload"]["message"]
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        logs.append({"timestamp": timestamp, "level": level, "message": str(message)[-4096:]})

    return {
        "metrics": [metrics[epoch] for epoch in sorted(metrics)[-2048:]],
        "logs": logs,
        "checkpoints": [name for name in ("best.pt", "last.pt") if (run_dir / "checkpoints" / name).is_file()],
    }
