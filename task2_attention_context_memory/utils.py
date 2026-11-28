"""I/O and synchronized resource measurement for Task 2."""

import gzip
import hashlib
import json
import time
from datetime import timedelta
from pathlib import Path

import torch


def log_progress(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def format_duration(seconds):
    return str(timedelta(seconds=round(seconds)))


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def environment(device):
    return {
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    }


def measure_once(function, device):
    sync(device)
    start = time.perf_counter()
    result = function()
    sync(device)
    return result, (time.perf_counter() - start) * 1000


def timed(function, device, repetitions, warmups=2, progress_label=None):
    if progress_label:
        log_progress(f"{progress_label}: {warmups} warmups, then {repetitions} measured repetitions")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for _ in range(warmups):
        function()
    sync(device)
    milliseconds, allocated, reserved = [], [], []
    for repeat in range(1, repetitions + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result, latency = measure_once(function, device)
        milliseconds.append(latency)
        if device.type == "cuda":
            allocated.append(torch.cuda.max_memory_allocated(device))
            reserved.append(torch.cuda.max_memory_reserved(device))
        del result
        if progress_label and repeat in {1, (repetitions + 1) // 2, repetitions}:
            log_progress(f"{progress_label}: repetition {repeat}/{repetitions} ({latency:.1f} ms)")
    return {"ms": milliseconds, "peak_allocated_bytes": max(allocated, default=None),
            "peak_reserved_bytes": max(reserved, default=None)}


def errors(actual, reference):
    delta = (actual.float() - reference.float()).flatten()
    ref = reference.float().flatten()
    return {"max_abs": delta.abs().max().item(),
            "relative_l2": (delta.norm() / ref.norm().clamp_min(1e-20)).item()}
