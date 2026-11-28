"""I/O and synchronized resource measurement for Task 2."""

import gzip
import hashlib
import json
import time
from pathlib import Path

import torch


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


def timed(function, device, repetitions, warmups=2):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for _ in range(warmups):
        function()
    sync(device)
    milliseconds, allocated, reserved = [], [], []
    for _ in range(repetitions):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result, latency = measure_once(function, device)
        milliseconds.append(latency)
        if device.type == "cuda":
            allocated.append(torch.cuda.max_memory_allocated(device))
            reserved.append(torch.cuda.max_memory_reserved(device))
        del result
    return {"ms": milliseconds, "peak_allocated_bytes": max(allocated, default=None),
            "peak_reserved_bytes": max(reserved, default=None)}


def errors(actual, reference):
    delta = (actual.float() - reference.float()).flatten()
    ref = reference.float().flatten()
    return {"max_abs": delta.abs().max().item(),
            "relative_l2": (delta.norm() / ref.norm().clamp_min(1e-20)).item()}
