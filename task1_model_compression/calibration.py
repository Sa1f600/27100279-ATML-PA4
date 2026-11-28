"""Collect immutable FP16 baseline activations and select compression settings."""

import time
from contextlib import ExitStack

import torch

from .compression import BITS, projections, pruning_probe, search_awq
from .evaluate import chunks, log_progress, synchronize


@torch.inference_mode()
def calibrate(model, windows, device, batch_size, alphas, samples_per_sequence=4, progress=False):
    modules, _ = projections(model)
    sums = {
        name: torch.zeros((2, module.in_features), device=device)
        for name, module in modules.items()
    }
    activations = {name: [] for name in modules}
    captures = {}

    def collect(name, args):
        states = args[0].detach()
        values = states.float().flatten(0, -2)
        sums[name][0].add_(values.square().sum(dim=0))
        sums[name][1].add_(values.abs().sum(dim=0))
        captures[name] = states.index_select(1, positions).flatten(0, -2).cpu()

    synchronize(device)
    start = time.perf_counter()
    if progress:
        log_progress(f"Calibration: collecting activations from {len(windows)} sequences ({batch_size} per batch)")
    collected = 0
    with ExitStack() as hooks:
        for name, module in modules.items():
            hook = module.register_forward_pre_hook(lambda _, args, name=name: collect(name, args))
            hooks.callback(hook.remove)
        for batch in chunks(windows, batch_size):
            ids = torch.tensor([window.tokens for window in batch], device=device)
            positions = ((torch.arange(samples_per_sequence, device=device) * 2 + 1) *
                         ids.shape[1] // (2 * samples_per_sequence))
            model.model(input_ids=ids, use_cache=False)
            for name in modules:
                activations[name].append(captures[name])
            collected += len(batch)
            if progress:
                log_progress(f"Calibration activations: {collected}/{len(windows)} sequences "
                             f"({time.perf_counter() - start:.1f}s)")
    synchronize(device)
    collection_seconds = time.perf_counter() - start

    stats = {}
    probe_start = time.perf_counter()
    n = sum(len(window.tokens) for window in windows)
    if progress:
        log_progress(f"Calibration: running Wanda and AWQ probes on {len(modules)} projections")
    for index, (name, module) in enumerate(modules.items(), 1):
        if progress:
            log_progress(f"Calibration probe {index}/{len(modules)}: {name} "
                         f"({time.perf_counter() - probe_start:.1f}s elapsed)")
        norm = sums[name][0].sqrt()
        mean_abs = sums[name][1] / n
        inputs = torch.cat(activations.pop(name)).to(device, torch.float32)
        prune_info = pruning_probe(module.weight, norm)
        scores = {}
        for bits in BITS:
            alpha, candidates = search_awq(inputs, module.weight, mean_abs, bits, alphas, module.bias)
            scores[bits] = {
                "alpha": alpha, "candidates": candidates,
                "relative_mse": min(candidate["relative_mse"] for candidate in candidates),
            }
        stats[name] = {"norm": norm.cpu(), "mean_abs": mean_abs.cpu(), "inputs": inputs.half().cpu(),
                       "pruning": prune_info, "quantization": scores}
    synchronize(device)
    if progress:
        log_progress(f"Calibration probes complete ({time.perf_counter() - probe_start:.1f}s)")
    return stats, {"collect_seconds": collection_seconds, "probe_seconds": time.perf_counter() - probe_start,
                   "all_tokens": n, "sampled_tokens": len(windows) * samples_per_sequence,
                   "samples_per_sequence": samples_per_sequence,
                   "positions_512": [(2 * i + 1) * 512 // (2 * samples_per_sequence)
                                     for i in range(samples_per_sequence)], "alpha_grid": alphas}
