"""Part A causal attention implementations and CUDA benchmarks."""

import argparse
import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from .utils import environment, errors, log_progress, save, timed

LENGTHS = (256, 512, 1024, 2048, 4096, 8192)
SEED = 6304


def valid_pairs(query, key, device):
    return torch.arange(key, device=device) <= torch.arange(query, device=device)[:, None]


def stable_softmax(scores, allowed):
    masked = scores.masked_fill(~allowed, -torch.inf)
    maximum = masked.amax(-1, keepdim=True)
    maximum = torch.where(torch.isfinite(maximum), maximum, 0.)
    weights = (masked - maximum).exp()
    return weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)


def accumulate_type(tensor):
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def dense(q, k, v, mask=None):
    dtype = accumulate_type(q)
    allowed = valid_pairs(q.shape[-2], k.shape[-2], q.device)
    if mask is not None:
        allowed = allowed & mask
    scores = (q.to(dtype) @ k.to(dtype).transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return (stable_softmax(scores, allowed) @ v.to(dtype)).to(q.dtype)


def tiled(q, k, v, mask=None, tile=256):
    """Exact two-axis tiling with an online FP32 softmax and PyTorch autograd."""
    dtype = accumulate_type(q)
    scale = q.shape[-1] ** -0.5
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    answer = []
    for start in range(0, q.shape[-2], tile):
        block = q[..., start:start + tile, :]
        stop = start + block.shape[-2]
        qi = torch.arange(start, stop, device=q.device)[:, None]
        maximum = block.new_full((*block.shape[:-1], 1), -torch.inf)
        denominator = torch.zeros_like(maximum)
        accumulator = block.new_zeros((*block.shape[:-1], v.shape[-1]))
        for left in range(0, min(stop, k.shape[-2]), tile):
            right = min(left + tile, k.shape[-2])
            allowed = torch.arange(left, right, device=q.device) <= qi
            if mask is not None:
                allowed = allowed & mask[..., start:stop, left:right]
            scores = (block @ k[..., left:right, :].transpose(-1, -2)) * scale
            scores = scores.masked_fill(~allowed, -torch.inf)
            new_max = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
            safe_max = torch.where(torch.isfinite(new_max), new_max, 0.)
            old_factor = (maximum - safe_max).exp()
            weights = (scores - safe_max).exp()
            denominator = denominator * old_factor + weights.sum(dim=-1, keepdim=True)
            accumulator = accumulator * old_factor + weights @ v[..., left:right, :]
            maximum = new_max
        answer.append(accumulator / denominator.clamp_min(torch.finfo(dtype).tiny))
    return torch.cat(answer, dim=-2)


def tiled_attention(q, k, v, mask=None, tile=256):
    return tiled(q, k, v, mask, tile).to(q.dtype)


def sdpa(q, k, v, mask=None):
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    allowed = mask & valid_pairs(q.shape[-2], k.shape[-2], q.device)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


def forward_grad(function, qkv, upstream):
    leaves = [value.detach().requires_grad_() for value in qkv]
    output = function(*leaves)
    gradient = torch.autograd.grad(output, leaves, upstream.to(output.dtype))
    return output.detach(), gradient


def detect_sdpa_backend(qkv, backward=False):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        if backward:
            forward_grad(sdpa, qkv, torch.ones_like(qkv[0]))
        else:
            with torch.no_grad():
                sdpa(*qkv)
    operators = sorted({event.key for event in profile.key_averages()
                        if "_scaled_dot_product" in event.key})
    return {"aten_operators": operators,
            "backend_detected": any(name.split("::")[-1] != "scaled_dot_product_attention"
                                    for name in operators)}


def edge_checks(device):
    generator = torch.Generator().manual_seed(SEED)
    values = [torch.randn((1, 2, 17, 8), generator=generator).to(device) * 20 for _ in range(3)]
    mask = torch.ones(17, 17, dtype=torch.bool, device=device)
    mask[0] = False
    upstream = torch.ones_like(values[0])
    ref, grads = forward_grad(partial(dense, mask=mask), values, upstream)
    cases = {}
    for name, function in [("dense", dense), ("tiled_5", partial(tiled_attention, tile=5)),
                           ("tiled_8", partial(tiled_attention, tile=8)), ("sdpa", sdpa)]:
        output, gradient = forward_grad(partial(function, mask=mask), values, upstream)
        modified = (values[0], values[1].clone(), values[2].clone())
        modified[1][..., 9:, :] += 100
        modified[2][..., 9:, :] -= 100
        future = function(*modified, mask=mask)
        cases[name] = {"output": errors(output, ref), "gradients": [errors(x, y) for x, y in zip(gradient, grads)],
                       "all_masked_is_zero": not bool(output[..., 0, :].count_nonzero()),
                       "causality_first_nine_max_abs": (future[..., :9, :] - output[..., :9, :]).abs().max().item()}
    return cases


def run(device, output, lengths=LENGTHS, repetitions=10, max_reference_length=4096, tile=256):
    log_progress(f"A: starting on {device}, {len(lengths)} sequence lengths; checking attention edge cases")
    results = {"environment": environment(device), "seed": SEED, "repetitions": repetitions,
               "shape": {"batch": 2, "heads": 4, "head_dim": 64}, "tile": tile,
               "dense_reference_max_length": max_reference_length,
               "edge_checks": edge_checks(device), "conditions": []}
    for index, length in enumerate(lengths, 1):
        log_progress(f"A: length {index}/{len(lengths)}, T={length:,}")
        generator = torch.Generator().manual_seed(SEED + length)
        inputs = [torch.randn(2, 4, length, 64, generator=generator).to(device) for _ in range(4)]
        upstream = inputs.pop()
        # Test one alternate tile on the correctness lengths to keep the long sweep practical.
        methods = {"dense": dense, f"tiled_{tile}": partial(tiled_attention, tile=tile), "sdpa": sdpa}
        if length <= 512 and tile != 128:
            methods["tiled_128"] = partial(tiled_attention, tile=128)
        ref = None
        if length <= max_reference_length:
            log_progress(f"A: T={length:,}, computing dense FP32 reference and gradients")
            try:
                ref = forward_grad(dense, inputs, upstream)
            except torch.OutOfMemoryError:
                log_progress(f"A: T={length:,}, dense FP32 reference ran out of memory")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        for dtype in (torch.float16, torch.float32):
            qkv = [tensor.to(dtype) for tensor in inputs]
            # Explicit implementations accumulate in FP32 even with FP16 inputs.
            for name, function in methods.items():
                row = {"length": length, "dtype": str(dtype), "method": name, "status": {}}
                results["conditions"].append(row)
                for backward in (False, True):
                    phase = "forward_backward" if backward else "forward"
                    label = f"A: T={length:,} {dtype} {name} {phase}"
                    if name == "dense" and length > max_reference_length:
                        row["status"][phase] = "skipped_dense_memory_limit"
                        log_progress(f"{label}: skipped at the configured dense memory limit")
                        continue

                    def execute():
                        if backward:
                            return forward_grad(function, qkv, upstream)
                        with torch.no_grad():
                            return function(*qkv)

                    try:
                        row[phase] = timed(execute, device, repetitions, progress_label=label)
                        if name == "sdpa":
                            log_progress(f"{label}: checking SDPA dispatch")
                            row[phase]["dispatch"] = detect_sdpa_backend(qkv, backward)
                        if ref is not None:
                            observed = execute()
                            if backward:
                                row["gradient_error_q_k_v"] = [errors(x, y) for x, y in zip(observed[1], ref[1])]
                            else:
                                row["output_error"] = errors(observed, ref[0])
                        row["status"][phase] = "ok"
                    except (RuntimeError, NotImplementedError) as exc:
                        row["status"][phase] = f"{type(exc).__name__}: {exc}"
                        log_progress(f"{label}: {row['status'][phase]}")
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                save(output, results)
            log_progress(f"A: T={length:,} {dtype} complete; results saved to {output}")
    log_progress(f"A: finished {len(results['conditions'])} benchmark conditions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("results/task2/attention.json"))
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--max-reference-length", type=int, default=4096)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.tile, args.max_reference_length) < 1:
        parser.error("--tile and --max-reference-length must be positive")
    if args.smoke and args.device == "cpu":
        torch.set_num_threads(1)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(device, args.output, (64,) if args.smoke else LENGTHS,
        repetitions=2 if args.smoke else 10, max_reference_length=args.max_reference_length, tile=args.tile)


if __name__ == "__main__":
    main()
