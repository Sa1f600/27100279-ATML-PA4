"""Run every required ATML PA4 Task 1 model-compression condition."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from .calibration import calibrate
from .compression import (
    allocate_bits, allocate_pruning, awq_scale, effective_weight, explicit_compensation,
    projections, prune, quantize, quantized_bytes, squared_error, uniform_zeroes,
)
from .data import load_hellaswag, load_windows
from .evaluate import benchmark, hellaswag, log_progress, perplexity, synchronize

MODEL_ID = "Qwen/Qwen2.5-1.5B"
SEED = 6304
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SUITES = ("wikitext", "c4_validation")
# Older runners used the same validation and evaluation rules.
COMPATIBLE_CODE_SHA256 = (
    "f4b49a2030bdaab82a670806a1b66c0e7e23736c7ad7a4820bf627ab9933fdbf",
    "0a2f4a9f06e2ca42c1ec82c52c28e704b6a125787840d2f93ff0205b6f59d2bc",
)


@dataclass(frozen=True)
class Condition:
    name: str
    family: str
    level: int = 0

    @property
    def hellaswag_size(self):
        full = (
            self.family == "fp16"
            or (self.family in {"p1", "p2", "p3"} and self.level == 50)
            or (self.family in {"q1", "q2", "q3"} and self.level in {3, 4})
        )
        return 2000 if full else 512


CONDITIONS = [
    Condition("fp16", "fp16"),
    *(Condition(f"{family}_{sparsity}", family, sparsity)
      for family in ("p1", "p2", "p3", "wanda_2of4")
      for sparsity in {"p1": (25, 50, 75), "p2": (25, 50, 75),
                       "p3": (50, 75), "wanda_2of4": (50,)}[family]),
    *(Condition(f"{family}_int{bits}", family, bits)
      for family in ("q1", "q2", "q3") for bits in (8, 4, 3)
      if family != "q3" or bits != 8),
]


def save_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")
    temporary.replace(path)


def prepare_allocations(shapes, stats, excluded, progress=False):
    start = time.perf_counter()
    sensitivity = {name: row["pruning"]["relative_removed_diagonal_energy"] for name, row in stats.items()}
    if progress:
        log_progress("Allocation: fitting adaptive pruning budgets")
    pruning = {level: allocate_pruning(shapes, sensitivity, level / 100) for level in (50, 75)}
    prune_seconds = time.perf_counter() - start
    quantization, reports = {}, {}
    for level in (4, 3):
        if progress:
            log_progress(f"Allocation: fitting mixed precision at the INT{level} byte budget")
        start = time.perf_counter()
        losses = {
            name: {bits: entry["relative_mse"] for bits, entry in row["quantization"].items()}
            for name, row in stats.items()
        }
        quantization[level], reports[level] = allocate_bits(shapes, losses, level)
        report = reports[level]
        report["model_byte_budget"] = excluded + report["eligible_byte_budget"]
        report["model_packed_bytes"] = excluded + report["eligible_packed_bytes"]
        report["allocation_seconds"] = time.perf_counter() - start
        if progress:
            log_progress(f"Allocation: INT{level} budget fitted in {report['allocation_seconds']:.1f}s "
                         f"({report['optimizer_message']})")
    return pruning, quantization, reports, prune_seconds


def bits_for(condition, name, quantization):
    return quantization[condition.level][name] if condition.family == "q3" else condition.level


def channel_scales(condition, stats, quantization, device):
    if condition.family not in {"q2", "q3"}:
        return {}
    return {
        name: awq_scale(
            row["mean_abs"].to(device), row["quantization"][bits_for(condition, name, quantization)]["alpha"]
        )
        for name, row in stats.items()
    }


@torch.inference_mode()
def verify_fold(model, modules, stats, scales, device):
    """Check the exact reparameterization before quantization and FP16 roundoff."""
    if not scales:
        return None
    max_error = 0.0
    for index, block in enumerate(model.model.layers):
        prefix = f"{index:02d}."
        up = modules[prefix + "up_proj"]
        down = modules[prefix + "down_proj"]
        gate = modules[prefix + "gate_proj"]
        if up.bias is not None or down.bias is not None or gate.bias is not None:
            raise ValueError("Expected bias-free Qwen MLP projections for folding")
        inputs = stats[prefix + "up_proj"]["inputs"][:16].to(device, torch.float32)
        gate_output = block.mlp.act_fn(inputs @ gate.weight.float().T)
        up_output = inputs @ up.weight.float().T
        scale = scales[prefix + "down_proj"].float()
        ref = (gate_output * up_output) @ down.weight.float().T
        folded_up_output = inputs @ (up.weight.float() / scale[:, None]).T
        folded = (gate_output * folded_up_output) @ (down.weight.float() * scale).T
        error = ((ref - folded).norm() / ref.norm().clamp_min(1e-12)).item()
        max_error = max(max_error, error)
        if not torch.isfinite(folded).all() or error > 5e-5:
            raise ValueError(f"Unrounded MLP folding changed outputs for block {index}: {error}")
    return max_error


@torch.inference_mode()
def apply_condition(model, modules, originals, stats, condition, pruning, quantization, excluded, device):
    for name, module in modules.items():
        module.weight.copy_(originals[name])
    synchronize(device)
    start = time.perf_counter()
    scales = channel_scales(condition, stats, quantization, device)
    fold_error = verify_fold(model, modules, stats, scales, device)
    metadata = {}
    family, level = condition.family, condition.level
    is_pruned = family.startswith("p") or family == "wanda_2of4"
    for name, module in modules.items():
        weight = module.weight
        shape = tuple(weight.shape)
        n = weight.numel()
        info = {"shape": shape, "weights": n}
        if family == "fp16":
            transformed = weight
            storage = {"fp16": n * 2}
        elif is_pruned:
            count = pruning[level][name] if family == "p3" else uniform_zeroes(shape, level / 100)
            norm = None if family == "p1" else stats[name]["norm"].to(device)
            transformed = prune(weight, count, norm, family == "wanda_2of4")
            info["target_zeroes"] = count
        else:
            bits = bits_for(condition, name, quantization)
            scale = scales.get(name)
            attached_scales = scale is not None and explicit_compensation(name)
            inputs = stats[name]["inputs"].to(device, torch.float32)
            if scale is None:
                transformed = effective_weight(weight, bits).half()
            else:
                scaled = weight.float() * scale
                quantized = quantize(scaled, bits)
                compensated = (quantized.reconstruct() / scale).half()
                info["isolated_calibration_error"] = squared_error(inputs, weight, compensated, module.bias)
                # Verify W diag(s) diag(1/s) with real activations before rounding.
                sample = inputs[:16]
                ref = sample @ weight.float().T
                equivalent = (sample / scale) @ scaled.T
                error = ((equivalent - ref).norm() / ref.norm().clamp_min(1e-12)).item()
                if not math.isfinite(error) or error > 5e-5:
                    raise ValueError(f"Unrounded AWQ scaling changed outputs for {name}: {error}")
                info["unrounded_scaling_relative_l2"] = error
                if name.endswith(".up_proj"):
                    divisor = scales[name.replace(".up_proj", ".down_proj")].float()
                    transformed = (quantized.reconstruct(divisor) / scale).half()
                elif name.endswith(".down_proj"):
                    transformed = quantized.reconstruct().half()
                else:
                    transformed = compensated
                info["alpha"] = stats[name]["quantization"][bits]["alpha"]
            storage = quantized_bytes(shape, bits, attached_scales)
            info["bits"] = bits
        if family != "fp16":
            module.weight.copy_(transformed)
        nonzero = int(torch.count_nonzero(transformed))
        info["nonzero_weights"] = nonzero
        if is_pruned:
            if n - nonzero != info["target_zeroes"]:
                raise ValueError(f"Existing FP16 zeroes prevent the requested sparsity for {name}")
            if family == "wanda_2of4":
                groups = torch.count_nonzero(transformed.reshape(-1, 4), dim=1)
                if not (groups == 2).all():
                    raise ValueError(f"2:4 constraint failed for {name}")
                # Six possible kept pairs fit in a three-bit group code.
                storage = {"pattern_codes": (3 * (n // 4) + 7) // 8, "fp16_values": nonzero * 2}
            else:
                storage = {"mask": (n + 7) // 8, "fp16_values": nonzero * 2}
        info["storage"] = storage
        metadata[name] = info

    # Report local errors in original projection coordinates plus the actual
    # combined MLP error for the pairs whose interfaces were reparameterized.
    synchronize(device)
    diagnostic_seconds_start = time.perf_counter()
    mlp_errors = {}
    if family != "fp16":
        for name, module in modules.items():
            entry = metadata[name]
            reference = originals[name].to(device)
            effective = module.weight
            if scales and name.endswith(".up_proj"):
                effective = effective.float() * scales[name.replace(".up_proj", ".down_proj")].float()[:, None]
            if scales and name.endswith(".down_proj"):
                effective = effective.float() / scales[name].float()
            inputs = stats[name]["inputs"].to(device, torch.float32)
            entry["calibration_error"] = squared_error(inputs, reference, effective, module.bias)
        for index, block in enumerate(model.model.layers):
            prefix = f"{index:02d}."
            inputs = stats[prefix + "up_proj"]["inputs"].to(device, torch.float32)
            def forward(weight_for):
                gate = block.mlp.act_fn(inputs @ weight_for(prefix + "gate_proj").T)
                hidden = gate * (inputs @ weight_for(prefix + "up_proj").T)
                return hidden @ weight_for(prefix + "down_proj").T

            ref = forward(lambda name: originals[name].to(device, torch.float32))
            actual = forward(lambda name: modules[name].weight.float())
            mlp_errors[prefix[:-1]] = ((actual - ref).square().sum() /
                                       ref.square().sum().clamp_min(1e-30)).item()
    synchronize(device)
    now = time.perf_counter()
    total = sum(info["weights"] for info in metadata.values())
    nonzero = sum(info["nonzero_weights"] for info in metadata.values())
    components = {}
    for info in metadata.values():
        for key, size in info["storage"].items():
            components[key] = components.get(key, 0) + size
    model_bytes = excluded + sum(components.values())
    nominal_bits = (sum(info["bits"] * info["weights"] for info in metadata.values()) / total
                    if family.startswith("q") else 16)
    if is_pruned:
        matched = sum(uniform_zeroes(info["shape"], level / 100) for info in metadata.values())
        if total - nonzero != matched:
            raise ValueError("Pruning sparsity does not match the uniform eligible-weight count")
    if family == "q3":
        budget = excluded + sum(
            sum(quantized_bytes(info["shape"], level, explicit_compensation(name)).values())
            for name, info in metadata.items()
        )
        if model_bytes > budget:
            raise ValueError("Q3 exceeds the Q2 packed-model budget")
    else:
        budget = None
    errors = [info["calibration_error"] for info in metadata.values() if "calibration_error" in info]
    return {
        "eligible_weights": total, "eligible_nonzero_weights": nonzero,
        "eligible_nonzero_fraction": nonzero / total, "eligible_sparsity": (total - nonzero) / total,
        "nominal_bits_per_eligible_weight": nominal_bits,
        "uncompressed_parameter_bytes": excluded, "eligible_storage_breakdown": components,
        "packed_model_bytes_estimate": model_bytes, "packed_budget_bytes": budget,
        "dense_fp16_parameter_bytes": excluded + total * 2,
        "max_unrounded_mlp_fold_relative_l2": fold_error, "projections": metadata,
        "layer_mlp_calibration_relative_mse": mlp_errors,
        "mean_projection_calibration_relative_mse":
            math.fsum(error["relative_mse"] for error in errors) / len(errors) if errors else 0.0,
        "compression_seconds": diagnostic_seconds_start - start,
        "post_compression_diagnostic_seconds": now - diagnostic_seconds_start,
    }, {name: scale.cpu().numpy() for name, scale in scales.items() if explicit_compensation(name)}


def check_disjoint(calibration, development):
    if set(calibration["window_ids"]) & set(development["window_ids"]):
        raise ValueError("Calibration/development IDs overlap")
    for document, intervals in calibration["document_intervals"].items():
        for first in intervals:
            for second in development["document_intervals"].get(document, []):
                if first[0] < second[1] and second[0] < first[1]:
                    raise ValueError(f"Calibration/development token ranges overlap in {document}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/task1.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/task1"))
    parser.add_argument("--output", type=Path, default=Path("results/task1"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--calibration-batch-size", type=int, default=4)
    parser.add_argument("--logits-chunk", type=int, default=96)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--conditions", nargs="+", choices=[condition.name for condition in CONDITIONS])
    args = parser.parse_args()
    if args.repetitions < 5 or min(args.batch_size, args.calibration_batch_size, args.logits_chunk) < 1:
        parser.error("Use at least five timing repetitions and positive batch/chunk sizes")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use the course GPU environment for full measurements.")
    data_config = json.loads(args.config.read_text())
    missing = [args.data_root / section["manifest"] for section in data_config.values()
               if not (args.data_root / section["manifest"]).is_file()]
    if missing:
        parser.error("Missing course manifest(s): " + ", ".join(map(str, missing)))
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)

    log_progress(f"Resolving checkpoint and tokenizer for {MODEL_ID} on {device}")
    model_config = AutoConfig.from_pretrained(MODEL_ID, revision=args.model_revision)
    revision = model_config._commit_hash
    if not revision:
        raise ValueError("Model checkpoint revision could not be resolved")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    log_progress("Loading calibration and development manifests")
    calibration, calibration_source = load_windows(
        tokenizer, args.data_root, data_config["calibration"], expected_sequences=128
    )
    development, dev_source = load_windows(
        tokenizer, args.data_root, data_config["development"], expected_sequences=32
    )
    check_disjoint(calibration_source, dev_source)
    log_progress(f"Loading FP16 model at revision {revision}")
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, torch_dtype=torch.float16,
        attn_implementation=args.attention_backend,
    ).to(device).eval()
    if model.config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Checkpoint declares tied input/output weights but they are not tied")
    modules, excluded = projections(model)
    if any(parameter.dtype != torch.float16 for parameter in model.parameters()):
        raise ValueError("The baseline must use FP16 parameters")
    originals = {name: module.weight.detach().cpu().clone() for name, module in modules.items()}
    shapes = {name: tuple(weight.shape) for name, weight in originals.items()}
    load_seconds = time.perf_counter() - start

    log_progress(f"Model ready: {len(modules)} eligible projections in {load_seconds:.1f}s")
    stats, timing = calibrate(model, calibration, device, args.calibration_batch_size, ALPHAS, progress=True)
    pruning, quantization, quant_reports, prune_seconds = prepare_allocations(shapes, stats, excluded, progress=True)
    allocation_record = {
        "pruning_zero_counts": pruning, "quantization_bits": quantization,
        "mixed_precision_optimizer": quant_reports, "pruning_allocation_seconds": prune_seconds,
        "calibration": timing,
        "projection_diagnostics": {
            name: {"pruning": row["pruning"], "quantization": row["quantization"]}
            for name, row in stats.items()
        },
    }
    # Freeze the allocations before loading any final evaluation material.
    allocation_path = args.output / "allocations.json"
    if allocation_path.exists():
        prior = json.loads(allocation_path.read_text())
        if (prior["pruning_zero_counts"] != {str(level): values for level, values in pruning.items()}
                or prior["quantization_bits"] != {str(level): values for level, values in quantization.items()}):
            raise ValueError("Allocations differ from the existing run. Use a fresh output directory.")
    else:
        save_json(allocation_path, allocation_record)

    log_progress(f"Allocations ready: {allocation_path}")
    windows, sources = {}, {"calibration": calibration_source, "development": dev_source}
    for suite in SUITES:
        log_progress(f"Loading evaluation windows: {suite}")
        windows[suite], sources[suite] = load_windows(
            tokenizer, args.data_root, data_config[suite], expected_scored=50_000
        )
    log_progress("Loading and tokenizing HellaSwag examples")
    examples, sources["hellaswag"] = load_hellaswag(tokenizer, args.data_root, data_config["hellaswag"])
    examples_fingerprint = hashlib.sha256(json.dumps(
        [(item.id, item.context, item.choices, item.label, item.sequences) for item in examples]
    ).encode()).hexdigest()
    code_fingerprint = hashlib.sha256(b"".join(
        source.read_bytes() for source in sorted(Path(__file__).parent.glob("*.py"))
        if not source.name.startswith("test_") and source.name != "analyze.py"
    )).hexdigest()
    settings = {
        "runner_code_sha256": code_fingerprint,
        "seed": SEED, "model": MODEL_ID, "revision": revision, "tokenizer": tokenizer.name_or_path,
        "tokenizer_class": type(tokenizer).__name__, "torch": torch.__version__,
        "transformers": transformers_version, "cuda": torch.version.cuda,
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "attention_backend": model.config._attn_implementation, "precision": "float16",
        "batch_size": args.batch_size, "logits_chunk": args.logits_chunk,
        "calibration_batch_size": args.calibration_batch_size,
        "timing_repetitions": args.repetitions, "hellaswag_content_sha256": examples_fingerprint,
        "sources": sources,
    }
    run_manifest = args.output / "run.json"
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if run_manifest.exists():
        previous = json.loads(run_manifest.read_text())
        if previous["signature"] != signature:
            compatible_signatures = {
                hashlib.sha256(json.dumps(dict(settings, runner_code_sha256=digest),
                                          sort_keys=True).encode()).hexdigest()
                for digest in COMPATIBLE_CODE_SHA256
            }
            if previous["signature"] not in compatible_signatures:
                raise ValueError("Run settings or data changed. Use a fresh output directory.")
            signature = previous["signature"]
            log_progress("Resuming results from an earlier runner with the same evaluation rules")
    else:
        save_json(run_manifest, dict(settings, signature=signature, model_load_seconds=load_seconds))
    examples_path = args.output / "hellaswag_inputs.json"
    if not examples_path.exists():
        save_json(examples_path, [{"id": ex.id, "context": ex.context, "choices": ex.choices, "label": ex.label}
                                  for ex in examples[:512]])
    eval_settings = {"batch_size": args.batch_size, "logits_chunk": args.logits_chunk,
                     "device": device, "pad_token": (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                                                       else tokenizer.eos_token_id)}
    trace_token = calibration[0].tokens[0]
    failures = []
    for condition in CONDITIONS:
        if args.conditions and condition.name not in args.conditions:
            continue
        path = args.output / f"{condition.name}.json"
        error_file = args.output / f"{condition.name}.error.json"
        if path.exists():
            log_progress(f"Skipping completed condition {condition.name}")
            continue
        log_progress(f"Running {condition.name}: applying weights and measuring compression diagnostics")
        try:
            resources, compensation = apply_condition(
                model, modules, originals, stats, condition, pruning, quantization, excluded, device
            )
            if compensation:
                scale_file = args.output / f"{condition.name}.channel_scales.npz"
                np.savez_compressed(scale_file, **compensation)
                resources["compensating_channel_scales"] = scale_file.name
            log_progress(f"{condition.name}: starting latency and memory benchmarks")
            timings = benchmark(model, device, trace_token, repetitions=args.repetitions, progress=True)
            result = {
                "condition": condition.name, "family": condition.family, "level": condition.level,
                "model_signature": signature, "resources": resources, "timings": timings,
                "development": perplexity(model, development,
                                          dict(eval_settings, progress_label=f"{condition.name} development")),
                "perplexity": {
                    name: perplexity(model, windows[name],
                                     dict(eval_settings, progress_label=f"{condition.name} {name}"))
                    for name in SUITES
                },
                "hellaswag": hellaswag(model, examples[:condition.hellaswag_size],
                                       dict(eval_settings, progress_label=f"{condition.name} HellaSwag choices")),
            }
            save_json(path, result)
            log_progress(f"{condition.name}: saved {path}")
            error_file.unlink(missing_ok=True)
        except (torch.OutOfMemoryError, FloatingPointError) as exc:
            save_json(error_file, {"condition": condition.name, "error": str(exc), "type": type(exc).__name__})
            failures.append(condition.name)
            log_progress(f"{condition.name}: {type(exc).__name__}; details saved to {error_file}")
        if failures and device.type == "cuda":
            torch.cuda.empty_cache()
    if failures:
        raise SystemExit("Failed conditions saved individually: " + ", ".join(failures))


if __name__ == "__main__":
    main()
