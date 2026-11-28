"""Part B training, evaluation and forward-only resource sweep for MQAR."""

import argparse
import gzip
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .utils import digest, environment, format_duration, log_progress, read_jsonl, save, timed

REGIMES = ("near", "far", "mixed")
LOADS = (4, 8, 16)
SEEDS = (6304, 6305, 6306)
CHECKPOINTS = {500, 1000, 1500, 2000, 3000, 4500}
RUNS = (
    *(("dense", k, "mixed") for k in LOADS), ("dense", 16, "near"),
    *(("window", k, "near") for k in LOADS), ("window", 16, "mixed"),
    *(("linear", k, "mixed") for k in LOADS),
    ("dilated", 4, "mixed"), ("dilated", 16, "mixed"),
)


def attention_mask(size, method, device):
    positions = torch.arange(size, device=device)
    distance = positions[:, None] - positions[None, :]
    local = (0 <= distance) & (distance < 64)
    if method == "window":
        return local
    dilated = (0 <= distance) & (distance <= 252) & (distance % 4 == 0)
    return torch.stack((local, local, dilated, dilated))


def linear_attention(q, k, v, block=32):
    """Causal ELU+1 recurrence, parallelized using chunk-level prefix states."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        return linear_fp32(q, k, v, block)


def linear_fp32(q, k, v, block):
    out_dtype = q.dtype
    q, k = F.elu(q.float()) + 1, F.elu(k.float()) + 1
    v = v.float()
    length = q.shape[-2]
    padding = -length % block
    q, k, v = [F.pad(tensor, (0, 0, 0, padding)).unflatten(-2, (-1, block)) for tensor in (q, k, v)]
    outer = k.transpose(-2, -1) @ v
    prefix_s = torch.cat((torch.zeros_like(outer[..., :1, :, :]), outer[..., :-1, :, :].cumsum(-3)), dim=-3)
    totals = k.sum(-2)
    prefix_z = torch.cat((torch.zeros_like(totals[..., :1, :]), totals[..., :-1, :].cumsum(-2)), dim=-2)
    weights = (q @ k.transpose(-2, -1)).tril()
    numerator = weights @ v + q @ prefix_s
    denominator = weights.sum(-1) + (q * prefix_z.unsqueeze(-2)).sum(-1)
    return (numerator / (denominator.unsqueeze(-1) + 1e-6)).flatten(-3, -2)[..., :length, :].to(out_dtype)


def operator(q, k, v, method, mask=None):
    if method == "linear":
        return linear_attention(q, k, v)
    if method == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if method == "topk":
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        positions = torch.arange(q.shape[-2], device=q.device)
        scores.masked_fill_(positions[:, None] < positions, -torch.inf)
        chosen = scores.topk(min(64, q.shape[-2]), dim=-1)
        weights = torch.zeros_like(scores).scatter_(-1, chosen.indices, chosen.values.softmax(-1))
        return weights @ v
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 3 * 128)
        self.out = nn.Linear(128, 128)
        self.mlp = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))

    def forward(self, x, method, mask):
        b, length, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, length, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind()
        x = x + self.out(operator(q, k, v, method, mask).transpose(1, 2).reshape(b, length, 128))
        return x + self.mlp(self.norm2(x))


class MQAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 128)
        self.blocks = nn.ModuleList(Block() for _ in range(2))
        self.norm = nn.LayerNorm(128)
        self.classifier = nn.Linear(128, 64)
        angles = torch.arange(256)[:, None] * 10000 ** (-torch.arange(0, 128, 2) / 128)
        self.register_buffer("positions", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))
        for method in ("window", "dilated"):
            self.register_buffer(method + "_mask", attention_mask(256, method, "cpu"), persistent=False)

    def forward(self, tokens, queries, method):
        x = self.embedding(tokens) + self.positions[:tokens.shape[1]]
        mask = getattr(self, method + "_mask", None)
        for block in self.blocks:
            x = block(x, method, mask)
        x = self.norm(x)
        return self.classifier(x.gather(1, queries[..., None].expand(-1, -1, 128)))


def generator_from(course):
    path = course / "scripts/mqar_generator.py"
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("course_mqar_generator", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module.make_example, digest(path)


def validate(row):
    tokens, k = row["tokens"], row["K"]
    positions, sources, answers, distances = (row[name] for name in
                                              ("query_positions", "source_positions", "answer_ids", "distances"))
    keys, values = tokens[:2*k:2], tokens[1:2*k:2]
    assert len(tokens) == 256 and k in LOADS and len(set(keys)) == len(set(values)) == k
    assert all(64 <= key <= 127 for key in keys) and all(128 <= value <= 191 for value in values)
    assert all(len(field) == k for field in (positions, sources, answers, distances))
    assert len(set(positions)) == k and set(answers) == set(values)
    assert all(2 <= token <= 63 for i, token in enumerate(tokens[2*k:], 2*k) if i not in positions)
    for query, source, answer, distance in zip(positions, sources, answers, distances):
        assert 2*k < query < 256 and 0 <= source < 2*k and source % 2 == 0
        assert query - source == distance and 1 <= distance <= 250
        assert tokens[source] == tokens[query] and tokens[source + 1] == answer
        if row["regime"] == "near":
            assert distance < 64
        elif row["regime"] == "far":
            assert 128 <= distance <= 250
    return row


def load_split(course, name, expected):
    path = course / f"data/mqar/mqar_{name}.jsonl.gz"
    rows = [validate(row) for row in read_jsonl(path)]
    groups = Counter((row["K"], row["regime"]) for row in rows)
    if groups != Counter({(k, regime): expected for k in LOADS for regime in REGIMES}):
        raise ValueError(f"Unexpected {name} group sizes: {groups}")
    return rows, digest(path)


def batch_tensors(rows, device):
    return [torch.tensor(values, device=device) for values in
            ([row["tokens"] for row in rows], [row["query_positions"] for row in rows],
             [[answer - 128 for answer in row["answer_ids"]] for row in rows])]


def distance_bin(distance):
    for left, right in ((0, 32), (32, 64), (64, 128), (128, 256)):
        if left <= distance < right:
            return f"{left}-{right - 1}"
    raise ValueError(f"Invalid distance {distance}")


@torch.inference_mode()
def evaluate(model, rows, method, device, batch_size, predictions=None, progress_label=None):
    model.eval()
    totals = defaultdict(lambda: [0, 0, 0.])
    if progress_label:
        start = time.perf_counter()
        processed, next_report = 0, 1
        log_progress(f"{progress_label}: evaluating {len(rows):,} sequences")
    for k in LOADS:
        selected = [(index, row) for index, row in enumerate(rows) if row["K"] == k]
        for first in range(0, len(selected), batch_size):
            batch = selected[first:first + batch_size]
            tokens, queries, targets = batch_tensors([row for _, row in batch], device)
            logits = model(tokens, queries, method).float()
            predicted = logits.argmax(-1).tolist()
            losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").reshape(-1, k).tolist()
            for (index, row), pred, nll in zip(batch, predicted, losses):
                if predictions is not None:
                    predictions.append({
                        "index": index, "K": k, "regime": row["regime"],
                        "query_positions": row["query_positions"], "source_positions": row["source_positions"],
                        "distances": row["distances"], "answer_ids": row["answer_ids"],
                        "predicted_ids": [x + 128 for x in pred],
                    })
                for value, expected, distance, loss in zip(pred, row["answer_ids"], row["distances"], nll):
                    if not math.isfinite(loss):
                        raise FloatingPointError("Non-finite MQAR evaluation loss")
                    for key in (f"K{k}/{row['regime']}", f"K{k}/distance/{distance_bin(distance)}",
                                f"K{k}/{row['regime']}/{distance_bin(distance)}", f"K{k}/all"):
                        slot = totals[key]
                        slot[0] += 1
                        slot[1] += value + 128 == expected
                        slot[2] += loss
            if progress_label:
                processed += len(batch)
                if processed >= next_report or processed == len(rows):
                    log_progress(f"{progress_label}: {processed:,}/{len(rows):,} sequences "
                                 f"({format_duration(time.perf_counter() - start)} elapsed)")
                    next_report = processed + 256
    return {key: {"queries": n, "correct": correct, "accuracy": correct / n, "mean_nll": nll / n}
            for key, (n, correct, nll) in sorted(totals.items())}


def rate(step, total):
    if step <= 200:
        return 8e-4 * step / 200
    return 8e-4 * (1 - .85 * (step - 200) / (total - 200))


def run_name(method, k, distribution, seed):
    return f"{method}_k{k}_{distribution}_seed{seed}"


def write_gzip(path, rows):
    temporary = path.with_suffix(".gz.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as file:
        for row in rows:
            file.write(json.dumps(row, separators=(",", ":")) + "\n")
    temporary.replace(path)


def optimizer_update(model, optimizer, scaler, batch, method, update_lr, device):
    tokens, queries, targets = batch
    optimizer.param_groups[0]["lr"] = update_lr
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(tokens, queries, method)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite MQAR training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            return loss.item()
    raise FloatingPointError("MQAR loss scaling failed to produce a finite update")


def train(args, method, k, distribution, seed, make_example, development, test, source, curriculum=None):
    name = run_name(method, k, distribution, seed)
    result_path = args.output / f"{name}.json"
    prediction_path = args.output / f"{name}.predictions.jsonl.gz"
    checkpoint = args.checkpoints / f"{name}.pt"
    fixed = {"method": method, "train_K": k, "distribution": distribution, "seed": seed,
             "steps": args.steps, "batch_size": args.batch_size, "amp": args.amp,
             "curriculum": curriculum, "sources": source}
    if result_path.is_file():
        if json.loads(result_path.read_text())["settings"] != fixed:
            raise ValueError(f"Settings changed for {result_path}")
        log_progress(f"B: skipping completed run {name}")
        return
    device = torch.device(args.device)
    torch.manual_seed(seed)
    model = MQAR().to(device)
    params = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=.01)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp and device.type == "cuda")
    first, curve, training_seconds = 1, [], 0.
    if checkpoint.is_file():
        log_progress(f"B: {name}: loading checkpoint {checkpoint}")
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["settings"] != fixed:
            raise ValueError(f"Settings changed for {checkpoint}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        first, curve, training_seconds = state["step"] + 1, state["curve"], state["train_seconds"]
    log_progress(f"B: {name}: {first - 1:,}/{args.steps:,} updates complete; batch size {args.batch_size}")
    run_start = time.perf_counter()
    stream_name = f"k{k}_{distribution}_seed{seed}_batch{args.batch_size}_{source['generator_sha256'][:12]}"
    if curriculum:
        stream_name += f"_{curriculum['initial_regime']}"
    stream = args.output / "training_queries" / stream_name
    stream.mkdir(parents=True, exist_ok=True)
    trace = []
    checkpoints = sorted({step for step in CHECKPOINTS if step <= args.steps} | {args.steps})
    output_fields = ("id", "regime", "query_positions", "source_positions", "answer_ids", "distances")
    loss_sum, observations = 0., 0
    dev_rows = [row for row in development if row["K"] == k]
    interval_start = time.perf_counter()
    last_report = interval_start
    for step in range(first, args.steps + 1):
        model.train()
        regime = curriculum["initial_regime"] if curriculum and step <= curriculum["initial_updates"] else (
            "mixed" if curriculum else distribution
        )
        index = (seed - SEEDS[0]) * 1_000_000 + (step - 1) * args.batch_size
        batch = [validate(make_example("train", k, regime, index + i)) for i in range(args.batch_size)]
        trace_path = stream / f"through_update_{next(end for end in checkpoints if end >= step):04d}.jsonl.gz"
        if not trace_path.exists():
            trace.extend({"generator_index": index + i, **{key: row[key] for key in output_fields}}
                         for i, row in enumerate(batch))
        loss_sum += optimizer_update(model, optimizer, scaler, batch_tensors(batch, device),
                                     method, rate(step, args.steps), device)
        observations += 1
        now = time.perf_counter()
        if step == first or step % args.progress_every == 0 or step == args.steps or now - last_report >= 30:
            elapsed = now - run_start
            remaining = elapsed / (step - first + 1) * (args.steps - step)
            eta = f", training ETA {format_duration(remaining)}" if step - first >= 9 and step < args.steps else ""
            log_progress(f"B: {name}: step {step:,}/{args.steps:,}, train NLL {loss_sum / observations:.3f}, "
                         f"{format_duration(elapsed)} elapsed this session{eta}")
            last_report = now
        if step in CHECKPOINTS or step == args.steps:
            if trace:
                log_progress(f"B: {name}: saving training-query data through step {step:,}")
                write_gzip(trace_path, trace)
                trace.clear()
            training_seconds += time.perf_counter() - interval_start
            development_metrics = evaluate(model, dev_rows, method, device, args.batch_size,
                                           progress_label=f"B: {name} step {step:,} development")
            curve.append({"step": step, "training_nll": loss_sum / observations,
                          "development": development_metrics})
            log_progress(f"B: {name}: writing checkpoint for step {step:,}")
            temporary = checkpoint.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "scaler": scaler.state_dict(),
                        "optimizer": optimizer.state_dict(), "step": step, "curve": curve,
                        "train_seconds": training_seconds, "settings": fixed}, temporary)
            temporary.replace(checkpoint)
            log_progress(f"B: {name}: saved checkpoint at step {step:,}; "
                         f"development accuracy {development_metrics[f'K{k}/all']['accuracy']:.1%}")
            loss_sum, observations = 0., 0
            interval_start = time.perf_counter()

    start = time.perf_counter()
    decoded = []
    metrics = {method: evaluate(model, test, method, device, args.batch_size, decoded,
                                progress_label=f"B: {name} test")}
    if method == "dense":
        masked = []
        metrics["window_test_only"] = evaluate(model, test, "window", device, args.batch_size, masked,
                                               progress_label=f"B: {name} test-only window")
    else:
        masked = []
    log_progress(f"B: {name}: writing predictions and metrics")
    write_gzip(prediction_path, (dict(row, evaluation_mask=mode)
                                 for mode, rows in ((method, decoded), ("window_test_only", masked))
                                 for row in rows))
    save(result_path, {"settings": fixed, "environment": environment(device), "parameters": params,
                       "label_chance": 1 / 64, "in_example_chance": {k: 1 / k for k in LOADS},
                       "curve": curve, "test": metrics, "training_seconds": training_seconds,
                       "test_seconds": time.perf_counter() - start, "checkpoint": str(checkpoint),
                       "training_index": "(seed-6304)*1000000 + (update-1)*batch_size + slot",
                       "training_queries": str(stream.relative_to(args.output)),
                       "test_predictions": prediction_path.name})
    log_progress(f"B: {name}: saved {result_path}")


def choose_curriculum(output, seeds):
    values = []
    for seed in seeds:
        path = output / (run_name("dilated", 16, "mixed", seed) + ".json")
        if not path.is_file():
            raise ValueError("Run the K=16 mixed local/dilated baselines before the intervention")
        entry = json.loads(path.read_text())
        if entry["settings"]["steps"] != 4500:
            raise ValueError("Use full baseline runs to choose the intervention")
        dev = entry["curve"][-1]["development"]
        values.append(dev["K16/near"]["accuracy"] - dev["K16/far"]["accuracy"])
    positive_gap = sum(values) / len(values) > 0
    return {"selected_using": "final-development accuracy gap of the K=16 mixed local/dilated comparator",
            "near_minus_far_by_seed": values, "initial_regime": "far" if positive_gap else "near",
            "initial_updates": 1500, "remaining_regime": "mixed", "remaining_updates": 3000,
            "prediction": ("Improve far recall with far-first exposure if far accuracy trails on development."
                           if positive_gap else "Improve near recall with near-first exposure."),
            "persistent_state_change_bytes": 0, "attended_positions_change": 0}


def sweep(args):
    device = torch.device(args.device)
    rows = []
    methods = ("dense", "window", "dilated", "linear", "topk")
    log_progress(f"B sweep: starting forward-only operator timings on {device}")
    for length in ((256,) if args.smoke else (256, 1024, 4096, 8192)):
        generator = torch.Generator().manual_seed(6304 + length)
        inputs = tuple(torch.randn(2, 4, length, 32, generator=generator).to(device, torch.float16)
                       for _ in range(3))
        for method in methods:
            row = {"method": method, "length": length, "batch": 2, "heads": 4, "head_dim": 32}
            dtype_bytes = inputs[0].element_size()
            local = sum(min(64, i + 1) for i in range(length))
            dilated = sum(min(64, i // 4 + 1) for i in range(length))
            dense_pairs = length * (length + 1) // 2
            row["positions_or_pairs"] = {
                "dense": 4 * dense_pairs, "window": 4 * local, "dilated": 2 * (local + dilated),
                "topk": 4 * dense_pairs, "linear": None,
            }[method]
            row["pairs_description"] = ("candidate score evaluations per sequence across four heads"
                                        if method == "topk" else "causally available pairs per sequence across heads")
            row["persistent_state_bytes_per_layer_batch"] = (
                2 * 4 * (32 * 32 + 32) * 4 if method == "linear"
                else 2 * 4 * 2 * 32 * dtype_bytes * (min(length, 64) if method == "window" else length)
            )
            if method == "dilated":
                retained = 2 * min(length, 64) + 2 * min(length, 253)
                row["persistent_state_bytes_per_layer_batch"] = 2 * retained * 2 * 32 * dtype_bytes
            row["implementation"] = {
                "dense": "SDPA causal", "window": "SDPA dense boolean mask",
                "dilated": "SDPA dense per-head boolean mask",
                "linear": "FP32 chunk-prefix S/z tensors with exact within-chunk causal weights",
                "topk": "Dense scores, explicit causal mask, top-64 selection and dense weighted matmul",
            }[method]
            try:
                mask = attention_mask(length, method, device) if method in {"window", "dilated"} else None
                row["mask_bytes"] = mask.numel() if mask is not None else 0
                with torch.inference_mode():
                    row["timing"] = timed(lambda: operator(*inputs, method, mask), device,
                                          2 if args.smoke else 10, progress_label=f"B sweep: T={length:,} {method}")
                row["status"] = "ok"
                del mask
            except RuntimeError as exc:
                row["status"] = f"{type(exc).__name__}: {exc}"
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            rows.append(row)
            log_progress(f"B sweep: T={length:,} {method}: {row['status']}")
        save(args.output / "mqar_sweep.json", {"environment": environment(device), "conditions": rows})
    log_progress(f"B sweep: saved {args.output / 'mqar_sweep.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "intervention", "sweep"))
    parser.add_argument("--course", type=Path, default=Path("/content/atml-pa4-datasets"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("results/task2/mqar"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/task2/mqar"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--amp", action="store_true", help="Use FP16 autocast for every compared training run")
    parser.add_argument("--progress-every", type=int, default=50, metavar="STEPS",
                        help="Print training progress every N optimizer steps (default: 50)")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    if args.smoke and args.device == "cpu":
        torch.set_num_threads(1)
    if args.smoke:
        args.output, args.checkpoints = args.output / "smoke", args.checkpoints / "smoke"
    if args.phase == "sweep":
        sweep(args)
        return
    args.steps, args.batch_size = (2, 4) if args.smoke else (4500, 32)
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    log_progress(f"B: loading staff MQAR generator and development data from {args.course}")
    make_example, generator_hash = generator_from(args.course)
    development, dev_hash = load_split(args.course, "development", 256)
    log_progress(f"B: development ready ({len(development):,} sequences); loading test data")
    test, test_hash = load_split(args.course, "test", 1024)
    log_progress(f"B: test ready ({len(test):,} sequences); checking generator invariants")
    sources = {"generator_sha256": generator_hash, "development_sha256": dev_hash, "test_sha256": test_hash}
    for k in LOADS:
        for regime in REGIMES:
            for i in range(16):
                validate(make_example("train", k, regime, i))
    if args.smoke:
        development = [next(row for row in development if row["K"] == k and row["regime"] == regime)
                       for k in LOADS for regime in REGIMES]
        test = [next(row for row in test if row["K"] == k and row["regime"] == regime)
                for k in LOADS for regime in REGIMES]
    curriculum = None
    if args.phase == "intervention":
        if args.smoke:
            parser.error("The intervention is selected from the full baseline development results")
        if set(args.seeds) != set(SEEDS):
            parser.error("Use all three seeds for the intervention")
        curriculum = choose_curriculum(args.output, args.seeds)
        save(args.output / "intervention_plan.json", curriculum)
        runs = (("dilated", 16, "intervention"),)
    else:
        runs = (("dense", 4, "mixed"), ("linear", 4, "mixed"), ("dilated", 4, "mixed")) if args.smoke else RUNS
    seeds = args.seeds[:1] if args.smoke else args.seeds
    total = len(seeds) * len(runs)
    log_progress(f"B: {args.phase} suite has {total} runs with {args.steps:,} updates each")
    for index, (seed, (method, k, distribution)) in enumerate(
        ((seed, run) for seed in seeds for run in runs), 1
    ):
        log_progress(f"B: run {index}/{total}: {run_name(method, k, distribution, seed)}")
        train(args, method, k, distribution, seed, make_example, development, test, sources, curriculum)
    log_progress(f"B: {args.phase} suite complete; results in {args.output}")


if __name__ == "__main__":
    main()
