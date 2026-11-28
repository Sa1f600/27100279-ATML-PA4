"""Part A/B/C report tables and figures from saved Task 2 runs."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .kv_storage import POLICIES
from .utils import log_progress, save

KV_METRICS = ("correct", "answer_nll", "post_question_kl_fp16_to_policy",
              "evidence_fp16_retained", "prefix_serialized_bytes", "prefix_fraction_of_fp16",
              "actual_live_packed_bytes", "shared_suffix_and_decode_logical_fp16_bytes",
              "prefix_selection_and_packing_ms", "prefill_ms", "question_scoring_ms",
              "suffix_ms", "decode_ms", "prefill_peak_allocated_bytes", "policy_peak_allocated_bytes")


def read(path):
    return json.loads(path.read_text())


def csv_table(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def timings(rows, names, descriptor):
    table = []
    for row in rows:
        for name in names:
            stats = row.get(name)
            record = {key: row[key] for key in descriptor if key in row}
            status = row.get("status", "ok")
            record.update(phase=name, status=status.get(name) if isinstance(status, dict) else status)
            if stats:
                record.update(ms_median=statistics.median(stats["ms"]), samples=len(stats["ms"]),
                              peak_allocated_bytes=stats["peak_allocated_bytes"],
                              peak_reserved_bytes=stats["peak_reserved_bytes"])
                record["backend"] = ",".join(stats.get("dispatch", {}).get("aten_operators", []))
            if row.get("output_error"):
                record["output_relative_l2"] = row["output_error"]["relative_l2"]
                record["output_max_abs"] = row["output_error"]["max_abs"]
            for label, error in zip(("q", "k", "v"), row.get("gradient_error_q_k_v", [])):
                record[f"{label}_relative_l2"] = error["relative_l2"]
                record[f"{label}_max_abs"] = error["max_abs"]
            for key in ("positions_or_pairs", "persistent_state_bytes_per_layer_batch", "mask_bytes",
                        "implementation", "serialized_bytes"):
                if key in row:
                    record[key] = row[key]
            table.append(record)
    return table


def line_groups(rows, field, key):
    grouped = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            grouped[key(row)].append((row["length"], row[field]))
    return {name: sorted(values) for name, values in grouped.items()}


def attention_report(source, output, figures):
    table = timings(read(source)["conditions"], ("forward", "forward_backward"), ("method", "length", "dtype"))
    csv_table(output / "attention.csv", table)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for column, phase in enumerate(("forward", "forward_backward")):
        subset = [row for row in table if row["phase"] == phase]
        for axis, field, label in ((axes[0, column], "ms_median", "Latency (ms)"),
                                   (axes[1, column], "peak_allocated_bytes", "Peak allocated (MiB)")):
            for name, points in line_groups(subset, field, lambda row: f"{row['method']} {row['dtype']}").items():
                x, y = zip(*points)
                axis.plot(x, [value / 2**20 for value in y] if "bytes" in field else y, "o-", label=name)
            axis.set(xlabel="Sequence length", ylabel=label, title=phase)
            axis.set_xscale("log", base=2)
            if axis.has_data():
                axis.legend(fontsize=7)
    fig.savefig(figures / "attention_latency_memory.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for axis, phase, fields in ((axes[0], "forward", ("output_relative_l2",)),
                                 (axes[1], "forward_backward", ("q_relative_l2", "k_relative_l2", "v_relative_l2"))):
        subset = [row for row in table if row["phase"] == phase]
        for field in fields:
            for name, points in line_groups(subset, field, lambda row: f"{row['method']} {row['dtype']}").items():
                x, y = zip(*points)
                axis.plot(x, [max(v, 1e-12) for v in y], "o-", label=f"{name} {field.split('_')[0]}")
        axis.set(xlabel="Sequence length", ylabel="Relative L2 error vs FP32", title=phase)
        axis.set_yscale("log")
        if axis.has_data():
            axis.legend(fontsize=6)
    fig.savefig(figures / "attention_correctness.png", dpi=160)
    plt.close(fig)


def mqar_report(source, output, figures):
    summaries, traces = [], []
    for path in sorted(source.glob("*_seed*.json")):
        row = read(path)
        settings = row["settings"]
        identity = {key: settings[key] for key in ("method", "train_K", "distribution", "seed")}
        for mode, metrics in row["test"].items():
            for key, outcome in metrics.items():
                summaries.append(dict(identity, evaluation_mode=mode, evaluation_group=key,
                                      parameters=row["parameters"], training_seconds=row["training_seconds"],
                                      **outcome))
        for step in row["curve"]:
            for group, outcome in step["development"].items():
                traces.append(dict(identity, step=step["step"], group=group,
                                   training_nll=step["training_nll"], **outcome))
    csv_table(output / "mqar_accuracy.csv", summaries)
    csv_table(output / "mqar_learning_curves.csv", traces)
    sweep = source / "mqar_sweep.json"
    if sweep.is_file():
        rows = timings(read(sweep)["conditions"], ("timing",), ("method", "length", "batch", "heads", "head_dim"))
        csv_table(output / "mqar_resources.csv", rows)
    if not summaries:
        return
    for k in (4, 8, 16):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, constrained_layout=True)
        for axis, regime in zip(axes, ("near", "far", "mixed")):
            curves = defaultdict(list)
            for entry in traces:
                if entry["train_K"] == k and entry["group"] == f"K{k}/{regime}":
                    key = f"{entry['method']}/{entry['distribution']} {entry['seed']}"
                    curves[key].append((entry["step"], entry["accuracy"]))
            for name, values in curves.items():
                axis.plot(*zip(*sorted(values)), label=name, alpha=.8)
            axis.set(xlabel="Optimizer updates", ylabel="Development accuracy", title=regime)
        if axes[-1].has_data():
            axes[-1].legend(fontsize=6)
        fig.savefig(figures / f"mqar_learning_k{k}.png", dpi=160)
        plt.close(fig)

    table = defaultdict(list)
    for row in summaries:
        k = row["train_K"]
        if row["evaluation_group"].startswith(f"K{k}/distance/"):
            distance = row["evaluation_group"].split("/")[-1]
            label = f"{row['method']}/{row['distribution']} K={k} ({row['evaluation_mode']})"
            table[label, distance].append(row["accuracy"])
    labels = list(dict.fromkeys(name for name, _ in table))
    bins = ("0-31", "32-63", "64-127", "128-255")
    matrix = [[np.mean(table[name, distance]) if table[name, distance] else np.nan for distance in bins]
              for name in labels]
    if matrix:
        fig, axis = plt.subplots(figsize=(9, max(4, len(labels) * .35)), constrained_layout=True)
        image = axis.imshow(matrix, aspect="auto", vmin=0, vmax=1)
        axis.set_xticks(range(len(bins)), bins)
        axis.set_yticks(range(len(labels)), labels, fontsize=8)
        axis.set_xlabel("Source-to-query distance (tokens)")
        fig.colorbar(image, ax=axis, label="Mean seed query accuracy")
        fig.savefig(figures / "mqar_distance_by_load.png", dpi=160)
        plt.close(fig)


def accuracy_bootstrap(cases, first, second, repeats=2000):
    paired = np.asarray([float(row["conditions"][first]["correct"]) - float(row["conditions"][second]["correct"])
                         for row in cases])
    rng = np.random.default_rng(6304)
    samples = paired[rng.integers(0, paired.size, (repeats, paired.size))].mean(1)
    return {"mean": paired.mean().item(), "interval_95": np.quantile(samples, [.025, .975]).tolist(),
            "prompts": paired.size, "resamples": repeats}


def kv_report(source, output, figures):
    systems = source / "systems.json"
    if systems.is_file():
        table = timings(read(systems)["conditions"],
                        ("encode", "unpack", "decode_step_including_unpack_and_append",
                         "dense_fp16_step_at_same_physical_length"),
                        ("policy", "batch", "length", "kv_heads", "layers", "head_dim"))
        csv_table(output / "kv_systems.csv", table)
    cases = [read(path) for path in sorted((source / "cases").glob("*.json"))]
    if not cases:
        return
    manifest = read(source / "quality_metadata.json")
    if any(row["signature"] != manifest["signature"] for row in cases):
        raise ValueError("KV case metadata do not match the run")
    if len(cases) != 180 and not manifest["smoke"]:
        raise ValueError(f"KV quality is incomplete ({len(cases)}/180 prompts)")
    groups = defaultdict(list)
    for row in cases:
        groups[("all",)].append(row)
        for dimension in ("target_tokens", "position", "distractors"):
            groups[(dimension, row[dimension])].append(row)
        groups[("factorial", row["target_tokens"], row["position"], row["distractors"])].append(row)
    summaries = []
    for cell, items in groups.items():
        for policy in POLICIES:
            values = [row["conditions"][policy] for row in items]
            conditional = [row["conditions"][policy]["correct"] for row in items if row["conditions"]["fp16"]["correct"]]
            entry = {"cell": "/".join(map(str, cell)), "policy": policy, "prompts": len(items),
                     "accuracy_given_fp16_correct": statistics.mean(conditional) if conditional else None,
                     "fp16_correct_prompts": len(conditional)}
            for key in KV_METRICS:
                samples = [row[key] for row in values if row.get(key) is not None]
                entry[key] = statistics.mean(samples) if samples else None
            entry["accuracy"] = entry.pop("correct")
            for tensor in ("k", "v"):
                metric = [row["reconstruction"][tensor]["relative_l2"] for row in values if row["reconstruction"]]
                entry[tensor + "_reconstruction_relative_l2"] = statistics.mean(metric) if metric else None
            summaries.append(entry)
    csv_table(output / "kv_quality.csv", summaries)
    pairs = [(name, "fp16") for name in POLICIES if name != "fp16"]
    pairs.extend([("question", "recent"), ("int4_channel", "int4_token"),
                  ("hybrid", "question"), ("hybrid", "int4_channel")])
    save(output / "kv_paired_bootstrap.json",
         {f"{left}_minus_{right}": accuracy_bootstrap(cases, left, right) for left, right in pairs})
    fixed = {}
    for row in cases:
        key = (row["target_tokens"], row["position"], row["distractors"])
        fixed.setdefault(key, row)
    save(output / "kv_aligned_examples.json", list(fixed.values()))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    total = [row for row in summaries if row["cell"] == "all"]
    for axis, key, label in zip(axes, ("accuracy", "prefix_fraction_of_fp16", "answer_nll"),
                                ("Exact-match accuracy", "Prefix bytes / FP16", "Reference answer NLL")):
        axis.bar([row["policy"] for row in total], [row[key] for row in total])
        axis.tick_params(axis="x", rotation=45)
        axis.set_ylabel(label)
    fig.savefig(figures / "kv_quality_storage.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/task2"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures/task2"))
    args = parser.parse_args()
    output = args.results / "summary"
    args.figures.mkdir(parents=True, exist_ok=True)
    log_progress(f"Analysis: reading saved results from {args.results}")
    if (args.results / "attention.json").is_file():
        log_progress("Analysis: summarizing attention benchmarks")
        attention_report(args.results / "attention.json", output, args.figures)
    log_progress("Analysis: summarizing MQAR experiments")
    mqar_report(args.results / "mqar", output, args.figures)
    log_progress("Analysis: summarizing KV retrieval and systems results")
    kv_report(args.results / "kv", output, args.figures)
    log_progress(f"Analysis complete. Summary: {output}. Figures: {args.figures}")


if __name__ == "__main__":
    main()
