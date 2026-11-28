"""Make supplemental Task 1 figures and statistics from saved experiment files."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..analyze import PAIRS, aligned, comparisons, qualitative, summary
from ..run import CONDITIONS, SUITES, save_json


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path):
    fig.savefig(path, dpi=180)
    plt.close(fig)


def mask_disagreement(allocation, output, figures):
    groups = {}
    rows = []
    for name, entry in allocation["projection_diagnostics"].items():
        layer, projection = name.split(".", 1)
        for level, overlap in entry["pruning"]["wanda_magnitude_removed_set_overlap"].items():
            sparsity = round(float(level) * 100)
            disagreement = 100 * (1 - overlap)
            groups.setdefault((sparsity, projection), []).append(disagreement)
            rows.append(dict(layer=int(layer), projection=projection,
                             sparsity_pct=sparsity, disagreement_pct=disagreement))
    write_csv(output / "mask_disagreement.csv", rows)
    projections = list(dict.fromkeys(row["projection"] for row in rows))
    levels = sorted({row["sparsity_pct"] for row in rows})
    fig, axes = plt.subplots(1, len(levels), figsize=(12, 4), sharey=True,
                             constrained_layout=True, squeeze=False)
    grouped = []
    for level, axis in zip(levels, axes[0]):
        values = [groups[level, projection] for projection in projections]
        axis.boxplot(values, patch_artist=True, boxprops={"facecolor": "#a7d1cb"})
        axis.set_xticks(range(1, len(projections) + 1), projections, rotation=40, ha="right")
        axis.set_title(f"{level}% sparsity")
        axis.grid(axis="y", alpha=.25)
        for projection, observations in zip(projections, values):
            q1, median, q3 = np.quantile(observations, [.25, .5, .75])
            grouped.append(dict(projection=projection, sparsity_pct=level, n_layers=len(observations),
                                q1_pct=q1, median_pct=median, q3_pct=q3))
    axes[0, 0].set_ylabel("Wanda-removed weights kept by magnitude (%)")
    write_csv(output / "mask_disagreement_by_projection.csv", grouped)
    save_figure(fig, figures / "task1_mask_disagreement.png")


def budget_intervals(results, confidence, output, figures):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    rows = []
    for axis, dataset in zip(axes, (*SUITES, "hellaswag")):
        labels = []
        for index, (first, second) in enumerate(PAIRS):
            pair = confidence[f"{first}_minus_{second}"]
            is_accuracy = dataset == "hellaswag"
            n = (pair["hellaswag_examples"] if is_accuracy
                 else len(results[first]["perplexity"][dataset]["windows"]))
            labels.append(f"{first} − {second} (n={n:,})")
            for metric, interval in pair[dataset].items():
                rows.append(dict(condition=first, comparator=second, dataset=dataset, metric=metric, n_paired=n,
                                 difference=interval["difference"], lower_95=interval["ci95"][0],
                                 upper_95=interval["ci95"][1]))
            interval = pair[dataset]["correct_norm" if is_accuracy else "mean_nll"]
            values = np.array([interval["difference"], *interval["ci95"]])
            # For each paired resample, exp(NLL_left − NLL_right) is the PPL ratio.
            point, lower, upper = 100 * (values if is_accuracy else np.expm1(values))
            rows.append(dict(condition=first, comparator=second, dataset=dataset, n_paired=n,
                             metric="normalized_accuracy_change_pp" if is_accuracy else "relative_ppl_change_pct",
                             difference=point, lower_95=lower, upper_95=upper))
            axis.hlines(index, lower, upper, color="#257478", linewidth=1.5)
            axis.scatter(point, index, color="#257478", zorder=3)
        axis.axvline(0, color="#777777", linewidth=.8)
        axis.set_yticks(range(len(labels)), labels)
        axis.invert_yaxis()
        axis.set_xlabel("HellaSwag normalized accuracy change (pp)" if is_accuracy
                        else f"{dataset} relative perplexity change (%)")
        axis.grid(axis="x", alpha=.2)
    write_csv(output / "matched_budget_intervals.csv", rows)
    save_figure(fig, figures / "task1_matched_budget_intervals.png")


def resources(results, allocation, output, figures):
    storage, timing = [], []
    for name, result in results.items():
        resource = result["resources"]
        parts = resource["eligible_storage_breakdown"]
        payload = sum(parts.get(key, 0) for key in ("fp16", "fp16_values", "codes"))
        uncompressed = resource["uncompressed_parameter_bytes"]
        packed = resource["packed_model_bytes_estimate"]
        storage.append(dict(condition=name, packed_bytes=packed, weight_payload_bytes=payload,
                            uncompressed_bytes=uncompressed, metadata_bytes=packed - payload - uncompressed,
                            **parts))
        for length, metrics in result["timings"]["prompts"].items():
            for operation, samples in (("prefill", metrics["prefill_ms"]), ("decode_64", metrics["decode_ms"])):
                q1, median, q3 = np.quantile(samples, [.25, .5, .75])
                timing.append(dict(condition=name, prompt_tokens=int(length), operation=operation,
                                   n_repetitions=len(samples), q1_ms=q1, median_ms=median, q3_ms=q3,
                                   peak_allocated_bytes=metrics["peak_allocated_bytes"],
                                   compression_seconds=resource["compression_seconds"],
                                   diagnostic_seconds=resource["post_compression_diagnostic_seconds"]))
    write_csv(output / "packed_storage_breakdown.csv", storage)
    write_csv(output / "timing_repetitions_summary.csv", timing)
    save_json(output / "shared_calibration_cost.json", {
        "activation_collection_seconds": allocation["calibration"]["collect_seconds"],
        "projection_probe_seconds": allocation["calibration"]["probe_seconds"],
        "pruning_allocation_seconds": allocation["pruning_allocation_seconds"],
        "mixed_precision_allocation_seconds": {
            level: row["allocation_seconds"] for level, row in allocation["mixed_precision_optimizer"].items()
        },
    })
    labels = {"fp16": "FP16", "p2_50": "Wanda 50%", "q2_int4": "Q2 INT4", "q2_int3": "Q2 INT3"}
    by_name = {row["condition"]: row for row in summary(results)}
    storage_by_name = {row["condition"]: row for row in storage}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    positions = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for key, label, color in (("weight_payload_bytes", "Eligible weight payload", "#257478"),
                              ("uncompressed_bytes", "Uncompressed parameters", "#a7d1cb"),
                              ("metadata_bytes", "Mask / quantization metadata", "#d68955")):
        size = [storage_by_name[name][key] / 2**30 for name in labels]
        axes[0].bar(positions, size, bottom=bottom, label=label, color=color)
        bottom += size
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("Estimated packed storage (GiB)")
    axes[1].bar(positions, [by_name[name]["peak_allocated_after_2048_bytes"] / 2**30 for name in labels],
                color="#257478")
    axes[1].set_ylabel("Peak allocated GPU memory (GiB)")
    axes[2].bar(positions, [by_name[name]["decode64_after_2048_ms"] for name in labels], color="#257478")
    axes[2].set_ylabel("Median 64-token decode (ms)")
    for axis in axes:
        axis.set_xticks(positions, list(labels.values()), rotation=25, ha="right")
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    fig.suptitle("Storage estimate and GPU measurements at 2,048 prompt tokens")
    save_figure(fig, figures / "task1_packed_vs_measured.png")


def hellaswag_flips(results, cases, output, figures):
    baseline = results["fp16"]["hellaswag"]["examples"]
    common_n = min(result["hellaswag"]["n"] for result in results.values())
    common_ids = {row["id"] for row in baseline[:common_n]}
    rows = []
    for name, result in results.items():
        if name == "fp16":
            continue
        examples = result["hellaswag"]["examples"]
        common = [row for row in examples if row["id"] in common_ids]
        if len(common) != common_n:
            raise ValueError(f"{name} is missing an example from the common HellaSwag subset")
        for subset, current in (("all_matched", examples), (f"common_{common_n}", common)):
            reference = aligned(current, baseline)
            for metric, scoring in (("correct", "raw"), ("correct_norm", "normalized")):
                lost = sum(a[metric] and not b[metric] for a, b in zip(reference, current))
                gained = sum(not a[metric] and b[metric] for a, b in zip(reference, current))
                rows.append(dict(condition=name, subset=subset, scoring=scoring, n_paired=len(current),
                                 fp16_correct_to_wrong=lost, fp16_wrong_to_correct=gained,
                                 net_delta_pp=100 * (gained - lost) / len(current)))
    write_csv(output / "hellaswag_answer_flips.csv", rows)
    scores = []
    for case in cases["cases"]:
        for method, row in case["conditions"].items():
            for index, ending in enumerate(case["choices"]):
                scores.append(dict(id=case["id"], context=case["context"], condition=method,
                                   choice=index, ending=ending, is_correct_ending=index == row["label"],
                                   raw_score=row["scores"][index], normalized_score=row["normalized_scores"][index],
                                   selected_normalized=index == row["prediction_norm"]))
    write_csv(output / "hellaswag_fixed_case_scores.csv", scores)
    series = [row for row in rows if row["subset"] == f"common_{common_n}" and row["scoring"] == "normalized"]
    fig, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    index = np.arange(len(series))
    axis.barh(index, [-100 * row["fp16_correct_to_wrong"] / common_n for row in series],
              label="FP16 correct → wrong", color="#c86b54")
    axis.barh(index, [100 * row["fp16_wrong_to_correct"] / common_n for row in series],
              label="FP16 wrong → correct", color="#257478")
    axis.set_yticks(index, [row["condition"] for row in series])
    axis.invert_yaxis()
    axis.set_xlabel(f"Fraction of the same {common_n:,} examples (%)")
    axis.axvline(0, color="#777777", linewidth=.8)
    axis.legend()
    save_figure(fig, figures / "task1_hellaswag_answer_flips.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/task1"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures/task1"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    signature = read(args.results / "run.json")["signature"]
    results = {}
    for condition in CONDITIONS:
        path = args.results / f"{condition.name}.json"
        if not path.is_file():
            parser.error(f"Missing saved condition: {path}")
        result = read(path)
        if result["model_signature"] != signature:
            parser.error(f"Incompatible run signature in {path}")
        results[condition.name] = result
    allocation = read(args.results / "allocations.json")
    inputs = read(args.results / "hellaswag_inputs.json")
    output = args.results / "report_evidence"
    output.mkdir(exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    mask_disagreement(allocation, output, args.figures)
    budget_intervals(results, comparisons(results, args.bootstrap), output, args.figures)
    resources(results, allocation, output, args.figures)
    hellaswag_flips(results, qualitative(results, inputs), output, args.figures)
    print(f"Tables: {output}")
    print(f"Figures: {args.figures}")


if __name__ == "__main__":
    main()
