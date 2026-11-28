"""Summarize Task 1 runs and generate paired intervals and figures."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

from .run import CONDITIONS, SEED, SUITES, save_json

PAIRS = (("p3_50", "p2_50"), ("p3_75", "p2_75"), ("q3_int4", "q2_int4"),
         ("q3_int3", "q2_int3"), ("wanda_2of4_50", "p2_50"))


def aligned(left, right):
    by_id = {row["id"]: row for row in right}
    if {row["id"] for row in left} - by_id.keys():
        raise ValueError("Cannot align evaluation IDs")
    return [by_id[row["id"]] for row in left]


def bootstrap(left, right, fields, repetitions, seed=SEED, pooled=False):
    right = aligned(left, right)
    rng = np.random.default_rng(seed)
    left_values = np.array([[item[field] for field in fields] for item in left], dtype=float)
    right_values = np.array([[item[field] for field in fields] for item in right], dtype=float)
    samples = []
    if pooled and not np.array_equal(left_values[:, 1], right_values[:, 1]):
        raise ValueError("Paired perplexity windows have different scored-token counts")
    for start in range(0, repetitions, 256):
        draw = rng.integers(0, len(left), size=(min(256, repetitions - start), len(left)))
        if pooled:
            denominator = left_values[:, 1][draw].sum(axis=1)
            left_mean = left_values[:, 0][draw].sum(axis=1) / denominator
            right_mean = right_values[:, 0][draw].sum(axis=1) / denominator
            samples.append(np.stack([left_mean - right_mean, np.exp(left_mean) - np.exp(right_mean)], axis=1))
        else:
            samples.append((left_values - right_values)[draw].mean(axis=1))
    bounds = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0).T.tolist()
    if pooled:
        means = [values[:, 0].sum() / values[:, 1].sum() for values in (left_values, right_values)]
        effect = [means[0] - means[1], math.exp(means[0]) - math.exp(means[1])]
    else:
        effect = (left_values - right_values).mean(axis=0)
    names = ("mean_nll", "perplexity") if pooled else fields
    return {key: {"difference": float(change), "ci95": interval}
            for key, change, interval in zip(names, effect, bounds)}


def comparisons(results, repetitions):
    findings = {}
    for first, second in PAIRS:
        if first not in results or second not in results:
            continue
        left, right = results[first], results[second]
        l_examples = left["hellaswag"]["examples"]
        r_examples = right["hellaswag"]["examples"][:len(l_examples)]
        findings[f"{first}_minus_{second}"] = {
            name: bootstrap(left["perplexity"][name]["windows"], right["perplexity"][name]["windows"],
                            ("nll", "n"), repetitions, pooled=True)
            for name in SUITES
        }
        findings[f"{first}_minus_{second}"]["hellaswag"] = bootstrap(
            l_examples, r_examples, ("correct", "correct_norm"), repetitions
        )
        findings[f"{first}_minus_{second}"]["hellaswag_examples"] = len(l_examples)
    return findings


def summary(results):
    rows = []
    base = results.get("fp16")
    for condition, result in results.items():
        resource = result["resources"]
        quality = result["hellaswag"]
        base_examples = aligned(quality["examples"], base["hellaswag"]["examples"]) if base else []
        packed = resource["packed_model_bytes_estimate"]
        row = {
            "condition": condition, "eligible_sparsity": resource["eligible_sparsity"],
            "eligible_nonzero_weights": resource["eligible_nonzero_weights"],
            "packed_model_bytes_estimate": packed,
            "dense_fp16_parameter_bytes": resource["dense_fp16_parameter_bytes"],
            "packed_budget_bytes": resource["packed_budget_bytes"],
            "nominal_bits_per_eligible_weight": resource["nominal_bits_per_eligible_weight"],
            "compression_seconds": resource["compression_seconds"],
            "calibration_relative_mse": resource["mean_projection_calibration_relative_mse"],
            "development_mean_nll": result["development"]["mean_nll"],
            "acc": quality["acc"], "acc_norm": quality["acc_norm"], "hellaswag_n": quality["n"],
        }
        for suite in SUITES:
            row[f"{suite}_ppl"] = result["perplexity"][suite]["perplexity"]
            row[f"{suite}_mean_nll"] = result["perplexity"][suite]["mean_nll"]
            row[f"{suite}_scored_tokens"] = result["perplexity"][suite]["scored_tokens"]
        if base:
            row["packed_fraction_of_fp16"] = packed / base["resources"]["packed_model_bytes_estimate"]
            row["acc_delta_fp16"] = quality["acc"] - statistics.mean(ex["correct"] for ex in base_examples)
            row["acc_norm_delta_fp16"] = quality["acc_norm"] - statistics.mean(
                ex["correct_norm"] for ex in base_examples
            )
            for suite in SUITES:
                row[f"{suite}_ppl_delta_fp16"] = row[f"{suite}_ppl"] - base["perplexity"][suite]["perplexity"]
        for length, timing in result["timings"]["prompts"].items():
            row[f"prefill_{length}_ms"] = statistics.median(timing["prefill_ms"])
            row[f"decode64_after_{length}_ms"] = statistics.median(timing["decode_ms"])
            row[f"peak_allocated_after_{length}_bytes"] = timing["peak_allocated_bytes"]
            if base:
                base_timing = base["timings"]["prompts"][length]
                row[f"prefill_{length}_speedup_fp16"] = (
                    statistics.median(base_timing["prefill_ms"]) / row[f"prefill_{length}_ms"]
                )
                row[f"decode64_after_{length}_speedup_fp16"] = (
                    statistics.median(base_timing["decode_ms"]) / row[f"decode64_after_{length}_ms"]
                )
        rows.append(row)
    return rows


def qualitative(results, inputs):
    by_condition = {name: {ex["id"]: ex for ex in result["hellaswag"]["examples"]}
                    for name, result in results.items()}
    selected = {case["id"]: case for case in inputs[:8]}
    baseline = by_condition.get("fp16", {})
    for name in ("p3_50", "p3_75", "q3_int4", "q3_int3", "wanda_2of4_50"):
        for case in inputs:
            identifier = case["id"]
            if identifier in baseline and identifier in by_condition.get(name, {}):
                if baseline[identifier]["correct_norm"] and not by_condition[name][identifier]["correct_norm"]:
                    selected[identifier] = case
                    break
    return {
        "selection": "First eight manifest examples plus first baseline-correct/variant-wrong case per listed adaptive or structured variant if present in the common first 512",
        "cases": [dict(case, conditions={name: rows[identifier] for name, rows in by_condition.items()
                                        if identifier in rows}) for identifier, case in selected.items()],
    }


def plots(results, rows, allocation, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=True)
    for mode in ("pruning", "quantization"):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        wanted = (("fp16", "p1", "p2", "p3", "wanda_2of4") if mode == "pruning"
                  else ("fp16", "q1", "q2", "q3"))
        for family in wanted:
            series = [row for row in rows if results[row["condition"]]["family"] == family]
            sort_key = "eligible_sparsity" if mode == "pruning" else "packed_model_bytes_estimate"
            series.sort(key=lambda row: row[sort_key])
            if mode == "pruning":
                x = [row[sort_key] * 100 for row in series]
                label = "Eligible sparsity (%)"
            else:
                x = [row[sort_key] / 2**20 for row in series]
                label = "Estimated packed model storage (MiB)"
            for axis, key, title in zip(axes, (*[f"{name}_ppl" for name in SUITES], "acc_norm"),
                                       ("WikiText-2 perplexity", "C4 perplexity", "HellaSwag acc_norm (first 512)")):
                if key == "acc_norm":
                    y = [statistics.mean(row["correct_norm"] for row in
                                         results[r["condition"]]["hellaswag"]["examples"][:512]) for r in series]
                else:
                    y = [row[key] for row in series]
                axis.plot(x, y, marker="o", label=family)
                axis.set(xlabel=label, ylabel=title)
                if mode == "pruning" and key.endswith("_ppl"):
                    axis.set_yscale("log")
        if axes[0].has_data():
            axes[0].legend()
        fig.savefig(destination / f"task1_{mode}_tradeoff.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for row in rows:
        family = results[row["condition"]]["family"]
        if family == "fp16":
            continue
        x = row["calibration_relative_mse"]
        targets = [row[f"{suite}_mean_nll"] for suite in SUITES]
        targets.append(statistics.mean(ex["correct_norm"] for ex in
                                       results[row["condition"]]["hellaswag"]["examples"][:512]))
        for axis, value in zip(axes, targets):
            axis.scatter(x, value)
            axis.annotate(row["condition"], (x, value), fontsize=6)
    for axis, label in zip(axes, ("WikiText-2 mean NLL", "C4 mean NLL", "HellaSwag acc_norm (first 512)")):
        axis.set(xlabel="Mean projection calibration relative MSE", ylabel=label)
    fig.savefig(destination / "task1_calibration_vs_heldout.png", dpi=180)
    plt.close(fig)

    diagnostics = allocation["projection_diagnostics"]
    blocks = sorted({name.split(".")[0] for name in diagnostics})
    names = list(dict.fromkeys(name.split(".")[1] for name in diagnostics))
    prune_rates = allocation["pruning_zero_counts"]
    bit_maps = allocation["quantization_bits"]

    def matrix(extract):
        return np.array([[extract(f"{block}.{name}") for name in names] for block in blocks])

    def sensitivity_figure(method, variants, colorbars, titles):
        fig, axes = plt.subplots(1, 3, figsize=(12, 7), constrained_layout=True)
        for axis, values, bar, title in zip(axes, variants, colorbars, titles):
            image = axis.imshow(values, aspect="auto", interpolation="nearest")
            axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
            axis.set_ylabel("Decoder block")
            axis.set_title(title)
            fig.colorbar(image, ax=axis, label=bar)
        fig.savefig(destination / f"task1_{method}_sensitivity.png", dpi=180)
        plt.close(fig)

    any_projection_info = next(iter(results.values()))["resources"]["projections"]
    sensitivity_figure(
        "pruning",
        [matrix(lambda n: diagnostics[n]["pruning"]["relative_removed_diagonal_energy"])]
        + [matrix(lambda n: prune_rates[level][n] / any_projection_info[n]["weights"]) for level in ("50", "75")],
        ["Relative removed energy", "Fraction pruned", "Fraction pruned"],
        ["Wanda 50% sensitivity", "P3 at 50%", "P3 at 75%"],
    )
    sensitivity_figure(
        "quantization",
        [matrix(lambda n: diagnostics[n]["quantization"]["3"]["relative_mse"])]
        + [matrix(lambda n: bit_maps[level][n]) for level in ("4", "3")],
        ["Relative MSE", "Bits per weight", "Bits per weight"],
        ["INT3 AWQ sensitivity", "Q3 under INT4 budget", "Q3 under INT3 budget"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/task1"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures/task1"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    results = {}
    manifest = json.loads((args.results / "run.json").read_text())
    for condition in CONDITIONS:
        path = args.results / f"{condition.name}.json"
        if path.is_file():
            result = json.loads(path.read_text())
            if result["model_signature"] != manifest["signature"]:
                raise ValueError(f"Incompatible result file {path}")
            results[condition.name] = result
    if not results:
        parser.error("No completed condition files")
    rows = summary(results)
    with (args.results / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    confidence = comparisons(results, args.bootstrap)
    save_json(args.results / "paired_bootstrap.json", {"repetitions": args.bootstrap, "seed": SEED, "pairs": confidence})
    inputs = json.loads((args.results / "hellaswag_inputs.json").read_text())
    save_json(args.results / "qualitative_cases.json", qualitative(results, inputs))
    allocation = json.loads((args.results / "allocations.json").read_text())
    plots(results, rows, allocation, args.figures)


if __name__ == "__main__":
    main()
