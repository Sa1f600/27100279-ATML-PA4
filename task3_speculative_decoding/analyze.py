"""Summarize Task 3 metrics, paired intervals, costs, and report figures."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from task2_attention_context_memory.utils import log_progress, save

from .data import DRAFTS


def read(path):
    return json.loads(path.read_text())


def files(directory):
    return [read(path) for path in sorted(directory.rglob("*.json")) if path.name != "warmup.json"]


def group(records, keys):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def interval(differences):
    diff = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(6304)
    draws = rng.integers(len(diff), size=(4000, len(diff)))
    limits = np.quantile(diff[draws].mean(1), [.025, .975])
    return dict(delta=float(diff.mean()), low=float(limits[0]), high=float(limits[1]), prompts=len(diff))


def by_prompt(rows, metric):
    return {key[0]: mean(metric(row) for row in records)
            for key, records in group(rows, ("prompt_id",)).items()}


def compare_prompt_means(a, b, metric):
    left, right = by_prompt(a, metric), by_prompt(b, metric)
    shared = sorted(left.keys() & right.keys())
    if not shared:
        return None
    return interval([left[key] - right[key] for key in shared])


def comparison(a, b, metric):
    left = {(row["prompt_id"], row["rep"]): metric(row) for row in a}
    right = {(row["prompt_id"], row["rep"]): metric(row) for row in b}
    differences = defaultdict(list)
    for key in sorted(left.keys() & right.keys()):
        differences[key[0]].append(left[key] - right[key])
    return interval([mean(values) for values in differences.values()]) if differences else None


def length_bin(n):
    return "1–16" if n <= 16 else "17–32" if n <= 32 else "33–64"


def position_bin(n):
    return length_bin(n) if n <= 64 else "65–192"


def break_even(gamma, cost):
    def emits(alpha):
        return 1 + sum(alpha**i for i in range(1, gamma + 1))
    if emits(1) <= cost:
        return None
    if emits(0) > cost:
        return 0.0
    low, high = 0., 1.
    for _ in range(50):
        mid = (low + high) / 2
        if emits(mid) > cost:
            high = mid
        else:
            low = mid
    return high


def latency_analysis(root, output):
    raw = files(root / "speed") + files(root / "fixed")
    for row in raw:
        row["length_bin"] = length_bin(row["spec"]["output_tokens"])
    isolated_path = root / "isolated.json"
    if not isolated_path.exists():
        isolated_path = root / "isolated/original.json"
    isolated = read(isolated_path) if isolated_path.exists() else []
    per_draft_cost = {path.stem: {row["prompt_length"]: median(row["measured_ms"])
                                for row in read(path) if row["model"] == "draft"}
                      for path in (root / "isolated").glob("*.json")}
    projection = {(row["model"], row["prompt_length"], row["width"]): median(row["measured_ms"])
                  for row in isolated}
    lengths = sorted({key[1] for key in projection})
    summary, intervals, rounds, workload_rows = [], [], [], []
    speed_keys = ("fixed", "draft", "gamma")
    speed_groups = group(raw, speed_keys)
    for key, rows in sorted(speed_groups.items()):
        fixed, draft, gamma = key
        for (workload, bin_name), subset in [
            (("all", "all"), rows), *sorted(group(rows, ("workload", "length_bin")).items()),
            *[((name[0], "all"), values) for name, values in sorted(group(rows, ("workload",)).items())]
        ]:
            refs, specs = ([row[k] for row in subset] for k in ("target", "spec"))
            total = lambda field: sum(r[field] for r in specs)
            acceptance = total("accepted") / total("examined")
            record = dict(fixed=fixed, draft=draft, gamma=gamma, workload=workload,
                          length_bin=bin_name, requests=len(subset),
                          acceptance_examined=acceptance,
                          acceptance_proposed=total("accepted") / total("proposed"),
                          accepted_per_verification=total("accepted") / total("verification_passes"),
                          verification_per_token=total("verification_passes") / total("output_tokens"),
                          draft_passes_per_token=total("draft_decode_calls") / total("output_tokens"),
                          mean_target_calls=mean(r["target_calls"] for r in specs),
                          mean_draft_calls=mean(r["draft_calls"] for r in specs),
                          mean_output_tokens=mean(r["output_tokens"] for r in specs),
                          mean_target_output_tokens=mean(r["output_tokens"] for r in refs),
                          eos_fraction=mean(r["termination"] == "eos" for r in specs),
                          target_eos_fraction=mean(r["termination"] == "eos" for r in refs),
                          cap_fraction=mean(r["termination"] == "cap" for r in specs),
                          target_cap_fraction=mean(r["termination"] == "cap" for r in refs),
                          mean_target_latency_ms=mean(r["elapsed_ms"] for r in refs),
                          mean_spec_latency_ms=mean(r["elapsed_ms"] for r in specs),
                          mean_target_tokens_per_second=mean(r["tokens_per_second"] for r in refs),
                          mean_spec_tokens_per_second=mean(r["tokens_per_second"] for r in specs),
                          mean_speedup=mean(r["paired_speedup"] for r in subset),
                          mean_prefill_ms=mean(sum(r["prefill_ms"].values()) for r in specs),
                          target_mean_prefill_ms=mean(r["prefill_ms"]["target"] for r in refs),
                          mean_host_ms=mean(r["decode_host_overhead_ms"] for r in specs),
                          peak_gpu_bytes=max((r["peak_bytes"] or 0 for r in specs), default=0) or None,
                          target_peak_gpu_bytes=max((r["peak_bytes"] or 0 for r in refs), default=0) or None)
            summary.append(record)
            if bin_name == "all":
                for metric, fn in (
                    ("speedup_minus_one", lambda r: r["paired_speedup"] - 1),
                    ("latency_savings_ms", lambda r: r["target"]["elapsed_ms"] - r["spec"]["elapsed_ms"]),
                    ("spec_acceptance_examined", lambda r: r["spec"]["accepted_over_examined"]),
                ):
                    per_prompt = by_prompt(subset, fn)
                    intervals.append({**dict(zip(speed_keys, key)), "workload": workload, "metric": metric,
                                      **interval(list(per_prompt.values()))})
            if workload == bin_name == "all":
                round_rows = [event for row in specs for event in row["rounds"]]
                for event in round_rows:
                    rounds.append({**dict(zip(speed_keys, key)), **event})
                base = speed_groups.get((fixed, "original", gamma), [])
                comparisons = [("original", base)]
                if draft.startswith("on_"):
                    comparisons.append((draft.replace("on_", "off_"), speed_groups.get(
                        (fixed, draft.replace("on_", "off_"), gamma), [])))
                if draft == "unmerged_on_6304":
                    comparisons.append(("on_6304", speed_groups.get((fixed, "on_6304", gamma), [])))
                for comparator, base_rows in comparisons:
                    if not base_rows or comparator == draft:
                        continue
                    for metric, fn in (
                        ("speedup", lambda r: r["paired_speedup"]),
                        ("spec_tokens_per_second", lambda r: r["spec"]["tokens_per_second"]),
                        ("spec_latency_ms", lambda r: r["spec"]["elapsed_ms"]),
                        ("acceptance_examined", lambda r: r["spec"]["accepted_over_examined"]),
                        ("acceptance_proposed", lambda r: r["spec"]["accepted_over_proposed"]),
                    ):
                        bounds = comparison(subset, base_rows, fn)
                        if bounds:
                            intervals.append({**dict(zip(speed_keys, key)), "workload": workload,
                                              "comparator": comparator, "metric": metric, **bounds})
            if bin_name == "all" and lengths:
                nearest = min(lengths, key=lambda n: abs(n - median(r["prompt_tokens"] for r in subset)))
                single = projection["target", nearest, 1]
                c = per_draft_cost.get(draft, {}).get(nearest, projection["draft", nearest, 1]) / single
                v = projection["target", nearest, gamma] / single
                cost = gamma * c + v
                workload_rows.append(dict(fixed=fixed, draft=draft, gamma=gamma, workload=workload,
                                          isolated_prompt_length=nearest, c=c, v_gamma=v,
                                          v_gamma_with_pending=projection["target", nearest, gamma + 1] / single,
                                          predicted=(1 + sum(acceptance**i for i in range(1, gamma + 1))) / cost,
                                          measured=record["mean_speedup"], break_even_alpha=break_even(gamma, cost)))
    write_csv(output / "throughput.csv", summary)
    write_csv(output / "paired_bootstrap.csv", intervals)
    write_csv(output / "round_timings.csv", rounds)
    write_csv(output / "speed_model.csv", workload_rows)
    return raw, summary


def alignment_analysis(root, output):
    rows = []
    disagreements = defaultdict(list)
    metrics = ("forward_kl", "reverse_kl", "tv", "expected_acceptance", "greedy_agreement")
    for row in files(root / "alignment"):
        for prefix in row["prefixes"]:
            value = {**{key: row[key] for key in ("draft", "bank", "workload", "prompt_id")},
                     **prefix, "position_bin": position_bin(prefix["position"])}
            rows.append(value)
            if not prefix["greedy_agreement"] and len(disagreements[row["draft"], row["bank"]]) < 5:
                disagreements[row["draft"], row["bank"]].append({**value, "prompt": row["prompt"]})
    keys = ("draft", "bank", "workload", "position_bin")
    summary = []
    for key, subset in sorted(group(rows, keys).items()):
        summary.append(dict(zip(keys, key), tokens=len(subset),
                            **{metric: mean(row[metric] for row in subset) for metric in metrics}))
    controls = []
    for key, subset in sorted(group(rows, ("draft", "workload", "position_bin")).items()):
        teacher = [r for r in subset if r["bank"] == "teacher"]
        exact = [r for r in subset if r["bank"] == "exact_spec_original_gamma4"]
        for metric in metrics:
            # Within each bin, independently drawn prefixes are pooled within prompt before comparison.
            bounds = compare_prompt_means(exact, teacher, lambda r: r[metric])
            if bounds:
                controls.append(dict(draft=key[0], workload=key[1], position_bin=key[2],
                                     metric=metric, **bounds))
    write_csv(output / "prefix_alignment.csv", summary)
    write_csv(output / "target_vs_speculative_prefixes.csv", controls)
    save(output / "prefix_disagreements.json", [row for selection in disagreements.values() for row in selection])
    return summary


def quality_analysis(root, output):
    raw = files(root / "quality")
    summary = []
    for (draft, workload), rows in sorted(group(raw, ("draft", "workload")).items()):
        summary.append(dict(draft=draft, workload=workload, responses=len(rows),
                            accuracy=mean(r["correct"] for r in rows),
                            extractable=mean(r["extractable"] for r in rows),
                            format_compliance=mean(r["format_compliant"] for r in rows) if workload != "math" else None,
                            cap_fraction=mean(r["result"]["termination"] == "cap" for r in rows)))
    write_csv(output / "standalone_quality.csv", summary)
    return summary


def costs_analysis(root, output, speed):
    curves, costs = [], []
    for train_path in sorted(root.glob("*/training.json")):
        dest = train_path.parent
        row = read(train_path)
        name = dest.name
        merge_path = dest / "merge.json"
        merged = read(merge_path) if merge_path.is_file() else {}
        setup_ms = row["teacher_pool_ms"] + row["costs"]["training_wall_ms"] + merged.get("merge_ms", 0)
        curves.extend(dict(draft=name, **update) for update in row["updates"])
        for gamma in (2, 4):
            match = [value for value in speed if value["draft"] == name and value["gamma"] == gamma
                     and not value["fixed"] and value["workload"] == value["length_bin"] == "all"]
            original = [value for value in speed if value["draft"] == "original" and value["gamma"] == gamma
                        and not value["fixed"] and value["workload"] == value["length_bin"] == "all"]
            delta = match[0]["mean_target_latency_ms"] - match[0]["mean_spec_latency_ms"] if match else None
            gain = original[0]["mean_spec_latency_ms"] - match[0]["mean_spec_latency_ms"] if match and original else None
            costs.append(dict(draft=name, gamma=gamma, seed=row["seed"], method=row["method"],
                              teacher_pool_ms=row["teacher_pool_ms"], **row["costs"],
                              teacher_params=row["teacher_params"], student_params=row["student_params"],
                              adapter_params=row["adapter_params"], peak_training_bytes=row["peak_training_bytes"],
                              scored_math=row["used"]["math"], scored_short=row["used"]["short"],
                              optimizer_attempts=len(row["updates"]),
                              optimizer_skipped=sum(step["skipped"] for step in row["updates"]),
                              merge_ms=merged.get("merge_ms"), merge_max_abs=merged.get("error", {}).get("max_abs"),
                              upfront_ms=setup_ms, savings_ms_vs_target=delta, savings_ms_vs_original=gain,
                              break_even_requests_vs_target=int(np.ceil(setup_ms / delta)) if delta and delta > 0 else None,
                              break_even_requests_vs_original=int(np.ceil(setup_ms / gain)) if gain and gain > 0 else None))
    write_csv(output / "training_curves.csv", curves)
    write_csv(output / "training_and_amortization.csv", costs)
    return curves


def dispersion(output, alignment, speed, quality):
    fields = [
        (alignment, ("bank", "workload", "position_bin"), ("forward_kl", "reverse_kl", "tv", "expected_acceptance", "greedy_agreement")),
        (speed, ("fixed", "gamma", "workload", "length_bin"), ("mean_speedup", "acceptance_examined")),
        (quality, ("workload",), ("accuracy",)),
    ]
    rows = []
    for records, keys, measures in fields:
        for method in ("on", "off"):
            subset = [r for r in records if r["draft"] in {f"{method}_6304", f"{method}_6305"}]
            for key, seeds in sorted(group(subset, keys).items()):
                if len(seeds) == 2:
                    for measure in measures:
                        values = sorted(seeds, key=lambda r: r["draft"])
                        a, b = (value[measure] for value in values)
                        rows.append(dict(zip(keys, key), method=method, metric=measure,
                                         seed6304=a, seed6305=b, sample_sd=stdev((a, b))))
    write_csv(output / "training_seed_dispersion.csv", rows)


def observed_vs_expected(output, alignment, speed):
    rows = []
    for observed in speed:
        if observed["fixed"] or observed["length_bin"] != "all" or observed["workload"] == "all":
            continue
        for expected in alignment:
            if (expected["draft"], expected["workload"]) == (observed["draft"], observed["workload"]):
                rows.append(dict(draft=observed["draft"], gamma=observed["gamma"],
                                 workload=observed["workload"], bank=expected["bank"],
                                 position_bin=expected["position_bin"], prefixes=expected["tokens"],
                                 expected_acceptance=expected["expected_acceptance"],
                                 empirical_acceptance=observed["acceptance_examined"]))
    write_csv(output / "expected_vs_empirical_acceptance.csv", rows)


def figures(directory, curves, speed, alignment):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    if curves:
        fig, ax = plt.subplots(layout="constrained")
        for (name,), rows in sorted(group(curves, ("draft",)).items()):
            valid = [row for row in rows if row["kl"] is not None]
            ax.plot([r["total"] for r in valid], [r["kl"] for r in valid], label=name, alpha=.8)
        ax.set(xlabel="Teacher-scored response tokens", ylabel="Forward KL per update")
        ax.legend()
        fig.savefig(directory / "distillation_curves.png", dpi=180)
        plt.close(fig)
    primary = [row for row in speed if not row["fixed"] and row["workload"] == "all"
               and row["length_bin"] == "all"]
    if primary:
        fig, ax = plt.subplots(layout="constrained")
        for (gamma,), rows in sorted(group(primary, ("gamma",)).items()):
            ax.scatter([r["acceptance_examined"] for r in rows], [r["mean_speedup"] for r in rows],
                       label=f"γ={gamma}")
        ax.axhline(1, color="gray", linestyle="--")
        ax.set(xlabel="Accepted / examined proposals", ylabel="Mean paired throughput ratio")
        ax.legend()
        fig.savefig(directory / "acceptance_and_speed.png", dpi=180)
        plt.close(fig)
    shared = [r for r in alignment if r["bank"] == "teacher" and r["workload"] == "math"]
    if shared:
        fig, ax = plt.subplots(layout="constrained")
        for (name,), rows in sorted(group(shared, ("draft",)).items()):
            bins = ["1–16", "17–32", "33–64", "65–192"]
            by_bin = {r["position_bin"]: r["expected_acceptance"] for r in rows}
            ax.plot(bins, [by_bin.get(label, np.nan) for label in bins], marker="o", label=name)
        ax.set(xlabel="Response position", ylabel="Expected acceptance on teacher math prefixes")
        ax.legend()
        fig.savefig(directory / "teacher_prefix_alignment.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/task3"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures/task3"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.results / "smoke" if args.smoke else args.results
    output = root / "summary"
    output.mkdir(parents=True, exist_ok=True)
    raw, speed = latency_analysis(root, output)
    prefixes = alignment_analysis(root, output)
    quality = quality_analysis(root, output)
    curves = costs_analysis(root, output, speed)
    dispersion(output, prefixes, speed, quality)
    observed_vs_expected(output, prefixes, speed)
    examples = []
    for rows in group([r for r in raw if not r["fixed"]],
                      ("prompt_id", "workload", "rep", "gamma")).values():
        if len({row["draft"] for row in rows} & set(DRAFTS)) == len(DRAFTS) and rows[0]["rep"] == 0 and rows[0]["gamma"] == 4:
            examples.append(rows)
    order = sorted(examples, key=lambda rows: (rows[0]["workload"], rows[0]["prompt_id"]))
    selected = [values for workload in ("math", "familiar", "shifted")
                for values in [r for r in order if r[0]["workload"] == workload][:2]]
    save(output / "matched_continuations.json", selected)
    figures(args.figures / "smoke" if args.smoke else args.figures, curves, speed, prefixes)
    log_progress(f"Task 3 summaries saved to {output}")


if __name__ == "__main__":
    main()
