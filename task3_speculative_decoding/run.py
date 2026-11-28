"""Run the validation, preparation, training, and evaluation stages of Task 3."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import gc
import json
from pathlib import Path

import torch

from task2_attention_context_memory.utils import digest, environment, log_progress, save
from .data import DRAFTS, SEEDS, encode, lock_revisions, prompts
from .evaluate import alignment, answer_quality, bench, import_course_bank, isolated, make_bank
from .models import load_model, stopping_tokens, tokenizers
from .train import merge, teacher_pool, train, with_adapter
from .validate import check_models, markov


def release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_draft(name, revisions, device, checkpoints, wrapped=False):
    if name == "original":
        return load_model("model_draft", revisions, device)
    location = checkpoints / name
    if wrapped:
        return with_adapter(load_model("model_draft", revisions, device), location)
    from transformers import AutoModelForCausalLM

    log_progress(f"Loading merged {name}")
    return AutoModelForCausalLM.from_pretrained(location / "merged", torch_dtype=torch.float16,
                                                attn_implementation="sdpa").to(device).eval().requires_grad_(False)


def finish_banks(args, test, teacher, original, tokenizer, eos, revisions, device, out, ckpt):
    banks = out / "banks"
    fingerprints = {name: digest(ckpt / name / "adapter.pt") for name in DRAFTS[1:]}
    provenance = out / "bank_provenance.json"
    if provenance.exists() and json.loads(provenance.read_text()) != fingerprints:
        raise ValueError("Existing prefix banks were produced by different adapters")
    pending = out / "bank_adapters.json"
    if pending.exists() and json.loads(pending.read_text()) != fingerprints:
        raise ValueError("Partial prefix banks were produced by different adapters")
    save(pending, fingerprints)
    source_path = args.course / "data/prefix_banks/prefix_banks_locked.jsonl.gz"
    bank_sources = out / "bank_sources.json"
    source_info = {"course_sha256": digest(source_path) if source_path.exists() and not args.smoke else None}
    if bank_sources.exists() and json.loads(bank_sources.read_text()) != source_info:
        raise ValueError("Existing banks use a different course prefix source")
    save(bank_sources, source_info)
    if args.smoke or not import_course_bank(args.course, test, banks):
        make_bank(teacher, "teacher", test, tokenizer, eos, device, banks / "teacher", smoke=args.smoke)
        make_bank(original, "original_draft", test, tokenizer, eos, device, banks / "original_draft",
                  smoke=args.smoke)
    exact = "exact_spec_original_gamma4"
    make_bank(teacher, exact, test, tokenizer, eos, device, banks / exact, original, args.smoke)
    for name in DRAFTS[1:]:
        draft = load_draft(name, revisions, device, ckpt, wrapped=True)
        make_bank(draft, name, test, tokenizer, eos, device, banks / name, smoke=args.smoke)
        del draft
        release(device)
    save(provenance, fingerprints)


def record_environment(output, revisions, device, smoke):
    from transformers import __version__

    meta = {"revisions": revisions, "environment": environment(device), "smoke": smoke,
            "transformers": __version__, "temperature": 1, "top_p": 1, "top_k": 0,
            "prompt_format": "Qwen chat template, single user message, assistant generation prompt"}
    location = output / "metadata.json"
    if location.exists():
        previous = json.loads(location.read_text())
        for key in ("revisions", "smoke", "prompt_format"):
            if meta[key] != previous[key]:
                raise ValueError(f"Existing output uses different {key}")
        if meta["environment"] != previous["environment"] or meta["transformers"] != previous["transformers"]:
            log_progress("Runtime differs from the first stage. Per-stage runtime metadata is also saved.")
    else:
        save(location, meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("markov", "validate", "baseline", "pool", "train", "merge",
                                          "banks", "alignment", "benchmark", "quality"))
    parser.add_argument("--course", type=Path, default=Path("../atml-pa4-datasets"))
    parser.add_argument("--output", type=Path, default=Path("results/task3"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/task3"))
    parser.add_argument("--method", choices=("off", "on"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--draft", choices=DRAFTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.output / "smoke" if args.smoke else args.output
    ckpt = args.checkpoints / "smoke" if args.smoke else args.checkpoints
    stage = args.stage
    if stage == "markov":
        log_progress("Validating 100,000 joint Markov sequences and a negative control")
        result = markov()
        save(out / "markov.json", result)
        log_progress(f"Exact p={result['exact_sampler']['p_value']:.4g}, "
                     f"negative p={result['negative_control']['p_value']:.4g}")
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable. Enable a GPU.")
    if stage == "train" and (args.method is None) != (args.seed is None):
        parser.error("Use both --method and --seed to select one run")
    revisions = lock_revisions(args.course, out)
    meta = record_environment(out, revisions, device, args.smoke)
    label = "_".join(str(x) for x in (stage, args.method, args.seed, args.draft) if x is not None)
    save(out / "runtime" / f"{label}.json", meta)
    split = "train" if stage in {"pool", "train"} else "test"
    rows = prompts(args.course, revisions, split)
    prompt_lock = out / f"prompts_{split}.json"
    fingerprint = {"count": len(rows), "sha256": sha256(json.dumps(
        [asdict(row) for row in rows], sort_keys=True).encode()).hexdigest()}
    if prompt_lock.exists() and json.loads(prompt_lock.read_text()) != fingerprint:
        parser.error(f"Existing output uses different {split} prompts")
    save(prompt_lock, fingerprint)
    if args.smoke:
        # Retain each workload and both training quota categories.
        rows = [row for group in dict.fromkeys(row.workload for row in rows)
                for row in [case for case in rows if case.workload == group][:2]]
    tokenizer = tokenizers(revisions, [row.text for row in rows[:4]] + [rows[-1].text, "UTF-8: π"])
    teacher = load_model("model_target", revisions, device)
    original = load_model("model_draft", revisions, device)
    eos = stopping_tokens(teacher, original, tokenizer)
    save(out / "eos.json", sorted(eos))

    if stage == "validate":
        result = markov()
        save(out / "markov.json", result)
        validation = check_models(teacher, original, encode(tokenizer, rows[0].text), eos, device)
        save(out / "cache_validation.json", validation)
        log_progress("Markov, split-prefill, and cache rollback checks passed")
    elif stage == "baseline":
        if not (out / "cache_validation.json").exists():
            parser.error("Run validate before collecting timing")
        isolated(teacher, original, tokenizer, device, out / "isolated.json", args.smoke)
        for fixed in (False, True):
            bench(teacher, original, "original", rows, tokenizer, eos, device,
                  out / ("fixed" if fixed else "speed") / "original", fixed, args.smoke)
    elif stage == "pool":
        teacher_pool(rows, teacher, tokenizer, eos, device, out / "teacher_pool")
    elif stage == "train":
        del original
        release(device)
        runs = ([(args.method, args.seed)] if args.method else
                [(method, seed) for method in ("off", "on") for seed in SEEDS])
        for method, seed in runs:
            name = f"{method}_{seed}"
            if (out / name / "training.json").exists() and (ckpt / name / "adapter.pt").exists():
                log_progress(f"{name}: completed, skipping")
                continue
            if method == "off" and any(not (out / "teacher_pool" / f"{row.id}.json").is_file()
                                       for row in rows):
                parser.error("Run pool before off-policy training")
            draft = load_model("model_draft", revisions, device)
            train(method, seed, rows, teacher, draft, tokenizer, eos, device,
                  out / name, ckpt / name, args.smoke)
            del draft
            release(device)
    elif stage == "merge":
        del teacher, original
        release(device)
        for name in ([args.draft] if args.draft else DRAFTS[1:]):
            if name == "original":
                parser.error("The original draft has no adapter to merge")
            destination = out / name / "merge.json"
            if destination.exists() and (ckpt / name / "merged/config.json").exists():
                continue
            merge(revisions, device, ckpt / name, [encode(tokenizer, r.text) for r in rows[:3]],
                  tokenizer.pad_token_id, out / name)
            release(device)
            log_progress(f"{name}: merged weights saved")
    elif stage == "banks":
        finish_banks(args, rows, teacher, original, tokenizer, eos, revisions, device, out, ckpt)
    elif stage in {"alignment", "benchmark", "quality"}:
        if stage == "benchmark" and not (out / "cache_validation.json").exists():
            parser.error("Run validate before collecting timing")
        if stage == "alignment":
            bank_lock = out / "bank_provenance.json"
            if not bank_lock.exists():
                parser.error("Finish banks before alignment")
            expected = json.loads(bank_lock.read_text())
            if any(digest(ckpt / name / "adapter.pt") != sha for name, sha in expected.items()):
                parser.error("Current adapters no longer match the frozen prefix banks")
        for name in ([args.draft] if args.draft else DRAFTS):
            draft = original if name == "original" else load_draft(
                name, revisions, device, ckpt, wrapped=stage == "alignment")
            if stage == "alignment":
                alignment(teacher, draft, name, rows, tokenizer, device, out / "banks",
                          out / "alignment" / name)
            elif stage == "quality":
                answer_quality(draft, name, rows, tokenizer, eos, device, out / "quality" / name, args.smoke)
            else:
                if not (out / "isolated" / f"{name}.json").exists():
                    isolated(teacher, draft, tokenizer, device, out / "isolated" / f"{name}.json",
                             args.smoke, draft_only=name != "original")
                for fixed in (False, True):
                    bench(teacher, draft, name, rows, tokenizer, eos, device,
                          out / ("fixed" if fixed else "speed") / name, fixed, args.smoke)
            del draft
            release(device)
        if stage == "benchmark" and args.draft in (None, "on_6304"):
            wrapped = load_draft("on_6304", revisions, device, ckpt, wrapped=True)
            diagnostic = [row for workload in ("math", "familiar", "shifted")
                          for row in [case for case in rows if case.workload == workload][:4]]
            bench(teacher, wrapped, "unmerged_on_6304", diagnostic, tokenizer, eos, device,
                  out / "speed" / "unmerged_on_6304", smoke=args.smoke)
    log_progress(f"Task 3 {stage} complete")


if __name__ == "__main__":
    main()
