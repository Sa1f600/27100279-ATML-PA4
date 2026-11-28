"""Resumable throughput, prefix-distribution, and standalone quality experiments."""

from calendar import month_name
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
import json
import math
import random
import re

import torch

from task2_attention_context_memory.utils import log_progress, measure_once, read_jsonl, save
from .data import DRAFTS, encode, file_key, prefix_positions
from .sampler import Cache, generate, ids
from .train import logits_at


def throughput(result):
    return 1000 * len(result.tokens) / result.elapsed_ms


def summarize_generation(result, tokenizer):
    row = asdict(result)
    row["text"] = tokenizer.decode(result.tokens, skip_special_tokens=True)
    row["output_tokens"] = len(result.tokens)
    row["tokens_per_second"] = throughput(result)
    for field in ("accepted", "examined", "proposed"):
        row[field] = sum(event[field] for event in result.rounds)
    row["verification_passes"] = len(result.rounds)
    row["target_decode_calls"] = result.target_calls - 1
    row["draft_decode_calls"] = max(0, result.draft_calls - 1)
    if result.rounds:
        component = sum(sum(r[field] for field in ("draft_ms", "verify_ms", "selection_ms", "cache_ms"))
                        for r in result.rounds)
        row["decode_host_overhead_ms"] = max(0, result.decode_ms - component)
        row["accepted_per_verification"] = row["accepted"] / row["verification_passes"]
        row["verify_per_output_token"] = row["verification_passes"] / row["output_tokens"]
        row["accepted_over_examined"] = row["accepted"] / row["examined"]
        row["accepted_over_proposed"] = row["accepted"] / row["proposed"]
    return row


def bench(target, draft, name, rows, tok, eos, device, path, fixed=False, smoke=False):
    widths = (2, 4)
    if fixed:
        rows = random.Random(6304).sample([row for row in rows if row.domain == "math"],
                                          min(24, sum(row.domain == "math" for row in rows)))
    measured_stop = set() if fixed else eos
    schedule = [(i, row, rep, gamma) for i, row in enumerate(rows)
                for rep in range(1 if smoke else 2) for gamma in widths]
    order = DRAFTS.index(name) if name in DRAFTS else 0
    if order % 2:
        schedule.reverse()
    warm = path / "warmup.json"
    if not warm.exists():
        prompt = encode(tok, rows[0].text)
        warmed = [generate(target, prompt, 8, set(), 6304 + index, device,
                           draft if index % 2 else None, gamma=4, detailed=True).elapsed_ms
                  for index in range(4)]
        save(warm, {"generation_ms": warmed})
    else:
        # A resumed process reloads the models and still needs warmup.
        warm_prompt = encode(tok, rows[0].text)
        generate(target, warm_prompt, 4, set(), 6304, device)
        generate(target, warm_prompt, 4, set(), 6305, device, draft)
    for j, (i, row, rep, gamma) in enumerate(schedule, 1):
        output = path / f"{file_key(row.id)}_{rep}_{gamma}.json"
        if output.exists():
            continue
        prompt = encode(tok, row.text)
        seed = int.from_bytes(sha256(f"PA4-speed:{row.id}:{rep}".encode()).digest()[:4], "big")
        only = lambda: generate(target, prompt, 8 if smoke else 64, measured_stop, seed,
                                device, detailed=True)
        spec = lambda: generate(target, prompt, 8 if smoke else 64, measured_stop, seed,
                                device, draft, gamma, detailed=True)
        first_spec = bool((i + rep + order + gamma // 2) % 2)
        if first_spec:
            speculative, reference = spec(), only()
        else:
            reference, speculative = only(), spec()
        save(output, dict(prompt_id=row.id, prompt=row.text, workload=row.workload, rep=rep,
                          gamma=gamma, seed=seed, fixed=fixed, draft=name, prompt_tokens=len(prompt),
                          spec_first=first_spec, target=summarize_generation(reference, tok),
                          spec=summarize_generation(speculative, tok),
                          paired_speedup=throughput(speculative) / throughput(reference)))
        log_progress(f"{name}: {'fixed' if fixed else 'EOS'} speed {j}/{len(schedule)}, "
                     f"{row.id}, gamma={gamma}, {throughput(speculative):.1f} tok/s")


@torch.inference_mode()
def isolated(target, draft, tok, device, output, smoke=False, draft_only=False):
    vocabulary = encode(tok, "Measure the latency of cached autoregressive decoding.")
    values = []
    for length in (32, 128, 512) if not smoke else (32,):
        prompt = (vocabulary * math.ceil(length / len(vocabulary)))[:length]
        models = [("draft", draft, (1,))]
        if not draft_only:
            models.append(("target", target, (1, 2, 3, 4, 5)))
        for name, model, widths in models:
            for width in widths:
                samples = []
                for _ in range(4 if smoke else 12):
                    cache = Cache(model)
                    cache.append(ids(prompt, device), 1)
                    _, ms = measure_once(lambda: cache.append(ids(vocabulary[:width], device), width),
                                         device)
                    samples.append(ms)
                values.append(dict(model=name, prompt_length=length, width=width, measured_ms=samples[2:]))
    save(output, values)


NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
FINAL_NUMBER = re.compile(r"(?:####\s*|\\boxed\{\s*|(?:final answer|answer)\s*(?:is\s*|:\s*))("
                          + NUMBER + ")", re.IGNORECASE)
BARE_NUMBER = re.compile(r"^(" + NUMBER + r")\.?$")


def math_answer(text):
    matches = FINAL_NUMBER.findall(text)
    if not matches:
        last = text.strip().splitlines()[-1] if text.strip() else ""
        matches = BARE_NUMBER.findall(last.strip())
    if not matches:
        return None
    return str(Decimal(matches[-1].replace(",", "")).normalize())


def answer_quality(model, name, rows, tok, eos, device, path, smoke=False):
    for index, row in enumerate(rows, 1):
        for rep in range(1 if smoke else 2):
            output = path / f"{file_key(row.id)}_{rep}.json"
            if output.exists():
                continue
            seed = 6241 + index * 10007 + rep
            cap = 8 if smoke else (512 if row.domain == "math" else 32)
            result = generate(model, encode(tok, row.text), cap, eos, seed, device)
            value = summarize_generation(result, tok)
            text = value["text"].strip()
            if row.domain == "math":
                prediction, answer = math_answer(text), math_answer(row.answer)
                if answer is None:
                    raise ValueError(f"Invalid GSM8K gold answer for {row.id}")
                compliance = None
            else:
                prediction, answer = text, row.answer
                fmt = re.escape(answer)
                if answer.isdigit():
                    fmt = r"\d+"
                elif answer.isalpha() and answer.isupper():
                    fmt = r"[A-Z]{" + str(len(answer)) + "}"
                elif answer.isalpha():
                    fmt = "|".join(list(month_name)[1:])
                compliance = bool(re.fullmatch(fmt, text))
            save(output, dict(draft=name, prompt_id=row.id, prompt=row.text, workload=row.workload,
                              rep=rep, seed=seed, result=value, prediction=prediction, answer=answer,
                              correct=prediction == answer, extractable=bool(prediction),
                              format_compliant=compliance))
        log_progress(f"{name}: standalone quality {index}/{len(rows)}")


def make_bank(model, name, rows, tok, eos, device, path, draft=None, smoke=False):
    for index, row in enumerate(rows):
        output = path / f"{file_key(row.id)}.json"
        if output.exists():
            continue
        offset = {"teacher": 0, "original_draft": 123,
                  "exact_spec_original_gamma4": 733}.get(name, 123 + DRAFTS.index(name) if name in DRAFTS else 0)
        seed = 6304 + 10007 * index + offset
        result = generate(model, encode(tok, row.text), 8 if smoke else 192, eos, seed,
                          device, draft, 4)
        save(output, dict(bank=name, prompt_id=row.id, workload=row.workload, seed=seed,
                          tokens=result.tokens, termination=result.termination,
                          positions=list(prefix_positions(len(result.tokens), row.id, name))))
        log_progress(f"{name}: frozen prefix rollout {index + 1}/{len(rows)}")


def import_course_bank(course, rows, path):
    source = course / "data/prefix_banks/prefix_banks_locked.jsonl.gz"
    if not source.exists():
        return False
    prompts = {row.id: row for row in rows}
    banks = defaultdict(list)
    names = {"teacher", "original_draft"}
    for record in read_jsonl(source):
        if record["bank"] in names and record["prompt_id"] in prompts:
            banks[record["bank"], record["prompt_id"]].append(record)
    if set(banks) != {(name, prompt_id) for name in names for prompt_id in prompts}:
        raise ValueError("Course prefix banks are incomplete. Rebuild the full banks or move the partial file.")
    for (bank, prompt_id), items in banks.items():
        items.sort(key=lambda row: row["position"])
        last = items[-1]
        tokens = last["response_prefix_token_ids"]
        positions = [record["position"] for record in items]
        if len(set(positions)) != len(positions) or sum(pos <= 64 for pos in positions) > 32:
            raise ValueError("Invalid course prefix sample")
        for item in items:
            if (item["prompt"] != prompts[prompt_id].text or item["position"] < 1
                    or item["position"] > min(192, item["source_length"])
                    or len(item["response_prefix_token_ids"]) != item["position"] - 1
                    or item["response_prefix_token_ids"] != tokens[:item["position"] - 1]):
                raise ValueError(f"Invalid course prefix for {prompt_id}")
        save(path / bank / f"{file_key(prompt_id)}.json",
             dict(bank=bank, prompt_id=prompt_id, workload=prompts[prompt_id].workload,
                  seed=last["source_generation_seed"], positions=positions, tokens=tokens,
                  source_length=last["source_length"], course_source=str(source)))
    return True


@torch.inference_mode()
def alignment(teacher, model, name, rows, tok, device, banks, path):
    for directory in sorted(banks.iterdir()):
        if not directory.is_dir():
            continue
        for index, row in enumerate(rows, 1):
            dest = path / directory.name / f"{file_key(row.id)}.json"
            if dest.exists():
                continue
            source = directory / f"{file_key(row.id)}.json"
            payload = json.loads(source.read_text())
            prompt = encode(tok, row.text)
            positions = payload["positions"]
            context = prompt + payload["tokens"]
            metrics = []
            for offset in range(0, len(positions), 16):
                batch = positions[offset:offset + 16]
                start, end = batch[0] - 1, batch[-1]
                take = torch.tensor([position - 1 - start for position in batch], device=device)
                lp = logits_at(teacher, context, len(prompt), start, end, device)[take].float().log_softmax(-1)
                lq = logits_at(model, context, len(prompt), start, end, device)[take].float().log_softmax(-1)
                p, q = lp.exp(), lq.exp()
                tv = ((p - q).abs().sum(-1) * .5).clamp(0, 1)
                targets, drafts = lp.argmax(-1), lq.argmax(-1)
                for pos, fkl, rkl, distance, a, b in zip(
                        batch, (p * (lp - lq)).sum(-1).clamp_min(0).tolist(),
                        (q * (lq - lp)).sum(-1).clamp_min(0).tolist(), tv.tolist(),
                        targets.tolist(), drafts.tolist()):
                    metrics.append(dict(prefix_id=f"{directory.name}/{row.id}/{pos}", position=pos,
                                        forward_kl=fkl, reverse_kl=rkl, tv=distance,
                                        expected_acceptance=1 - distance, greedy_agreement=a == b,
                                        target_token=a, draft_token=b))
            save(dest, dict(bank=directory.name, draft=name, workload=row.workload, prompt_id=row.id,
                            prompt=row.text, prefixes=metrics))
            if index % 10 == 0 or index == len(rows):
                log_progress(f"{name}: {directory.name} alignment {index}/{len(rows)}")
