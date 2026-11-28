"""Part C Qwen retrieval evaluation, cache validation and independent resource timings."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import __version__ as hub_version
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, __version__
from transformers.cache_utils import DynamicCache

from .kv_storage import POLICIES, bytes_of, compress, reference_budget, token_bytes
from .utils import digest, environment, errors, log_progress, measure_once, read_jsonl, save, timed

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ANSWER = re.compile(r"(?<!\d)\d{5}(?!\d)")
QUESTION_MARKER = "\nQUESTION_BEGIN\n"
CASES = Path("data/kv_retrieval/kv_retrieval_cases.jsonl.gz")
PRE_PROGRESS_SHA256 = "b52171d46c10a377f6448d2e6ff245ca0a14ca6a417c7a17abacda996179efb0"


def prepare_prompt(row, tokenizer):
    user = row["user_text"]
    text = tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)
    user_start = text.index(user)
    if user.count(QUESTION_MARKER) != 1:
        raise ValueError(f"Expected exactly one staff question marker in {row['id']}")
    boundary = user.index(QUESTION_MARKER) + 1
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    cuts = encoded["offset_mapping"]
    split = next(i for i, (_, stop) in enumerate(cuts) if stop > user_start + boundary)
    evidence_start = user_start + row["evidence_char_start"]
    evidence_end = user_start + row["evidence_char_end"]
    evidence = [i for i, (start, stop) in enumerate(cuts) if start < evidence_end and stop > evidence_start]
    if not evidence or max(evidence) >= split:
        raise ValueError(f"Could not align gold evidence independently of question split for {row['id']}")
    if len(encoded["input_ids"]) <= split or not split:
        raise ValueError(f"Empty prefix or question suffix for {row['id']}")
    return encoded["input_ids"][:split], encoded["input_ids"][split:], evidence, user[boundary:]


def stack_cache(cache, start=0):
    return torch.stack([torch.stack((k[..., start:, :], v[..., start:, :]), dim=0)
                        for k, v in cache.to_legacy_cache()])


def dense_cache(pair):
    return DynamicCache.from_legacy_cache(tuple((entry[0], entry[1]) for entry in pair))


def forward_cached(model, ids, absolute, pair=None):
    physical = 0 if pair is None else pair.shape[-2]
    position = torch.arange(absolute, absolute + ids.shape[-1], device=ids.device)
    cache_positions = torch.arange(physical, physical + ids.shape[-1], device=ids.device)
    return model(input_ids=ids, past_key_values=None if pair is None else dense_cache(pair),
                 position_ids=position[None, :], cache_position=cache_positions,
                 use_cache=True, logits_to_keep=ids.shape[-1])


def prefill(model, ids, keep_logits=1):
    return model(input_ids=ids, use_cache=True, logits_to_keep=keep_logits)


def rotate_half(query):
    first, second = query.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def question_attention(model, prefix, suffix, absolute):
    """Rank positions using question queries and standard causal attention in FP32."""
    queries = []
    with ExitStack() as hooks:
        for layer in model.model.layers:
            hook = layer.self_attn.q_proj.register_forward_hook(
                lambda _module, _inputs, output: queries.append(output.detach())
            )
            hooks.callback(hook.remove)
        reference = forward_cached(model, suffix, absolute, prefix)
    cache = reference.past_key_values.to_legacy_cache()
    if len(cache) != len(queries):
        raise ValueError("Question query hook did not execute once per decoder layer")
    batch, length = suffix.shape
    heads = model.config.num_attention_heads
    dimension = prefix.shape[-1]
    positions = torch.arange(absolute, absolute + length, device=suffix.device)
    cosine, sine = model.model.rotary_emb(queries[0], positions[None, :])
    ranks = []
    for hidden, (keys, _) in zip(queries, cache):
        q = hidden.reshape(batch, length, heads, dimension).transpose(1, 2)
        q = (q * cosine[:, None] + rotate_half(q) * sine[:, None]).float()
        repeat = heads // keys.shape[1]
        key = keys.float().repeat_interleave(repeat, 1)
        attention = q @ key.transpose(-2, -1) / math.sqrt(dimension)
        mask = torch.arange(keys.shape[-2], device=keys.device) <= positions[:, None]
        probabilities = attention.masked_fill(~mask, -torch.inf).softmax(-1)
        ranks.append(probabilities[..., :absolute].mean(dim=(0, 1, 2)))
    scores = torch.stack(ranks).mean(0)
    return scores, reference.logits


def advance(model, state, tokens, absolute):
    expanded = state.decode()
    output = forward_cached(model, tokens, absolute, expanded)
    new = stack_cache(output.past_key_values, expanded.shape[-2])
    state.append(new)
    return output.logits


def divergence(reference, trial):
    left = reference.float().log_softmax(-1)
    right = trial.float().log_softmax(-1)
    return (left.exp() * (left - right)).sum(-1).mean().clamp_min(0).item()


def answer_nll(model, state, first_logits, answer, absolute, device):
    total, logits = 0., first_logits
    state = state.fork()
    for index, token in enumerate(answer):
        total += -logits.float().log_softmax(-1)[0, -1, token].item()
        if index + 1 < len(answer):
            logits = advance(model, state, torch.tensor([[token]], device=device), absolute + index)
    return total


def eos_tokens(model):
    ids = model.generation_config.eos_token_id
    return set(ids if isinstance(ids, list) else [ids])


def greedy(model, state, first_logits, absolute, device, max_new):
    tokens, logits = [], first_logits
    eos = eos_tokens(model)
    for index in range(max_new):
        token = int(logits[0, -1].argmax())
        tokens.append(token)
        if token in eos or index + 1 == max_new:
            break
        logits = advance(model, state, torch.tensor([[token]], device=device), absolute + index)
    return tokens


def selected(mask, prefix_length, evidence, policy):
    indices = (list(range(prefix_length)) if policy in {"fp16", "int4_token", "int4_channel"}
               else mask.tolist())
    overlap = len(set(evidence) & set(indices)) / len(evidence)
    return (overlap if policy in {"recent", "question", "hybrid"} else None), indices


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


@torch.inference_mode()
def evaluate_case(model, tokenizer, row, device, max_new, check_generation, progress_label=None):
    prefix_ids, suffix_ids, evidence, question = prepare_prompt(row, tokenizer)
    prefix = torch.tensor([prefix_ids], device=device)
    suffix = torch.tensor([suffix_ids], device=device)
    lctx, lquestion = len(prefix_ids), len(suffix_ids)
    absolute = lctx + lquestion
    full_ids = torch.cat((prefix, suffix), dim=-1)

    if progress_label:
        log_progress(f"{progress_label}: prefilling {lctx:,} context tokens")
    reset_peak(device)
    prefetched, prefill_ms = measure_once(lambda: prefill(model, prefix), device)
    pair = stack_cache(prefetched.past_key_values)
    del prefetched
    prefill_peak = peak(device)
    if progress_label:
        log_progress(f"{progress_label}: prefill finished in {prefill_ms:.1f} ms; scoring {lquestion} question tokens")
    (importance, split_logits), scoring_ms = measure_once(
        lambda: question_attention(model, pair, suffix, lctx), device
    )
    direct = prefill(model, full_ids, keep_logits=lquestion)
    reference = direct.logits
    del direct
    validation = errors(split_logits, reference)
    validation["last_token_argmax_match"] = bool(
        (split_logits[:, -1].argmax(-1) == reference[:, -1].argmax(-1)).all()
    )
    if not torch.isfinite(reference).all() or not torch.isfinite(split_logits).all() or validation["relative_l2"] > .03:
        raise ValueError(f"Full-cache split/direct validation failed on {row['id']}: {validation}")
    answer = tokenizer.encode(str(row["code"]).zfill(5), add_special_tokens=False)
    budget = reference_budget(pair)
    records = {}
    for index, policy in enumerate(POLICIES, 1):
        if progress_label:
            log_progress(f"{progress_label}: policy {index}/{len(POLICIES)} {policy}")
        reset_peak(device)
        (state, limit), encoding_ms = measure_once(lambda: compress(pair, policy, importance), device)
        pre_bytes = state.packed_bytes()
        realized = state.serialized_bytes()
        if realized != pre_bytes or (limit is not None and realized > limit):
            raise ValueError(f"Serialized cache exceeds matched budget for {policy} on {row['id']}")
        residual_pre = state.residual.shape[-2]
        retention, fp16_selected = selected(state.indices, lctx, evidence, policy)
        reconstruction = None
        if policy in {"int4_token", "int4_channel", "hybrid"}:
            restored = state.decode()
            reconstruction = {"k": errors(restored[:, 0], pair[:, 0]),
                              "v": errors(restored[:, 1], pair[:, 1])}
            del restored
        initial, suffix_ms = measure_once(lambda: advance(model, state, suffix, lctx), device)
        if not torch.isfinite(initial).all():
            raise ValueError(f"Non-finite logits for {row['id']} {policy}")
        if policy == "fp16":
            validation["unedited_cache_vs_packed_full_retention"] = errors(initial, split_logits)
            if validation["unedited_cache_vs_packed_full_retention"]["relative_l2"] > .003:
                raise ValueError(f"Retaining all cache entries changed the suffix logits on {row['id']}")
        first_logits = initial[:, -1:, :]
        nll = answer_nll(model, state, first_logits, answer, absolute, device)
        generated, decode_ms = measure_once(lambda: greedy(model, state, first_logits, absolute, device, max_new), device)
        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        match = ANSWER.search(decoded)
        prediction = match.group() if match else None
        packed_live = state.packed_bytes()
        policy_peak = peak(device)
        if policy == "fp16" and check_generation:
            ordinary = model.generate(full_ids, attention_mask=torch.ones_like(full_ids),
                                      max_new_tokens=max_new, do_sample=False,
                                      temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                      pad_token_id=tokenizer.eos_token_id)[0, absolute:].tolist()
            validation["ordinary_generation_ids"] = ordinary
            validation["full_cache_generation_match"] = ordinary == generated
            if ordinary != generated:
                raise ValueError(f"Retaining 100% of cache entries changed greedy generation on {row['id']}")
        records[policy] = {
            "correct": prediction == str(row["code"]).zfill(5), "prediction": prediction, "generation": decoded,
            "generated_token_ids": generated, "generated_tokens": len(generated),
            "decode_steps": (state.appended - lquestion - residual_pre
                             if policy in {"int4_token", "int4_channel"} else state.appended - lquestion),
            "answer_nll": nll, "answer_token_count": len(answer),
            "post_question_kl_fp16_to_policy": divergence(reference[:, -1], first_logits[:, -1]),
            "evidence_fp16_retained": retention, "reconstruction": reconstruction,
            "prefix_packed_bytes": pre_bytes, "prefix_serialized_bytes": realized, "matched_budget_bytes": limit,
            "prefix_fraction_of_fp16": realized / bytes_of(pair), "initial_residual_tokens": residual_pre,
            "actual_live_packed_bytes": packed_live, "live_packed_bytes_increase": packed_live - pre_bytes,
            "shared_suffix_and_decode_logical_fp16_bytes": state.appended * token_bytes(pair)
            if policy not in {"int4_token", "int4_channel"}
            else (state.appended - residual_pre) * token_bytes(pair),
            "live_residual_fp16_tokens": state.residual.shape[-2],
            "prefix_selection_and_packing_ms": encoding_ms, "prefill_ms": prefill_ms,
            "question_scoring_ms": scoring_ms if policy in {"question", "hybrid"} else 0.,
            "suffix_ms": suffix_ms, "decode_ms": decode_ms, "prefill_peak_allocated_bytes": prefill_peak,
            "policy_peak_allocated_bytes": policy_peak,
            "fp16_indices": (fp16_selected if policy in {"recent", "question", "hybrid"}
                             else list(range(lctx)) if policy == "fp16" else list(range(lctx - residual_pre, lctx))),
        }
    return {"id": row["id"], "target_tokens": row["target_tokens"], "encoded_tokens": absolute,
            "prefix_tokens": lctx, "suffix_tokens": lquestion, "position": row["position"],
            "distractors": row["distractors"], "gold": str(row["code"]).zfill(5), "question_suffix": question,
            "evidence_char_span": [row["evidence_char_start"], row["evidence_char_end"]],
            "evidence_excerpt": row["user_text"][row["evidence_char_start"]:row["evidence_char_end"]],
            "evidence_token_positions": evidence, "reference_int4_bytes": budget,
            "validation": validation, "conditions": records}


@torch.inference_mode()
def benchmark_systems(model, device, output, smoke=False):
    log_progress(f"C systems: starting synthetic cache benchmarks on {device}")
    config = model.config
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    sizes = (1025,) if smoke else (2048, 4096)
    rows = []
    for batch in ((1,) if smoke else (1, 8)):
        for length in sizes:
            shape = (config.num_hidden_layers, 2, batch, config.num_key_value_heads, length, head_dim)
            score_rng = torch.Generator(device=device).manual_seed(6305 + length + batch)
            scores = torch.rand(length, device=device, generator=score_rng)
            step = torch.full((batch, 1), 42, device=device, dtype=torch.long)
            for policy in POLICIES:
                row = {"policy": policy, "batch": batch, "length": length, "head_dim": head_dim,
                       "kv_heads": config.num_key_value_heads, "layers": config.num_hidden_layers}
                rows.append(row)
                label = f"C systems: batch {batch}, {length:,} tokens, {policy}"
                try:
                    count = 2 if smoke else 10
                    generator = torch.Generator(device=device).manual_seed(6304 + length + batch)
                    pair = torch.randn(shape, device=device, dtype=torch.float16, generator=generator)
                    row["encode"] = timed(lambda: compress(pair, policy, scores), device, count,
                                          progress_label=f"{label} encode")
                    state, _ = compress(pair, policy, scores)
                    del pair
                    row["serialized_bytes"] = state.serialized_bytes()
                    if state.packed_bytes() != row["serialized_bytes"]:
                        raise ValueError("Packing tensor byte count differs from actual serialization")
                    row["unpack"] = timed(state.decode, device, count, progress_label=f"{label} unpack")
                    row["decode_step_including_unpack_and_append"] = timed(
                        lambda: advance(model, state.fork(), step, length), device, count,
                        progress_label=f"{label} packed decode"
                    )
                    dense_reference = state.decode()
                    del state
                    row["dense_fp16_step_at_same_physical_length"] = timed(
                        lambda: forward_cached(model, step, length, dense_reference), device, count,
                        progress_label=f"{label} dense reference"
                    )
                    del dense_reference
                    row["status"] = "ok"
                except (RuntimeError, NotImplementedError) as exc:
                    row["status"] = f"{type(exc).__name__}: {exc}"
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                save(output, {"environment": environment(device), "conditions": rows,
                              "synthetic": "seeded shared FP16 cache values; real model cached decode step"})
                log_progress(f"{label}: {row['status']}; results saved to {output}")
    log_progress(f"C systems: finished {len(rows)} benchmark conditions")


def load_cases(course):
    path = course / CASES
    rows = read_jsonl(path)
    counts = Counter((row["target_tokens"], row["position"], row["distractors"]) for row in rows)
    if len(rows) != 180 or len(counts) != 18 or set(counts.values()) != {10}:
        raise ValueError("Expected 180 staff cases, with 10 in every factorial cell")
    if any(row["user_text"].count(QUESTION_MARKER) != 1 for row in rows):
        raise ValueError("Missing or repeated QUESTION_BEGIN markers in the frozen retrieval file")
    if len({row["id"] for row in rows}) != 180:
        raise ValueError("Retrieval prompt IDs are not unique")
    return rows, digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("quality", "systems"))
    parser.add_argument("--course", type=Path, default=Path("/content/atml-pa4-datasets"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--output", type=Path, default=Path("results/task2/kv"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if __version__ != "4.57.1" or hub_version != "0.36.2":
        parser.error("Part C requires transformers==4.57.1 and huggingface_hub==0.36.2")
    if args.smoke:
        args.output = args.output / "smoke"
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(6304)
    torch.backends.cuda.matmul.allow_tf32 = False
    log_progress(f"C {args.phase}: resolving {MODEL} on {device}")
    model_config = AutoConfig.from_pretrained(MODEL, revision=args.model_revision)
    revision = model_config._commit_hash
    if not revision:
        raise ValueError("Could not resolve a model commit")
    log_progress(f"C {args.phase}: loading FP16 model and tokenizer at revision {revision}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, dtype=torch.float16,
                                                attn_implementation="sdpa").to(device).eval()
    log_progress(f"C {args.phase}: model ready")
    metadata = {"environment": environment(device), "model": MODEL, "revision": revision,
                "transformers": __version__, "huggingface_hub": hub_version,
                "tokenizer": tokenizer.name_or_path, "backend": "sdpa",
                "group": 64, "evidence_rank": "mean causal question attention over queries, heads and layers",
                "decode_representation": "unpack to FP16 before ordinary SDPA; compress each completed append group",
                "max_new_tokens": 16, "extractor": ANSWER.pattern, "smoke": args.smoke}
    if args.phase == "systems":
        save(args.output / "systems_metadata.json", metadata)
        benchmark_systems(model, device, args.output / "systems.json", args.smoke)
        return
    log_progress(f"C quality: loading retrieval cases from {args.course / CASES}")
    rows, data_hash = load_cases(args.course)
    metadata["data_sha256"] = data_hash
    metadata["script_sha256"] = {name: digest(Path(__file__).with_name(name))
                                for name in ("kv_retrieval.py", "kv_storage.py")}
    manifest = args.output / "quality_metadata.json"
    signature = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous != dict(metadata, signature=signature):
            legacy_digests = {**metadata["script_sha256"], "kv_retrieval.py": PRE_PROGRESS_SHA256}
            legacy = dict(metadata, script_sha256=legacy_digests)
            legacy_signature = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
            if previous != dict(legacy, signature=legacy_signature):
                raise ValueError("Run settings or data changed; choose a fresh output directory")
            signature = legacy_signature
            log_progress("C quality: resuming results from before the logging update")
    else:
        save(manifest, dict(metadata, signature=signature))
    cases = rows[:1] if args.smoke else rows
    results_dir = args.output / "cases"
    existing = sum((results_dir / f"{index:04d}.json").is_file() for index in range(len(cases)))
    log_progress(f"C quality: {existing}/{len(cases)} prompts already saved")
    for index, row in enumerate(cases):
        path = results_dir / f"{index:04d}.json"
        if path.is_file():
            continue
        label = f"C quality: prompt {index + 1}/{len(cases)} ({row['id']})"
        log_progress(f"{label}: starting")
        result = evaluate_case(model, tokenizer, row, device, 16, index == 0, progress_label=label)
        result["signature"] = signature
        save(path, result)
        log_progress(f"{label}: saved {path}")
    log_progress(f"C quality: all {len(cases)} prompt results saved")


if __name__ == "__main__":
    main()
