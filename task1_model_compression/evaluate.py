"""Paired likelihood, downstream, and dense FP16 resource measurements."""

import math
import time

import torch
import torch.nn.functional as F


def log_progress(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


@torch.inference_mode()
def conditional_nll(model, requests, batch_size, logits_chunk, device, pad_token, progress_label=None):
    """Pair each target token with the preceding position's logits."""
    results = []
    if progress_label:
        start = time.perf_counter()
        next_report = min(32, len(requests))
        log_progress(f"{progress_label}: scoring {len(requests):,} requests")
    for batch in chunks(requests, batch_size):
        length = max(len(tokens) - 1 for tokens, _ in batch)
        padded = [tokens[:-1] + [pad_token] * (length - len(tokens) + 1) for tokens, _ in batch]
        inputs = torch.tensor(padded, dtype=torch.long, device=device)
        # Right padding is future context and cannot affect an earlier causal token.
        hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state
        states, targets, counts = [], [], []
        for row, (tokens, first_target) in enumerate(batch):
            states.append(hidden[row, first_target - 1:len(tokens) - 1])
            targets.extend(tokens[first_target:])
            counts.append(len(tokens) - first_target)
        states = torch.cat(states)
        targets = torch.tensor(targets, dtype=torch.long, device=device)
        losses = []
        for offset in range(0, len(targets), logits_chunk):
            stop = offset + logits_chunk
            logits = model.lm_head(states[offset:stop]).float()
            losses.append(F.cross_entropy(logits, targets[offset:stop], reduction="none"))
        sums = torch.stack([loss.sum() for loss in torch.cat(losses).split(counts)])
        if not torch.isfinite(sums).all():
            raise FloatingPointError("Non-finite conditional NLL")
        results.extend(sums.tolist())
        if progress_label and (len(results) >= next_report or len(results) == len(requests)):
            log_progress(f"{progress_label}: {len(results):,}/{len(requests):,} requests "
                         f"({time.perf_counter() - start:.1f}s)")
            next_report = len(results) + 128
    return results


def perplexity(model, windows, settings):
    nll = conditional_nll(model, [(window.tokens, 1) for window in windows], **settings)
    rows = [{"id": window.id, "n": len(window.tokens) - 1, "nll": loss}
            for window, loss in zip(windows, nll)]
    tokens = sum(row["n"] for row in rows)
    mean = math.fsum(nll) / tokens
    return {"scored_tokens": tokens, "mean_nll": mean, "perplexity": math.exp(mean), "windows": rows}


def hellaswag(model, examples, settings):
    requests = [(ids, example.context_length) for example in examples for ids in example.sequences]
    order = sorted(range(len(requests)), key=lambda index: len(requests[index][0]))
    sorted_nll = conditional_nll(model, [requests[index] for index in order], **settings)
    scores = [0.0] * len(requests)
    for index, nll in zip(order, sorted_nll):
        scores[index] = -nll
    rows = []
    for example, scores_for_example in zip(examples, chunks(scores, 4)):
        lengths = [len(choice) for choice in example.choices]
        normalized = [score / length for score, length in zip(scores_for_example, lengths)]
        raw_prediction = max(range(4), key=scores_for_example.__getitem__)
        norm_prediction = max(range(4), key=normalized.__getitem__)
        rows.append({
            "id": example.id, "label": example.label,
            "scores": scores_for_example, "character_lengths": lengths, "normalized_scores": normalized,
            "prediction": raw_prediction, "prediction_norm": norm_prediction,
            "correct": raw_prediction == example.label, "correct_norm": norm_prediction == example.label,
        })
    return {"n": len(rows), "acc": sum(row["correct"] for row in rows) / len(rows),
            "acc_norm": sum(row["correct_norm"] for row in rows) / len(rows), "examples": rows}


@torch.inference_mode()
def benchmark(model, device, token, repetitions=5, warmups=2, prompt_sizes=(512, 2048), decode_steps=64,
              progress=False):
    """Time prefilling and exactly 64 cached forwards on a matched forced continuation."""
    figures = {"execution": "dense FP16", "repetitions": repetitions, "warmups": warmups,
               "batch_size": 1, "forced_token_id": token, "decode_steps": decode_steps, "prompts": {}}
    step = torch.full((1, 1), token, device=device, dtype=torch.long)
    for length in prompt_sizes:
        if progress:
            log_progress(f"Benchmark: {length:,}-token prompt, {warmups} warmups and {repetitions} repetitions")
        input_ids = step.expand(1, length).contiguous()
        prefill_ms, decode_ms, peaks = [], [], []
        for run in range(warmups + repetitions):
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            synchronize(device)
            prefill = (time.perf_counter() - start) * 1000
            cache = output.past_key_values
            del output
            start = time.perf_counter()
            for _ in range(decode_steps):
                output = model(input_ids=step, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = output.past_key_values
            synchronize(device)
            decode = (time.perf_counter() - start) * 1000
            if run >= warmups:
                prefill_ms.append(prefill)
                decode_ms.append(decode)
                if device.type == "cuda":
                    peaks.append(torch.cuda.max_memory_allocated(device))
                if progress:
                    log_progress(f"Benchmark: {length:,} tokens, repetition {len(prefill_ms)}/{repetitions}, "
                                 f"prefill {prefill:.1f} ms, decode {decode:.1f} ms")
            del output, cache
        figures["prompts"][str(length)] = {
            "prefill_ms": prefill_ms, "decode_ms": decode_ms,
            "peak_allocated_bytes": max(peaks) if peaks else None,
        }
    return figures
