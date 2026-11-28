"""Prepare fixed teacher responses and train budget-matched LoRA drafts."""

from collections import defaultdict
import json
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from task2_attention_context_memory.utils import errors, log_progress, save, sync
from .data import CAP, encode, file_key, scheduled
from .models import install_lora, load_model, merge_lora
from .sampler import generate, ids


def teacher_pool(rows, model, tokenizer, eos, device, path):
    for index, row in enumerate(rows):
        dest = path / f"{file_key(row.id)}.json"
        if dest.exists():
            continue
        result = generate(model, encode(tokenizer, row.text), CAP[row.domain], eos,
                          6304 + 10007 * index, device)
        save(dest, dict(source_id=row.id, seed=6304 + 10007 * index, tokens=result.tokens,
                        termination=result.termination, elapsed_ms=result.elapsed_ms))
        log_progress(f"Teacher pool {index + 1}/{len(rows)} {row.id}: {len(result.tokens)} tokens")


def logits_at(model, tokens, prompt_length, start, end, device):
    # Last input is the context right before the last token being scored.
    context = ids(tokens[:prompt_length + end - 1], device)
    return model(input_ids=context, use_cache=False, logits_to_keep=end - start).logits[0]


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(method, seed, rows, teacher, student, tokenizer, eos, device, output, checkpoint,
          smoke=False):
    if device.type != "cuda" and not smoke:
        raise ValueError("Full Task 3 training needs CUDA")
    torch.manual_seed(seed)
    parameters = install_lora(student)
    optimizer = torch.optim.AdamW(parameters.values(), lr=3e-4, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    quota = {"math": 60, "short": 20} if smoke else {"math": 30_000, "short": 10_000}
    accumulation = 32 if smoke else 256
    schedule = {domain: scheduled(rows, domain, seed) for domain in quota}
    used = dict.fromkeys(quota, 0)
    cursor = dict.fromkeys(quota, 0)
    records, updates = [], []
    costs = defaultdict(float)
    peak = 0
    pending = 0
    pending_loss = 0.0
    resume = checkpoint / "resume.pt"
    adapter = checkpoint / "adapter.pt"
    output.mkdir(parents=True, exist_ok=True)
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        for name, parameter in parameters.items():
            parameter.data.copy_(state["adapter"][name])
            grad = state["grad"].get(name)
            parameter.grad = grad.to(device) if grad is not None else None
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        used, cursor = state["used"], state["cursor"]
        records, updates = state["records"], state["updates"]
        pending, pending_loss, peak = state["pending"], state["pending_loss"], state["peak"]
        costs.update(state["costs"])
        del state
        log_progress(f"{method}/{seed}: resumed at {used}, {len(updates)} attempted updates")

    def step():
        nonlocal pending, pending_loss
        sync(device)
        start = perf_counter()
        previous_scale = scaler.get_scale()
        scaler.unscale_(optimizer)
        for parameter in parameters.values():
            if parameter.grad is not None:
                parameter.grad.mul_(accumulation / pending)
        norm = torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0).item()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < previous_scale
        optimizer.zero_grad(set_to_none=True)
        sync(device)
        costs["optimizer_ms"] += (perf_counter() - start) * 1000
        mean = pending_loss / pending
        updates.append(dict(update=len(updates) + 1, total=sum(used.values()), tokens=pending,
                            kl=mean if math.isfinite(mean) else None,
                            grad_norm=norm if math.isfinite(norm) else None,
                            lr=optimizer.param_groups[0]["lr"], skipped=skipped))
        pending = 0
        pending_loss = 0.0
        log_progress(f"{method}/{seed}: update {len(updates)}, scored {sum(used.values()):,}/"
                     f"{sum(quota.values()):,}, KL {mean:.4f}, skipped={skipped}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    session_started = perf_counter()
    session_prior = costs["training_wall_ms"]
    while used != quota:
        # Restore the alternation exactly after a presentation-level checkpoint.
        preferred = "short" if records and records[-1]["domain"] == "math" else "math"
        other = "short" if preferred == "math" else "math"
        domain = preferred if used[preferred] < quota[preferred] else other
        limit = quota[domain]
        row = schedule[domain][cursor[domain] % len(schedule[domain])]
        prompt = encode(tokenizer, row.text)
        if method == "off":
            roll = json.loads((output.parent / "teacher_pool" / f"{file_key(row.id)}.json").read_text())
        else:
            seed_roll = seed + 1_000_003 * len(records)
            sample = generate(student, prompt, CAP[domain], eos, seed_roll, device)
            roll = dict(tokens=sample.tokens, seed=seed_roll, termination=sample.termination)
            costs["student_rollout_ms"] += sample.elapsed_ms
        response = roll["tokens"]
        count = min(len(response), limit - used[domain])
        context = prompt + response
        offset = 0
        while offset < count:
            n = min(count - offset, accumulation - pending)
            end = offset + n
            sync(device)
            start = perf_counter()
            with torch.no_grad():
                p = logits_at(teacher, context, len(prompt), offset, end, device).float().log_softmax(-1)
            sync(device)
            costs["teacher_scoring_ms"] += (perf_counter() - start) * 1000
            start = perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                q = logits_at(student, context, len(prompt), offset, end, device).float().log_softmax(-1)
                kl = F.kl_div(q, p, reduction="sum", log_target=True)
            scaler.scale(kl / accumulation).backward()
            pending_loss += kl.detach().item()
            del p, q, kl
            sync(device)
            costs["student_forward_backward_ms"] += (perf_counter() - start) * 1000
            used[domain] += n
            pending += n
            offset = end
            if pending == accumulation or used == quota:
                step()
        records.append(dict(source_id=row.id, domain=domain, seed=roll["seed"],
                            tokens=response, termination=roll["termination"],
                            scored=count, quota_truncated=count < len(response),
                            first_scored_position=1, last_scored_position=count))
        cursor[domain] += 1
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        if len(records) % 5 == 0 or used == quota:
            costs["training_wall_ms"] = session_prior + (perf_counter() - session_started) * 1000
            save_state(resume, dict(adapter={k: v.detach().cpu() for k, v in parameters.items()},
                                    grad={k: v.grad.detach().cpu() for k, v in parameters.items()
                                          if v.grad is not None},
                                    optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                    used=used, cursor=cursor, pending=pending, pending_loss=pending_loss,
                                    costs=dict(costs), peak=peak, records=records, updates=updates))
    assert pending == 0 and sum(r["scored"] for r in records) == sum(quota.values())
    teacher_pool_ms = 0.0
    if method == "off":
        teacher_pool_ms = sum(json.loads(file.read_text())["elapsed_ms"]
                              for file in (output.parent / "teacher_pool").glob("*.json"))
    save_state(adapter, {name: tensor.detach().cpu() for name, tensor in parameters.items()})
    save(output / "training.json", dict(method=method, seed=seed, quota=quota, used=used,
                                       presentations=records, updates=updates, costs=dict(costs),
                                       teacher_pool_ms=teacher_pool_ms,
                                       peak_training_bytes=peak or None,
                                       student_params=sum(p.numel() for p in student.parameters()),
                                       teacher_params=sum(p.numel() for p in teacher.parameters()),
                                       adapter_params=sum(p.numel() for p in parameters.values())))
    log_progress(f"{method}/{seed}: saved {adapter}")


def with_adapter(model, directory):
    params = install_lora(model)
    state = torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True)
    if params.keys() != state.keys():
        raise ValueError("Adapter projection names do not match the fresh backbone")
    for name, value in params.items():
        value.data.copy_(state[name])
    return model


@torch.inference_mode()
def merge(revisions, device, directory, prompt_batch, pad_token, output):
    draft = with_adapter(load_model("model_draft", revisions, device), directory)
    width = max(map(len, prompt_batch))
    padded = torch.tensor([[pad_token] * (width - len(row)) + row for row in prompt_batch],
                          device=device)
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in prompt_batch],
                        device=device)
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    kwargs = dict(input_ids=padded, attention_mask=mask, position_ids=positions,
                  use_cache=False, logits_to_keep=1)
    before = draft(**kwargs).logits
    sync(device)
    start = perf_counter()
    merge_lora(draft)
    sync(device)
    merge_ms = (perf_counter() - start) * 1000
    after = draft(**kwargs).logits
    error = errors(after, before)
    torch.testing.assert_close(after, before, atol=.25, rtol=.03)
    draft.save_pretrained(directory / "merged")
    save(output / "merge.json", dict(merge_ms=merge_ms, error=error))
