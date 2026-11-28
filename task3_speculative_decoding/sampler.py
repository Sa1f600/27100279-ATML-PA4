"""Exact full-vocabulary sampling with a one-token pending cache suffix."""

from dataclasses import dataclass, field
from time import perf_counter

import torch

from task2_attention_context_memory.utils import sync


def probabilities(logits):
    return logits.float().softmax(dim=-1)


def draw(weights, rng):
    # Exponential race supports unnormalized weights and uses the provided generator.
    noise = torch.empty_like(weights).exponential_(generator=rng)
    return (weights / noise).argmax(dim=-1, keepdim=True)


def verify(p, q, token, rng, incorrect=False):
    """Vectorized single-position acceptance and residual sampling."""
    p_x = p.gather(-1, token)
    q_x = q.gather(-1, token)
    accepted = torch.rand(p_x.shape, device=p.device, generator=rng) * q_x < p_x
    residual = p if incorrect else (p - q).clamp_min(0)
    return accepted, residual


def ids(values, device):
    return torch.as_tensor(values, dtype=torch.long, device=device).reshape(1, -1)


class Cache:
    def __init__(self, model):
        self.model = model
        self.past = None
        self.length = 0
        self.calls = 0

    def append(self, inputs, keep):
        if inputs.size(1) == 0:
            raise ValueError("Cache append requires at least one token")
        positions = torch.arange(self.length, self.length + inputs.size(1), device=inputs.device)
        out = self.model(input_ids=inputs, past_key_values=self.past, use_cache=True,
                         cache_position=positions, position_ids=positions[None], logits_to_keep=keep)
        self.past = out.past_key_values
        self.length += inputs.size(1)
        self.calls += 1
        if self.past.get_seq_length() != self.length:
            raise AssertionError("Cache length and absolute position diverged")
        return out.logits[0]

    def crop(self, length):
        if not 0 < length <= self.length:
            raise AssertionError((length, self.length))
        if length < self.length:
            self.past.crop(length)
            self.length = length
        if self.past.get_seq_length() != length:
            raise AssertionError("Cache rollback failed")


@dataclass
class Generation:
    tokens: list = field(default_factory=list)
    rounds: list = field(default_factory=list)
    prefill_ms: dict = field(default_factory=dict)
    termination: str = "cap"
    elapsed_ms: float = 0
    decode_ms: float = 0
    peak_bytes: int | None = None
    target_calls: int = 0
    draft_calls: int = 0
    pending_token: int | None = None


class Clock:
    def __init__(self, device, detailed):
        self.device = device
        self.detailed = detailed

    def measure(self, function, force=False):
        if not (self.detailed or force):
            return function(), 0.0
        sync(self.device)
        start = perf_counter()
        result = function()
        sync(self.device)
        return result, (perf_counter() - start) * 1000


@torch.inference_mode()
def generate(target, prompt, cap, eos, seed, device, draft=None, gamma=4, detailed=False,
             audit_cache=False):
    """Generate one unpadded prompt. The caller strips padding with its attention mask."""
    if not prompt or cap < 1 or gamma < 1:
        raise ValueError("Expected nonempty prompt and positive cap/gamma")
    clock = Clock(device, detailed)
    rng = torch.Generator(device=device).manual_seed(seed)
    result = Generation()
    inputs = ids(prompt, device)
    if detailed and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = perf_counter()
    target_cache = Cache(target)
    target_next, result.prefill_ms["target"] = clock.measure(
        lambda: target_cache.append(inputs, 1)[-1], force=True)
    draft_cache = Cache(draft) if draft is not None else None
    if draft_cache is not None:
        draft_next, result.prefill_ms["draft"] = clock.measure(
            lambda: draft_cache.append(inputs, 1)[-1], force=True)
    decode_start = perf_counter()
    pending = None
    while len(result.tokens) < cap and result.termination != "eos":
        if draft_cache is None:
            if pending is not None:
                target_next = target_cache.append(pending, 1)[-1]
            pending = draw(probabilities(target_next), rng).reshape(1, 1)
            token = pending.item()
            result.tokens.append(token)
            if token in eos:
                result.termination = "eos"
            continue

        count = min(gamma, cap - len(result.tokens))
        base = len(prompt) + len(result.tokens)
        old_pending = pending

        def catch_up():
            if old_pending is None:
                return draft_next
            return draft_cache.append(old_pending, 1)[-1]

        draft_next, catchup_ms = clock.measure(catch_up)

        def propose():
            proposals, distributions = [], []
            logits = draft_next
            for _ in range(count):
                q = probabilities(logits)
                token = draw(q, rng).reshape(1, 1)
                proposals.append(token)
                distributions.append(q)
                logits = draft_cache.append(token, 1)[-1]
            return torch.cat(proposals, dim=1), distributions

        (proposed, qs), proposal_ms = clock.measure(propose)

        def target_verify():
            if old_pending is None:
                logits = target_cache.append(proposed, count)
                return torch.cat((target_next[None], logits))
            return target_cache.append(torch.cat((old_pending, proposed), dim=1), count + 1)

        logits, verification_ms = clock.measure(target_verify)

        def select():
            ps = probabilities(logits)
            proposed_ids = proposed[0].tolist()
            emitted = []
            accepted = examined = 0
            reason = "full"
            suffix = None
            for token, p, q in zip(proposed_ids, ps, qs):
                examined += 1
                ok, residual = verify(p, q, proposed[:, examined - 1], rng)
                if not ok.item():
                    suffix = draw(residual, rng).reshape(1, 1)
                    emitted.append(suffix.item())
                    reason = "rejection"
                    break
                accepted += 1
                emitted.append(token)
                if token in eos:
                    reason = "accepted_eos"
                    break
            if reason == "full" and len(result.tokens) + len(emitted) < cap:
                suffix = draw(ps[count], rng).reshape(1, 1)
                emitted.append(suffix.item())
                reason = "bonus"
            return emitted, accepted, examined, suffix, reason

        (emitted, accepted, examined, pending, reason), selection_ms = clock.measure(select)

        def rollback():
            target_cache.crop(base + accepted)
            draft_cache.crop(base + accepted)

        _, rollback_ms = clock.measure(rollback)
        result.tokens.extend(emitted)
        if emitted[-1] in eos:
            result.termination = "eos"
        result.rounds.append(dict(proposed=count, examined=examined, accepted=accepted,
                                  emitted=len(emitted), reason=reason, draft_ms=proposal_ms,
                                  verify_ms=verification_ms, selection_ms=selection_ms,
                                  cache_ms=rollback_ms + catchup_ms,
                                  verification_width=count + int(old_pending is not None)))

    sync(device)
    result.decode_ms = (perf_counter() - decode_start) * 1000
    result.elapsed_ms = (perf_counter() - start) * 1000
    result.target_calls = target_cache.calls
    result.draft_calls = draft_cache.calls if draft_cache is not None else 0
    result.pending_token = pending.item() if pending is not None else None
    if detailed and device.type == "cuda":
        result.peak_bytes = torch.cuda.max_memory_allocated(device)
    if audit_cache:
        full = ids(prompt + result.tokens, device)
        for cache in [c for c in (target_cache, draft_cache) if c is not None]:
            # Replay the last committed token to check the logits after rollback as well as position.
            cache.crop(full.size(1) - 1)
            actual = cache.append(full[:, -1:], 1)
            expected = cache.model(input_ids=full, use_cache=False, logits_to_keep=1).logits[0]
            torch.testing.assert_close(actual, expected, atol=0.15, rtol=0.02)
    return result
