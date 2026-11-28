"""Required 100,000-sequence joint goodness-of-fit and real cache checks."""

from itertools import product

import numpy as np
import torch
from scipy.stats import chisquare

from .sampler import Cache, draw, generate, ids, verify


def markov(trials=100_000):
    p = torch.tensor([[.62, .23, .15], [.19, .65, .16], [.28, .18, .54], [.45, .35, .20]])
    q = torch.tensor([[.13, .56, .31], [.53, .16, .31], [.13, .68, .19], [.12, .28, .60]])
    sequences = list(product(range(3), repeat=3))
    exact = np.array([float(p[3, a]) * float(p[a, b]) * float(p[b, c]) for a, b, c in sequences])
    exact /= exact.sum()
    assert (exact * trials).min() >= 10

    def experiment(incorrect):
        rng = torch.Generator().manual_seed(6304)
        output = torch.full((trials, 4), 3, dtype=torch.long)
        cursor = torch.zeros(trials, dtype=torch.long)
        for _ in range(3):
            rows = (cursor < 3).nonzero().flatten()
            writes = cursor[rows]
            previous = output[rows, writes]
            active = rows
            for offset in range(2):
                valid = writes + offset < 3
                active, writes, previous = active[valid], writes[valid], previous[valid]
                if not len(active):
                    break
                pp, qq = p[previous], q[previous]
                token = draw(qq, rng)
                accepted, residual = verify(pp, qq, token, rng, incorrect)
                accepted = accepted.flatten()
                rejected = ~accepted
                result = token.flatten()
                result[rejected] = draw(residual[rejected], rng).flatten()
                output[active, writes + offset + 1] = result
                cursor[active] += 1
                active, writes, previous = active[accepted], writes[accepted], result[accepted]
            valid = cursor[active] < 3
            active, previous = active[valid], previous[valid]
            if len(active):
                output[active, cursor[active] + 1] = draw(p[previous], rng).flatten()
                cursor[active] += 1
        assert (cursor == 3).all()
        counts = torch.bincount(output[:, 1:] @ torch.tensor([9, 3, 1]), minlength=27).numpy()
        test = chisquare(counts, exact * trials)
        return dict(chi_square=float(test.statistic), p_value=float(test.pvalue), counts=counts.tolist())

    correct, negative = experiment(False), experiment(True)
    if correct["p_value"] < .01 or negative["p_value"] >= .01:
        raise AssertionError((correct, negative))
    return dict(trials=trials, sequences=sequences, theoretical=exact.tolist(),
                exact_sampler=correct, negative_control=negative)


@torch.inference_mode()
def check_models(target, draft, prompt, eos, device):
    errors, padding_errors = [], []
    padded = torch.tensor([[0, 0, *prompt]], device=device)
    mask = padded.new_tensor([[0, 0, *([1] * len(prompt))]])
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    for model in (target, draft):
        cache = Cache(model)
        split = len(prompt) // 2
        cache.append(ids(prompt[:split], device), 1)
        actual = cache.append(ids(prompt[split:], device), 1)
        expected = model(input_ids=ids(prompt, device), logits_to_keep=1, use_cache=False).logits[0]
        torch.testing.assert_close(actual, expected, atol=.15, rtol=.02)
        errors.append(float((actual.float() - expected.float()).abs().max()))
        padded_logits = model(input_ids=padded, attention_mask=mask, position_ids=positions,
                              logits_to_keep=1, use_cache=False).logits[0]
        torch.testing.assert_close(padded_logits, expected, atol=.15, rtol=.02)
        padding_errors.append(float((padded_logits.float() - expected.float()).abs().max()))
    one = generate(target, padded[mask.bool()].tolist(), 1, eos, 6304, device, draft, 4, audit_cache=True)
    full = generate(target, prompt, 7, set(), 6304, device, target, 2, audit_cache=True)
    assert len(one.tokens) == 1 and len(full.tokens) == 7
    assert full.rounds[0]["reason"] == "bonus"
    stopped = generate(target, prompt, 8, {full.tokens[0]}, 6304, device, target, 2, audit_cache=True)
    assert stopped.tokens == full.tokens[:1] and stopped.termination == "eos"
    for seed in (6304, 6305, 6306, 6307, 6308):
        mixed = generate(target, prompt, 9, set(), seed, device, draft, 4, audit_cache=True)
        if any(event["reason"] == "rejection" for event in mixed.rounds):
            break
    else:
        raise AssertionError("A real-model rejection was not observed in the cache probe")
    return dict(split_prefill_max_abs=errors, padding_max_abs=padding_errors, one_token=one.rounds,
                bonus_and_cap=full.rounds, eos=stopped.rounds, draft_target=mixed.rounds)
