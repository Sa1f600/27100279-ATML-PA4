"""Projection-level pruning, quantization, and resource-constrained allocation."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
BITS = (2, 3, 4, 8)
GROUP = 128
QUANT_HEADER_BYTES = 16


def projections(model):
    """Resolve the seven weight matrices in each Qwen decoder block."""
    found = {}
    for index, block in enumerate(model.model.layers):
        for name in PROJECTIONS:
            parent = "self_attn" if name in PROJECTIONS[:4] else "mlp"
            module = getattr(getattr(block, parent), name)
            if not isinstance(module, torch.nn.Linear):
                raise TypeError(f"Expected a Linear at layer {index}: {name}")
            found[f"{index:02d}.{name}"] = module
    parameters = {id(parameter): parameter for parameter in model.parameters()}
    eligible = {id(module.weight) for module in found.values()}
    if len(eligible) != len(found) or not eligible <= parameters.keys():
        raise ValueError("Unexpected shared or missing eligible weights")
    excluded = sum(p.numel() * p.element_size() for key, p in parameters.items() if key not in eligible)
    return found, excluded


def row_order(weight, norm=None):
    score = weight.float().abs()
    if norm is not None:
        score.mul_(norm)
    # Preserve actual zero weights even if some nonzeros have a Wanda score of zero.
    score.masked_fill_(weight == 0, -1)
    return score.argsort(dim=-1, stable=True)


def prune(weight, count, norm=None, structured=False):
    rows, columns = weight.shape
    if structured:
        if columns % 4 or count * 2 != weight.numel():
            raise ValueError("2:4 requires groups of four and exactly 50% sparsity")
        order = row_order(weight.reshape(rows, -1, 4), norm.reshape(-1, 4))
        grouped = weight.reshape(-1, 4).clone()
        grouped.scatter_(1, order.reshape(-1, 4)[:, :2], 0)
        reduced = grouped.reshape_as(weight)
    else:
        per_row, extra = divmod(count, rows)
        order = row_order(weight, norm)
        reduced = weight.clone()
        reduced.scatter_(1, order[:, :per_row], 0)
        if extra:
            reduced[:extra].scatter_(1, order[:extra, per_row:per_row + 1], 0)
    return reduced


def uniform_zeroes(shape, sparsity):
    return shape[0] * round(shape[1] * sparsity)


def pruning_probe(weight, norm):
    """Fraction of diagonal output energy lost with Wanda at 50%."""
    scores = weight.float().abs() * norm
    ranked = row_order(weight, norm)
    total_energy = scores.square().sum().item()
    removed = scores.gather(1, ranked[:, :weight.shape[1] // 2]).square().sum().item()
    magnitude = weight.float().abs()
    magnitude_order = row_order(weight)
    rank_overlap = {}
    for level in (0.25, 0.50, 0.75):
        count = round(weight.shape[1] * level)
        removed_by_mag = torch.zeros_like(weight, dtype=torch.bool)
        removed_by_mag.scatter_(1, magnitude_order[:, :count], True)
        overlap = removed_by_mag.gather(1, ranked[:, :count])
        rank_overlap[str(level)] = overlap.float().mean().item()

    def sampled_quantiles(values):
        flat = values.flatten()
        stride = max(1, math.ceil(flat.numel() / 65536))
        sample = flat[::stride]
        return torch.quantile(sample, sample.new_tensor([0, .25, .5, .75, .95, 1])).tolist()
    return {
        "relative_removed_diagonal_energy": removed / max(total_energy, 1e-30),
        "wanda_score_quantiles_sampled": sampled_quantiles(scores),
        "magnitude_quantiles_sampled": sampled_quantiles(magnitude),
        "wanda_magnitude_removed_set_overlap": rank_overlap,
    }


def allocate_pruning(shapes, sensitivities, sparsity):
    """Fit bounded sensitivity-ranked rates, then match uniform integer zeroes."""
    names = list(shapes)
    sizes = np.array([math.prod(shapes[name]) for name in names], dtype=np.int64)
    target = sum(uniform_zeroes(shapes[name], sparsity) for name in names)
    rank = np.array([sensitivities[name] for name in names])
    # Less sensitive matrices can bear higher sparsity. Tied scores get the same rank.
    _, inverse, counts = np.unique(rank, return_inverse=True, return_counts=True)
    midpoint_ranks = counts.cumsum() - (counts + 1) / 2
    offsets = .30 * (0.5 - midpoint_ranks[inverse] / max(1, len(names) - 1))
    minimum = (sizes + 9) // 10
    maximum = sizes * 85 // 100
    low, high = 0.0, 1.0
    for _ in range(60):
        center = (low + high) / 2
        ideal = np.clip((center + offsets) * sizes, minimum, maximum)
        if ideal.sum() < target:
            low = center
        else:
            high = center
    ideal = np.clip(((low + high) / 2 + offsets) * sizes, minimum, maximum)
    assigned = np.floor(ideal).astype(np.int64)
    deficit = target - int(assigned.sum())
    candidates = np.argsort(-(ideal - assigned), kind="stable")
    candidates = candidates[assigned[candidates] < maximum[candidates]]
    if not 0 <= deficit <= len(candidates):
        raise ValueError(f"Could not round sparsity allocation to {target} weights")
    assigned[candidates[:deficit]] += 1
    return {name: int(count) for name, count in zip(names, assigned)}


@dataclass
class Quantized:
    codes: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    columns: int

    def reconstruct(self, row_divisor=None):
        scale = self.scale
        if row_divisor is not None:
            # One producer-output divisor per row is folded into every group scale.
            scale = (scale.float() / row_divisor.float()[:, None, None]).half()
            if not torch.isfinite(scale).all() or (scale == 0).any():
                raise ValueError("Folding produced an invalid FP16 group scale")
        result = (self.codes.float() - self.zero.float()) * scale.float()
        return result.flatten(1)[:, :self.columns]


def quantize(weight, bits):
    """Unsigned asymmetric PTQ, FP16 scales, uint8 zero-points and ties-to-even."""
    rows, columns = weight.shape
    values = torch.nn.functional.pad(weight.float(), (0, -columns % GROUP))
    groups = values.reshape(rows, -1, GROUP)
    # Include zero in the representable range, including for one-sign groups.
    minimum = groups.amin(dim=2, keepdim=True).clamp_max(0)
    maximum = groups.amax(dim=2, keepdim=True).clamp_min(0)
    levels = (1 << bits) - 1
    extent = maximum - minimum
    scale = torch.where(extent > 0, extent / levels, 1).clamp_min(2 ** -24).half()
    if not torch.isfinite(scale).all():
        raise ValueError("Invalid FP16 group scale")
    zero = (-minimum / scale.float()).round().clamp(0, levels).to(torch.uint8)
    codes = ((groups / scale.float()).round() + zero).clamp_(0, levels).to(torch.uint8)
    return Quantized(codes, scale, zero, columns)


def quantized_bytes(shape, bits, channel_scales):
    rows, columns = shape
    groups = rows * math.ceil(columns / GROUP)
    return {
        "codes": groups * ((GROUP * bits + 7) // 8),
        "group_scales": 2 * groups,
        "zero_points": groups,
        "channel_compensation": 2 * columns if channel_scales else 0,
        "projection_header": QUANT_HEADER_BYTES,
    }


def explicit_compensation(name):
    # down_proj consumes SiLU(gate_proj(x)) * up_proj(x). Its input compensation
    # can be folded into the output rows (including group scales) of up_proj.
    return not name.endswith(".down_proj")


def awq_scale(mean_abs, alpha):
    if alpha == 0:
        return torch.ones_like(mean_abs, dtype=torch.float16)
    scales = mean_abs.clamp_min(1e-6).pow(alpha)
    scales /= (scales.max() * scales.min()).sqrt()
    return scales.clamp(1 / 128, 128).half()


def effective_weight(weight, bits, scale=None, row_divisor=None):
    scaled = weight if scale is None else weight.float() * scale
    result = quantize(scaled, bits).reconstruct(row_divisor)
    return result if scale is None else result / scale


def squared_error(inputs, weight, altered, bias=None):
    reference = inputs @ weight.float().T
    if bias is not None:
        reference += bias.float()
    delta = inputs @ (altered.float() - weight.float()).T
    energy = reference.square().sum().item()
    se = delta.square().sum().item()
    return {"squared_error": se, "reference_energy": energy,
            "relative_mse": se / max(energy, 1e-30), "output_elements": reference.numel()}


def search_awq(inputs, weight, mean_abs, bits, alphas, bias=None):
    reference = inputs @ weight.float().T
    if bias is not None:
        reference += bias.float()
    energy = reference.square().sum().item()
    candidates = []
    for alpha in alphas:
        scale = awq_scale(mean_abs, alpha).float()
        reconstructed = effective_weight(weight, bits, scale).half()
        change = inputs @ (reconstructed.float() - weight.float()).T
        candidates.append({"alpha": alpha, "relative_mse":
                           change.square().sum().item() / max(energy, 1e-30)})
    return min(candidates, key=lambda row: row["relative_mse"])["alpha"], candidates


def allocate_bits(shapes, losses, reference_bits):
    """Minimize the sum of isolated normalized errors with an integer byte budget."""
    names = list(shapes)
    n = len(names)
    choices = len(BITS)
    storage = np.array([
        [sum(quantized_bytes(shapes[name], bits, explicit_compensation(name)).values())
         for bits in BITS] for name in names
    ], dtype=np.int64)
    uniform_index = BITS.index(reference_bits)
    budget = int(storage[:, uniform_index].sum())
    weights = storage - storage[:, [0]]
    unit = int(np.gcd.reduce(weights.ravel()))
    costs = np.array([[losses[name][bits] for bits in BITS] for name in names])
    constraints = lil_matrix((n + 1 + choices, n * choices), dtype=float)
    for index in range(n):
        constraints[index, index * choices:(index + 1) * choices] = 1
    constraints[n, :] = (weights // unit).ravel()
    for index in range(choices):
        constraints[n + 1 + index, index::choices] = 1
    minimum_bytes = int(storage[:, 0].sum())
    result = milp(
        costs.ravel() * 1e4, integrality=np.ones(n * choices), bounds=Bounds(0, 1),
        constraints=LinearConstraint(
            constraints.tocsr(), [1] * n + [-np.inf] * (1 + choices),
            [1] * n + [(budget - minimum_bytes) // unit] + [n - 1] * choices,
        ),
        options={"time_limit": 120, "mip_rel_gap": 1e-5},
    )
    if result.x is None:
        raise RuntimeError(f"Mixed precision optimizer failed: {result.message}")
    selected = result.x.reshape(n, choices).argmax(axis=1)
    assignment = {name: BITS[index] for name, index in zip(names, selected)}
    packed = int(storage[np.arange(n), selected].sum())
    if packed > budget or len(set(assignment.values())) < 2:
        raise ValueError(f"Expected genuinely mixed precision within {budget} bytes, got {packed}")
    return assignment, {
        "eligible_byte_budget": budget, "eligible_packed_bytes": packed,
        "objective": float(costs[np.arange(n), selected].sum()),
        "uniform_objective": float(costs[:, uniform_index].sum()),
        "optimizer_status": int(result.status), "optimizer_message": result.message,
        "relative_mip_gap": getattr(result, "mip_gap", None),
    }
