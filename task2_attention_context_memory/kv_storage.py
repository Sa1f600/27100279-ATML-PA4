"""Packed KV prefix representations and matched byte-budget policies."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

GROUP = 64
POLICIES = ("fp16", "recent", "question", "int4_token", "int4_channel", "hybrid")


def bytes_of(tensor):
    return tensor.numel() * tensor.element_size()


def pack(codes, bits):
    group = 8 // bits
    shifts = torch.arange(group, device=codes.device, dtype=torch.int32) * bits
    return (codes.unflatten(-1, (-1, group)).int() << shifts).sum(-1).to(torch.uint8)


def unpack(packed, bits):
    group = 8 // bits
    shifts = torch.arange(group, device=packed.device, dtype=torch.int32) * bits
    return ((packed.int()[..., None] >> shifts) & ((1 << bits) - 1)).flatten(-2)


@dataclass(frozen=True)
class Quantized:
    payload: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    bits: int
    transposed: bool

    def tensors(self):
        return self.payload, self.scale, self.offset

    def decode(self):
        restored = (unpack(self.payload, self.bits) * self.scale.float() + self.offset.float()).half()
        restored = restored.flatten(-2)
        return restored.transpose(-1, -2) if self.transposed else restored


def encode_quantized(values, bits, transpose=False):
    # Group-wise min-offset affine coding with FP16 scale and offset;
    # nearest integer (ties to even) and no integer zero point.
    if transpose:
        values = values.transpose(-1, -2)
    grouped = values.float().unflatten(-1, (-1, GROUP))
    minimum = grouped.amin(dim=-1, keepdim=True)
    maximum = grouped.amax(dim=-1, keepdim=True)
    levels = (1 << bits) - 1
    offset = minimum.half()
    scale = ((maximum - minimum) / levels).clamp_min(2 ** -24).half()
    codes = ((grouped - offset.float()) / scale.float()).round().clamp_(0, levels)
    return Quantized(pack(codes, bits), scale, offset, bits, transpose)


@dataclass(frozen=True)
class LowPair:
    k: Quantized
    v: Quantized

    def tensors(self):
        return (*self.k.tensors(), *self.v.tensors())

    def decode(self):
        return torch.stack((self.k.decode(), self.v.decode()), dim=1)


def quantize_pair(pair, bits, channel_key):
    return LowPair(encode_quantized(pair[:, 0], bits, channel_key),
                   encode_quantized(pair[:, 1], bits))


def token_bytes(pair):
    return bytes_of(pair) // pair.shape[-2]


def reference_budget(pair):
    return estimate(pair.shape, 4)


def estimate(shape, bits):
    layers, _, batch, heads, length, dim = shape
    if dim % GROUP:
        raise ValueError(f"KV head width {dim} is not a multiple of {GROUP}")
    complete, tail = divmod(length, GROUP)
    channels = 2 * layers * batch * heads * dim
    return channels * (complete * (GROUP * bits // 8 + 4) + tail * 2)


def safeguards(length, device):
    return torch.cat((torch.arange(min(8, length), device=device),
                      torch.arange(max(min(8, length), length - 64), length, device=device)))


def priorities(length, device, scores):
    protected = safeguards(length, device)
    allowed = torch.ones(length, device=device, dtype=torch.bool)
    allowed[protected] = False
    remaining = allowed.nonzero().flatten()
    if scores is None:
        candidates = remaining.flip(0)
    else:
        candidates = remaining[scores[remaining].argsort(descending=True, stable=True)]
    return protected, torch.cat((protected, candidates))


@dataclass
class PackedCache:
    """Own only packed prefix pieces and the current unquantized append buffer."""

    full: torch.Tensor
    residual: torch.Tensor
    prefix_length: int
    indices: torch.Tensor | None = None
    initial_low: LowPair | None = None
    groups: list[LowPair] = field(default_factory=list)
    bits: int = 0
    channel_key: bool = False
    layout: str = ""
    appended: int = 0
    initial_residual_tokens: int = 0

    @property
    def length(self):
        return self.prefix_length + self.appended

    def decode(self):
        low = self.initial_low.decode() if self.initial_low is not None else None
        if self.layout == "hybrid":
            prefix = self.full.new_empty((*self.full.shape[:-2], self.prefix_length, self.full.shape[-1]))
            chosen = self.indices.long()
            prefix.index_copy_(-2, chosen, self.full)
            other = torch.ones(self.prefix_length, dtype=torch.bool, device=prefix.device)
            other[chosen] = False
            prefix.index_copy_(-2, other.nonzero().flatten(), low)
        elif low is not None:
            prefix = low
        else:
            prefix = self.full
        parts = [prefix] if prefix.shape[-2] else []
        parts.extend(group.decode() for group in self.groups)
        if self.residual.shape[-2]:
            parts.append(self.residual)
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=-2) if parts else self.residual

    def tensors(self):
        yield self.full
        yield self.residual
        if self.indices is not None:
            yield self.indices
        if self.initial_low is not None:
            yield from self.initial_low.tensors()
        for group in self.groups:
            yield from group.tensors()

    def packed_bytes(self):
        return sum(bytes_of(tensor) for tensor in self.tensors())

    def serialized_bytes(self):
        """Count the actual raw byte stream, serializing tensor slices one at a time."""
        count = 0
        for tensor in self.tensors():
            for block in tensor:
                count += len(block.contiguous().cpu().numpy().tobytes())
        return count

    def fork(self):
        return PackedCache(self.full, self.residual, self.prefix_length, self.indices,
                           self.initial_low, self.groups.copy(), self.bits,
                           self.channel_key, self.layout, self.appended, self.initial_residual_tokens)

    def append(self, pair):
        self.appended += pair.shape[-2]
        self.residual = torch.cat((self.residual, pair), dim=-2)
        if self.bits:
            complete = self.residual.shape[-2] // GROUP * GROUP
            if complete:
                self.groups.append(quantize_pair(self.residual[..., :complete, :], self.bits, self.channel_key))
                self.residual = self.residual[..., complete:, :].clone()


def compress(pair, policy, scores=None):
    layers, _, batch, heads, length, dim = pair.shape
    if policy not in POLICIES or pair.dtype != torch.float16:
        raise ValueError("Expected supported policy and FP16 K/V")
    empty = pair.new_empty((*pair.shape[:-2], 0, dim))
    budget = reference_budget(pair)
    index_bytes = 4
    per_token = token_bytes(pair)
    if policy == "fp16":
        return PackedCache(pair, empty, length, layout=policy), None
    if policy in {"recent", "question", "hybrid"}:
        protected, ranked = priorities(length, pair.device, scores if policy != "recent" else None)
        if policy in {"recent", "question"}:
            keep = min(length, budget // (per_token + index_bytes))
            if keep < len(protected):
                raise ValueError("INT4 budget cannot hold the required FP16 safeguards")
            chosen = ranked[:keep].sort().values
            state = PackedCache(pair.index_select(-2, chosen), empty, keep, chosen.int(), layout=policy)
        else:
            for groups in range(1, (length - len(protected)) // GROUP + 1):
                low_count = groups * GROUP
                keep = length - low_count
                low_shape = (layers, 2, batch, heads, low_count, dim)
                if keep * (per_token + index_bytes) + estimate(low_shape, 2) <= budget:
                    break
            else:
                raise ValueError("INT4 budget cannot hold the hybrid safeguards")
            chosen = ranked[:keep].sort().values
            remaining = ranked[keep:].sort().values
            state = PackedCache(pair.index_select(-2, chosen), empty, length, chosen.int(),
                                quantize_pair(pair.index_select(-2, remaining), 2, True),
                                bits=2, channel_key=True, layout=policy)
    else:
        channel = policy == "int4_channel"
        end = length // GROUP * GROUP
        initial = quantize_pair(pair[..., :end, :], 4, channel) if end else None
        state = PackedCache(empty, pair[..., end:, :].clone(), end, initial_low=initial,
                            bits=4, channel_key=channel, layout=policy, initial_residual_tokens=length - end)
        state.appended = length - end
        if state.packed_bytes() != budget:
            raise ValueError("INT4 payload disagrees with the reference byte formula")
    if state.packed_bytes() > budget:
        raise ValueError("Packed prefix is above the matched storage budget")
    return state, budget
