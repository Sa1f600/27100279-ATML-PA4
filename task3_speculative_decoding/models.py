"""Frozen Qwen models and FP32 low-rank updates for four attention projections."""

import math

import torch
from torch import nn

from task2_attention_context_memory.utils import log_progress
from .data import REPOS, encode


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(8, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, 8, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        update = nn.functional.linear(nn.functional.linear(x.to(self.a.dtype), self.a), self.b)
        return self.base(x) + (2 * update).to(x.dtype)

    @torch.no_grad()
    def merge(self):
        self.base.weight.copy_(self.base.weight.float() + 2 * (self.b @ self.a))
        return self.base


def install_lora(model):
    targets = {"q_proj", "k_proj", "v_proj", "o_proj"}
    found = 0
    for name, module in list(model.named_modules()):
        parent, _, key = name.rpartition(".")
        if key in targets and isinstance(module, nn.Linear):
            setattr(model.get_submodule(parent), key, LoRA(module))
            found += 1
    if found != 4 * model.config.num_hidden_layers:
        raise ValueError(f"Expected four adapted projections per layer, got {found}")
    return {name: tensor for name, tensor in model.named_parameters() if tensor.requires_grad}


def merge_lora(model):
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRA):
            parent, _, key = name.rpartition(".")
            setattr(model.get_submodule(parent), key, module.merge())
    model.requires_grad_(False)


def tokenizers(revisions, texts):
    from transformers import AutoTokenizer

    teacher, student = [
        AutoTokenizer.from_pretrained(REPOS[key][1], revision=revisions[key])
        for key in ("model_target", "model_draft")
    ]
    if teacher.get_vocab() != student.get_vocab():
        raise ValueError("Teacher and draft vocabulary ID maps differ")
    for text in texts:
        if encode(teacher, text) != encode(student, text):
            raise ValueError(f"Chat template token mismatch on {text[:64]!r}")
    return teacher


def load_model(key, revisions, device):
    from transformers import AutoModelForCausalLM

    repo = REPOS[key][1]
    log_progress(f"Loading {repo} at {revisions[key]} on {device}")
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revisions[key], torch_dtype=torch.float16, attn_implementation="sdpa",
    ).to(device).eval()
    model.requires_grad_(False)
    return model


def stopping_tokens(target, draft, tokenizer):
    vocab_sizes = {target.config.vocab_size, draft.config.vocab_size}
    if len(vocab_sizes) != 1:
        raise ValueError("Teacher and draft output-head sizes are different")
    stop = []
    for model in (target, draft):
        values = model.generation_config.eos_token_id
        stop.append(set(values) if isinstance(values, list) else {values})
    if stop[0] != stop[1] or tokenizer.eos_token_id not in stop[0] or None in stop[0]:
        raise ValueError(f"Teacher/draft EOS mismatch: {stop}")
    return stop[0]
