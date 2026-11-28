"""Frozen course prompt selections, upstream revisions, and prefix positions."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from task2_attention_context_memory.utils import log_progress, read_jsonl, save

REPOS = {
    "gsm8k": ("dataset", "openai/gsm8k"),
    "model_target": ("model", "Qwen/Qwen2.5-1.5B-Instruct"),
    "model_draft": ("model", "Qwen/Qwen2.5-0.5B-Instruct"),
}
CAP = {"math": 192, "short": 32}
SEEDS = (6304, 6305)
DRAFTS = ("original", "off_6304", "off_6305", "on_6304", "on_6305")


@dataclass(frozen=True)
class Prompt:
    id: str
    text: str
    answer: str
    workload: str
    family: int | None = None

    @property
    def domain(self):
        return "math" if self.workload == "math" else "short"


def lock_revisions(course, output):
    from huggingface_hub import HfApi

    local = output / "revisions.json"
    staff = course / "data/local_source_revisions.json"
    revisions = json.loads(staff.read_text())["revisions"] if staff.exists() else {}
    if local.exists():
        recorded = json.loads(local.read_text())
        if any(revisions.get(key, value) != value for key, value in recorded.items()):
            raise ValueError("Task 3 and course revision locks disagree")
        return recorded
    api = HfApi()
    result = {}
    for key, (kind, repo) in REPOS.items():
        log_progress(f"Resolving {repo}")
        result[key] = revisions.get(key) or api.repo_info(repo, repo_type=kind).sha
        if len(result[key]) != 40:
            raise ValueError(f"Expected immutable revision for {repo}")
    save(local, result)
    return result


def prompts(course, revisions, split):
    root = course / "data"
    manifest = read_jsonl(root / f"public_manifests/gsm8k_{split}_ids.jsonl")
    expected = 500 if split == "train" else 60
    if [row["order"] for row in manifest] != list(range(expected)):
        raise ValueError(f"Unexpected GSM8K {split} manifest ordering")
    indices = [row["row_index"] for row in manifest]
    if len(set(indices)) != expected:
        raise ValueError(f"Duplicate GSM8K {split} rows")
    locked = root / f"public_locked/gsm8k_{split}_locked.jsonl.gz"
    if locked.exists() and (root / "local_source_revisions.json").exists():
        rows = read_jsonl(locked)
        if [(r["order"], r["source_row_index"]) for r in rows] != list(enumerate(indices)):
            raise ValueError(f"Materialized GSM8K {split} rows disagree with manifest")
        examples = [r["example"] for r in rows]
    else:
        from datasets import load_dataset

        log_progress(f"Loading locked GSM8K {split} revision {revisions['gsm8k']}")
        ds = load_dataset(REPOS["gsm8k"][1], "main", split=split, revision=revisions["gsm8k"])
        examples = [ds[index] for index in indices]

    label = "GSM8K" if split == "test" else "GSM8K-train"
    math = [Prompt(f"{label}-{order:04d}", row["question"], row["answer"], "math")
            for order, row in enumerate(examples)]
    short_rows = read_jsonl(root / f"short_form/short_{split}.jsonl")
    allowed = {"train": {"train": 300}, "test": {"familiar": 30, "shifted": 30}}[split]
    if len(short_rows) != sum(allowed.values()) or any(
        sum(row["split"] == name for row in short_rows) != n for name, n in allowed.items()
    ):
        raise ValueError(f"Unexpected short-form {split} split counts")
    if len({row["id"] for row in short_rows}) != len(short_rows):
        raise ValueError("Duplicate short-form IDs")
    result = [Prompt(row["id"], row["input"], str(row["answer"]), row["split"], row["family"])
              for row in short_rows]
    if split == "test":
        train = read_jsonl(root / "short_form/short_train.jsonl")
        if {r["input"] for r in train} & {p.text for p in result}:
            raise ValueError("Short-form train and test prompts overlap")
    return math + result


def scheduled(rows, domain, seed):
    order = [row for row in rows if row.domain == domain]
    random.Random(f"PA4-train:{seed}:{domain}").shuffle(order)
    return order


def encode(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=True, add_generation_prompt=True)


def prefix_positions(length, prompt_id, bank):
    rng = random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}")
    for lo, hi, maximum in ((1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)):
        choices = list(range(lo, min(hi, length) + 1))
        yield from sorted(rng.sample(choices, min(maximum, len(choices))))


def file_key(prompt_id):
    if Path(prompt_id).name != prompt_id or prompt_id.startswith("."):
        raise ValueError(f"Invalid prompt ID {prompt_id!r}")
    return prompt_id
