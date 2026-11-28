"""Read fixed course selections and materialize exactly their scoring windows."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

HELLASWAG_TASK = {
    "name": "hellaswag", "version": "1.0", "shots": 0,
    "format": "clean(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()) + ' ' + clean(ending)",
    "normalization": "Python len(clean(ending)), excluding the separator",
    "reference": "https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/hellaswag",
}


@dataclass(frozen=True)
class TokenWindow:
    id: str
    tokens: list[int]


@dataclass(frozen=True)
class ChoiceExample:
    id: str
    context: str
    choices: list[str]
    label: int
    sequences: list[list[int]]
    context_length: int


def read_records(path, key=None):
    if path.suffix == ".jsonl":
        value = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        value = json.loads(path.read_text())
    if key is not None:
        value = value[key]
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a list or a manifest records_key")
    return value


def token_ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_lookup(source, root):
    """An ordered local dataset or pinned Hugging Face split for index manifests."""
    if "jsonl" in source:
        path = root / source["jsonl"]
        rows = read_records(path)
        if source.get("id_field"):
            id_field = source["id_field"]
            indexed = {str(row[id_field]): row for row in rows}
            if len(indexed) != len(rows):
                raise ValueError(f"{path}: duplicate {id_field}")
        else:
            indexed = rows
        return indexed, {"local": str(path), "sha256": sha256(path)}

    from datasets import load_dataset, load_from_disk

    if "disk" in source:
        path = root / source["disk"]
        dataset = load_from_disk(str(path))
        if source.get("split"):
            dataset = dataset[source["split"]]
    else:
        settings = dict(source["hf"])
        if not settings.get("revision") or not settings.get("split"):
            raise ValueError("Pin the Hugging Face dataset revision and split in the source config")
        dataset = load_dataset(**settings)
    return dataset, {"source": source, "dataset_fingerprint": dataset._fingerprint}


def manifest_rows(root, section):
    path = root / section["manifest"]
    records = read_records(path, section.get("records_key"))
    source, provenance = dataset_lookup(section["source"], root) if "source" in section else (None, None)
    return records, source, {"manifest": str(path), "sha256": sha256(path), "dataset": provenance}


def source_row(dataset, identifier):
    if dataset is None:
        raise ValueError("Manifest references dataset rows. Configure its source or supply materialized records.")
    if isinstance(dataset, dict):
        return dataset[str(identifier)]
    index = int(identifier)
    if index < 0:
        raise ValueError(f"Negative dataset row {index}")
    return dataset[index]


def load_windows(tokenizer, root, section, expected_sequences=None, expected_scored=None):
    rows, dataset, provenance = manifest_rows(root, section)
    fields = section.get("fields", {})
    vocab_size = len(tokenizer)

    def field(row, name, default=None):
        key = fields.get(name, name)
        return row.get(key, default) if isinstance(row, dict) else default

    windows = []
    document_intervals = {}
    documents = {}
    ids = set()
    for row in rows:
        doc_id = field(row, "doc_id")
        if doc_id is None:
            raise ValueError("Every window needs its source document ID to verify disjointness")
        start = int(field(row, "start", 0))
        length = field(row, "length")
        scored = field(row, "scored_tokens")
        if scored is not None:
            if length is not None and int(length) != int(scored) + 1:
                raise ValueError("length must equal scored_tokens plus one context token")
            length = int(scored) + 1
        end = field(row, "end")
        if end is not None:
            if length is not None and int(end) - start != int(length):
                raise ValueError("Inconsistent window end and length")
            length = int(end) - start
        window_id = field(row, "id")
        if window_id is None and doc_id is not None:
            window_id = f"{doc_id}:{start}"
        if window_id is None or str(window_id) in ids or start < 0:
            raise ValueError(f"Missing/duplicate window ID or invalid offset: {row}")
        window_id = str(window_id)
        ids.add(window_id)
        tokens = field(row, "input_ids")
        if tokens is None:
            text = field(row, "text")
            if text is not None:
                document = token_ids(tokenizer, text)
            else:
                key = doc_id
                if not isinstance(key, (str, int)):
                    raise ValueError(f"Missing document reference in window {window_id}")
                if key not in documents:
                    text_column = section.get("text_column", "text")
                    documents[key] = token_ids(tokenizer, source_row(dataset, key)[text_column])
                document = documents[key]
            tokens = document[start:] if length is None else document[start:start + int(length)]
        if length is not None and len(tokens) != int(length):
            raise ValueError(f"Requested token range exceeds available tokens for {window_id}")
        if not isinstance(tokens, list) or not all(type(token) is int and 0 <= token < vocab_size for token in tokens):
            raise ValueError(f"Invalid token IDs for {window_id}")
        if not 2 <= len(tokens) <= 512 or (expected_sequences is not None and len(tokens) != 512):
            raise ValueError(f"Invalid window length for {window_id}: {len(tokens)}")
        document_intervals.setdefault(str(doc_id), []).append((start, start + len(tokens)))
        windows.append(TokenWindow(window_id, tokens))

    for intervals in document_intervals.values():
        ordered = sorted(intervals)
        if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
            raise ValueError("Manifest contains overlapping token windows")
    if expected_sequences is not None and len(windows) != expected_sequences:
        raise ValueError(f"Expected {expected_sequences} sequences, found {len(windows)}")
    total = sum(len(window.tokens) - 1 for window in windows)
    if expected_scored is not None and total != expected_scored:
        raise ValueError(f"Expected exactly {expected_scored} scored tokens, found {total}")
    if not windows:
        raise ValueError("Window manifest is empty")
    provenance["window_ids"] = [window.id for window in windows]
    provenance["tokens_sha256"] = hashlib.sha256(
        json.dumps([window.tokens for window in windows], separators=(",", ":")).encode()
    ).hexdigest()
    provenance["document_intervals"] = document_intervals
    return windows, provenance


def hellaswag_clean(text):
    """Apply the v1.0 WikiHow artifact cleanup used by the reference task."""
    without_title = text.strip().replace(" [title]", ". ")
    without_brackets = re.sub(r"\[.*?\]", "", without_title)
    return without_brackets.replace("  ", " ")


def load_hellaswag(tokenizer, root, section, expected=2000):
    rows, dataset, provenance = manifest_rows(root, section)
    key = section.get("id_field", "id")
    examples = []
    for row in rows:
        identifier = row[key] if isinstance(row, dict) else row
        doc = row if isinstance(row, dict) and "endings" in row else source_row(dataset, identifier)
        context = hellaswag_clean(f"{doc['activity_label']}: {doc['ctx_a']} {doc['ctx_b'].capitalize()}")
        choices = [hellaswag_clean(ending) for ending in doc["endings"]]
        label = int(doc["label"])
        # Tokenize across the boundary, retaining the reference task's separator.
        prefix = token_ids(tokenizer, context.rstrip())
        sequences = [token_ids(tokenizer, f"{context} {choice}") for choice in choices]
        if len(choices) != 4 or not all(choices) or not 0 <= label < 4:
            raise ValueError(f"Invalid HellaSwag row: {identifier}")
        if not prefix or any(len(seq) <= len(prefix) or seq[:len(prefix)] != prefix for seq in sequences):
            raise ValueError(f"Context/continuation tokenization boundary changed for {identifier}")
        examples.append(ChoiceExample(str(identifier), context, choices, label, sequences, len(prefix)))
    identifiers = [example.id for example in examples]
    if not examples or len(identifiers) != len(set(identifiers)):
        raise ValueError("HellaSwag manifest is empty or contains duplicate IDs")
    if expected is not None and len(examples) != expected:
        raise ValueError(f"Expected {expected} fixed HellaSwag IDs, found {len(examples)}")
    provenance["ids"] = identifiers
    provenance["task"] = HELLASWAG_TASK
    return examples, provenance
