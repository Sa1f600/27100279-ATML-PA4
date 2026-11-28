# ATML PA4

| Directory | Purpose |
| --- | --- |
| `task1_model_compression/` | Pruning, quantization, and layer-wise allocation |
| `task2_attention_context_memory/` | Attention benchmarks, synthetic recall, and KV-cache compression |
| `task3_speculative_decoding/` | Draft-model distillation and speculative sampling |
| `configs/` | Experiment configurations |
| `common/` | Utilities shared by multiple tasks |
| `data/` | Dataset selection IDs and small supplied subsets |
| `checkpoints/` | Local model weights and training checkpoints |
| `results/` | Machine-readable experiment results |
| `report/figures/` | Figures produced from experiment results |

## Environment

The cache-editing dependency pins are in `requirements.txt`. Use the course
environment lock for the rest of the environment.

## Reproduction

Task 1 reproduction commands are below.

## Task 1

From the course `atml-pa4-datasets` checkout, run `python scripts/setup_data.py --public`.
Point the runner at its official selections using `configs/task1.json`.
The filenames in that config describe the input adapter. They can be changed to
the filenames exported by the course checkout. Preserve the original selection
order, IDs, document boundaries, and token offsets.

```bash
python -m task1_model_compression.run --data-root data/task1 --device cuda
python -m task1_model_compression.analyze
```

Use `--model-revision COMMIT_SHA` to repeat a particular Qwen checkpoint.
If omitted, the runner resolves and records the actual commit behind `main`
before loading the tokenizer or model. Use the course environment with PyTorch,
Transformers, NumPy, SciPy with `scipy.optimize.milp`, Hugging Face Datasets
(for dataset sources), and Matplotlib. `--conditions fp16 p1_50` runs a subset.
Rerunning with the same data, settings and code skips completed conditions.
Run the small CPU checks with `python -m unittest task1_model_compression.test_task1`.

### Course input adapter

Each manifest accepts an ordered JSONL file or JSON array. Set `records_key`
for a JSON object containing the array. Paths are relative to `--data-root`.

- C4 calibration and development, WikiText-2 test, and C4 validation use
  window records with `doc_id` and zero-based `start`. Supply `id` or use the
  derived `doc_id:start` ID. Supply the fixed window's `input_ids`, or provide
  source-document `text` and the token `length` (alternatively `end` exclusive
  or `scored_tokens`). Inline `text` denotes the whole source document. Inline
  `input_ids` denotes just the window. For source lookup, configure `source`
  and omit inline tokens and text. Use `fields` to map logical window
  keys to course field names.
- HellaSwag accepts the ordered list of 2,000 IDs with a configured dataset
  `source`, or materialized rows containing `id`, `activity_label`,
  `ctx_a`, `ctx_b`, `endings`, and `label`. Set `id_field` for a different
  ID column. The smaller paired subset uses the first 512 IDs.
- Supported dataset sources are `{"jsonl": "rows.jsonl", "id_field": "id"}`
  for a local row table, `{"disk": "snapshot", "split": "validation"}`
  for a saved Hugging Face dataset, or `{"hf": {"path": "DATASET",
  "split": "validation", "revision": "COMMIT_SHA"}}`. For local row tables
  without `id_field` and for Hugging Face sources, identifiers are row indices.
  Set `text_column` when the source document field has a different name.

### Task 1 implementation

- P3 ranks projections by the fraction of diagonal output energy removed by
  50% Wanda pruning. The fixed rank rule spans 30 percentage points before
  clipping to 10–85%. The allocator shifts these rates and rounds the exact
  integer zero counts to match uniform pruning. No development hyperparameter
  sweep is used. The development metrics are saved for diagnosis.
- Wanda norms and AWQ channel means use all 65,536 calibration tokens. Local
  reconstruction losses use the same four fixed token positions per sequence.
  The AWQ-style search uses exponents 0, .25, .50, .75, and 1 on mean absolute
  activations, selects the lowest relative projection-output MSE, and applies
  the same quantizer as Q1. The down projection's inverse scaling is folded
  into up-projection group scales. Independent per-channel scales elsewhere
  are stored as FP16 arrays and applied as divisors. The runner checks the
  unrounded transformations on calibration activations.
- The quantizer uses groups of 128 input columns per output row, zero padding
  in the last group, a representable range that includes zero, FP16 group
  scales, unsigned 8-bit zero-points, and ties-to-even rounding. The packed
  estimate uses one contiguous LSB-first fixed-width code stream per group
  (byte aligned), two scale bytes and one zero-point byte per group, a
  16-byte projection header (four uint32 fields for rows, columns, group size,
  and bit width plus compensation flag), and two bytes per explicit channel
  scale. Model parameter shapes/order outside the compressed projections are
  implicit in the fixed checkpoint architecture. Q3 minimizes the sum of
  isolated AWQ relative MSEs at 2/3/4/8 bits under each Q2 byte budget.
- The unstructured estimate uses a byte-aligned bitmask per projection plus
  two bytes per nonzero. The 2:4 estimate substitutes a three-bit code per
  group of four for the mask. Resource timing uses dense FP16 execution with
  restored, masked, or reconstructed weights. All repetitions use the same
  forced token sequence, warmups, CUDA synchronization and KV caching.
- Results include per-window NLL, per-example HellaSwag scores, allocation and
  calibration diagnostics, and raw timing repetitions. Analysis produces a
  summary CSV, paired 95% bootstrap intervals, matched qualitative cases,
  and figures under `report/figures/task1/`.

Method and formatting references are [Wanda](https://arxiv.org/abs/2306.11695),
[AWQ](https://arxiv.org/abs/2306.00978), and the
[lm-evaluation-harness HellaSwag task v1.0](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/hellaswag).
The HellaSwag prompt cleanup and character-length normalization follow that
task. The AWQ code implements projection-level scale search and compensation
with dense reconstructed weights.
