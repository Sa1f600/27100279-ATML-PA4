# Task 3 · Distillation and speculative decoding

Run from the repository root. Set `COURSE` to your checkout of the [course data repository](https://github.com/AbDu11aHHH/atml-pa4-datasets). Install the project requirements and use a CUDA runtime with PyTorch, SciPy, and Matplotlib.

## Smoke test

```bash
python -u -m task3_speculative_decoding.run markov --smoke
python -u -m task3_speculative_decoding.run validate --course "$COURSE" --smoke
python -u -m task3_speculative_decoding.run pool --course "$COURSE" --smoke
python -u -m task3_speculative_decoding.run train --course "$COURSE" --method off --seed 6304 --smoke
python -u -m task3_speculative_decoding.run merge --course "$COURSE" --draft off_6304 --smoke
```

The smoke test uses separate output and checkpoint folders. To exercise the smoke versions of the training and evaluation stages end to end, run the full sequence below with `--smoke` on each command, including the analyzer.

## Full run

```bash
python -u -m task3_speculative_decoding.run validate --course "$COURSE"
python -u -m task3_speculative_decoding.run baseline --course "$COURSE"
python -u -m task3_speculative_decoding.run pool --course "$COURSE"
python -u -m task3_speculative_decoding.run train --course "$COURSE"
python -u -m task3_speculative_decoding.run merge --course "$COURSE"
python -u -m task3_speculative_decoding.run banks --course "$COURSE"
python -u -m task3_speculative_decoding.run alignment --course "$COURSE"
python -u -m task3_speculative_decoding.run benchmark --course "$COURSE"
python -u -m task3_speculative_decoding.run quality --course "$COURSE"
python -u -m task3_speculative_decoding.analyze
```

If the course's generated teacher/original-draft prefix file is present, `banks` imports it. Otherwise it generates those banks using the course seed, 192-token cap, and position-selection protocol with the project's target-only sampler. Trained-student banks use the unmerged adapter that produced each rollout. Timing uses the merged drafts, with a small paired unmerged-overhead diagnostic. The course extraction labels distinguish template variants by split. Numeric families recur across splits because they describe the field being extracted.

Training saves a resumable checkpoint every five presentations. You can run individual training cells with `--method off|on --seed 6304|6305`. The `alignment`, `benchmark`, and `quality` stages accept `--draft original|off_6304|off_6305|on_6304|on_6305`. Keep `results/task3` and `checkpoints/task3` when continuing in a new session. Evaluation stages skip saved prompt results.

Task 3 uses the same 40,000 teacher-scored token quota for each run. The teacher pool is shared across both off-policy seeds. The amortization table charges its full preparation cost to each separately deployable off-policy checkpoint. The speed runs report synchronized phase timings, including draft catch-up and rollback. A pending token is fed in the next target verification call, so steady verification often handles `gamma+1` input positions. The cost table reports isolated costs for both verification widths.

Results and CSVs are under `results/task3`, merged weights and adapters are under `checkpoints/task3`, and figures are under `report/figures/task3`.
