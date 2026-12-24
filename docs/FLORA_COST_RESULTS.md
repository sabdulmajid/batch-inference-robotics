# Can three RTX 3090s finish all 12 recordings?

**Three cards finished 11 of 12 recordings.** A cube transfer ran out
of GPU memory in its first interval. The recording lasted 38.9 seconds.
All three towel folds completed, including a 52.05-second recording with
six captions. The longest video did not produce the largest caption input.

[Inspect the predictions and input hashes](../reports/field-cost-bounded.json)
· [Reproduce the workload](FLORA_COST.md)
· [View the source manifest](../manifests/field-media.json)

## Three cards with bounded windows

We ran [the frozen engine](https://github.com/sabdulmajid/batch-inference-robotics/tree/0dfd1b7a2b5ae9d775ecc18b292dd77a456407a2)
on all 36 camera files in one process. Each recording includes an overhead
view and both wrists. TempSeg found 24 intervals across four tasks. The
Captioner saved 22 labels. The two remaining intervals have null labels.

| ArmnetBench ACT recordings | Complete | Source seconds completed / offered | Captions saved / planned |
|---|---:|---:|---:|
| Three previous recordings | 3/3 | 84.45 / 84.45 | 5/5 |
| Nine additional recordings | 8/9 | 325.05 / 363.95 | 17/19 |
| Total | 11/12 | 409.50 / 448.40 | 22/24 |

The three previous recordings matched the [four-card reference](ROBOT_HARDWARE.md)
on all 13 ordered model inputs, five captions, intervals and processing
plans. This measures agreement. The model can still misidentify objects.

For cube transfer 5, the first interval (0–4.5 s) reached 12,582 input
tokens. GPU 0 had 97.94 MiB free when an operation requested 124 MiB.
All 48 bounded layers recorded seven windows each for this request.
The logs do not identify the failing operation. The longest completed
caption request had 11,554 input tokens. These observations do not define
a safe input limit. The worker skipped the second interval (4.5–38.9 s)
of that recording and continued with the next recording.

The log has 66 generation starts. The report counts 43 completed
segmentation calls and 22 completed caption calls in `generation_calls`
and `generation_s`. Both process time and allocation time include the
failed request.

Peak PyTorch allocations were 23.09, 22.60 and 22.69 GiB. The process
took 1,001.97 s. The full failed allocation used **3 × 1,034 s = 3,102
GPU-seconds** (0.861667 GPU-hours). This includes startup and shutdown.
The failure stopped the scheduled export and resume checks. The
[protocol](FLORA_COST.md) rules out a savings estimate and reverse-order
repeats when a run is incomplete.

## Recover completed annotations on CPU

After the failed process exited, we ran these commands against the saved
directory. Set `D` to the output directory from the protocol. Choose a
fresh filename for each export.

```sh
bir status --run-dir "$D/robot-bounded"
bir export --run-dir "$D/robot-bounded" --output "$D/recovered.jsonl"
```

This separate CPU export recovered the 22 saved labels without loading
a model. Both intervals from the failed stage carry `inference_status`
of `failed`. Only one reached generation. Use `episode_id` and
`interval_index` to identify each row. Check the status before using a
caption. The [report](../reports/field-cost-bounded.json) lists each
interval as `[start_s, end_s, generated_caption]` in source time.
Overlaps and repeated predictions are preserved.

To check coverage, the published label hashes and the historical controls
without a GPU, install the test dependencies and run
`python -m pytest -q tests/test_field_cost_results.py`.
