# FLORA on 12 real robot recordings

**Use four RTX 3090s for this workload.** Four cards finished every
recording. Three cards missed one cube transfer. The engine preserved
the other 22 labels. The incomplete run prevents a savings estimate.

[All 24 predictions](../reports/field-cost-labels.json) ·
[Four-card measurements](../reports/field-cost-stream.json) ·
[Three-card measurements](../reports/field-cost-bounded.json) ·
[Protocol](FLORA_COST.md)

## Work completed

We ran [the same engine revision](https://github.com/sabdulmajid/batch-inference-robotics/tree/0dfd1b7a2b5ae9d775ecc18b292dd77a456407a2)
on all [36 ArmnetBench camera files](../manifests/field-media.json).
Each ACT policy attempt has an overhead view and two wrist views.
The four tasks were cube transfer, towel folding, candle insertion
and opening a lamp door. We count source time once per attempt.

| RTX 3090 configuration | Previous attempts | Additional attempts | Total | Saved captions | Process time | Allocated time | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 · `robot-bounded` | 3/3 | 8/9 | 11/12 | 22/24 | 1,001.97 s | 1,034 s | 0.861667 |
| 4 · `robot-stream` | 3/3 | 9/9 | 12/12 | 24/24 | 1,031.82 s | 1,066 s | 1.184444 |

Each process loaded TempSeg once and Captioner once. Batch size was
one. Both used the same streaming reader, native model revisions,
camera order and allocator settings. The three-card run used bounded
Gated DeltaNet windows and 4 GiB of placement headroom per GPU. The
four-card run used the original calculation and 8 GiB. This compares
two deployment choices. It cannot isolate the effect of windowing.

| Recording group | Source time | Three cards · inputs reached / labels saved | Four cards · inputs reached / labels saved |
|---|---:|---:|---:|
| Three previous attempts | 84.45 s | 13 / 5 | 13 / 5 |
| Nine additional attempts | 363.95 s | 53 / 17 | 54 / 19 |
| Total | 448.40 s | 66 / 22 | 67 / 24 |

All 43 segmentation inputs and 23 caption inputs reached by both runs
matched in order, including the failed request. The runs agreed on all
24 intervals, the 22 jointly saved captions and the processing plans
for all 11 jointly completed recordings. Both matched the [historical
reference](ROBOT_HARDWARE.md) on the three previous attempts.

Agreement does not establish accuracy. The four-card run finished both
intervals for cube transfer 5. The second prediction
says “Touch the printed letter O with the left hand.” Check the source
video before using a prediction as an action label. The export also
preserves overlapping intervals, including 11.5–12.0 s in towel fold 5.

## Four cards and a complete export

The full allocation cost **4 × 1,066 = 4,264 GPU-seconds**. Dividing
by 448.4 / 60 gives **570.56 GPU-seconds per minute of source video**.
This one measurement includes startup, annotation, export, verification,
resume and idle time. It excludes the queue. The shorter process timer
covers the annotation worker from launch through shutdown.

- Model loading took 319.66 s, including 184.15 s of file verification.
  The 67 generation calls took 536.54 s in total.
- Peak PyTorch allocations in GPU order were 19.29, 19.44, 19.44 and
  18.27 GiB. Sampled GPU utilization averaged 23.09%, 7.63%, 8.75%
  and 7.01% over the worker lifetime. Model placement across four
  devices provided memory capacity. Utilization was low.
- A CPU-only process reopened an isolated copy of the run. It restored
  all 24 stages in 1.89 s with zero new model calls or attempts. Original
  checkpoints, annotations and inference logs stayed unchanged.
- Both Captioner loads reported the same 256 unexpected `._extra_state`
  entries. Neither reported missing or mismatched keys. All 96 verified
  FP32 Gated DeltaNet tensors matched the checkpoint after placement.

## Three cards and one memory failure

Three cards finished 409.50 of 448.40 source seconds. They completed
all three towel folds, including a 52.05-second attempt with six captions.
The 38.9-second cube transfer had the largest caption input.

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
Per minute of video offered, that is 415.08 GPU-seconds. It includes
the failed recording in the denominator. The cost of finishing all 12
recordings on three cards remains unknown.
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

## Verify the saved runs on CPU

From a checkout with `python -m pip install -e .`, use a new output file.

```sh
python scripts/field_cost_check.py --export armnet.jsonl
```

The [checker](../scripts/field_cost_check.py) verifies the published
receipts, ordered inputs, camera hashes, intervals, shared labels and
historical controls. It reconstructs the four-card JSONL and checks its
SHA-256 against the original export. Omit `--export` to check without
writing a file. The check uses saved evidence. It does not run FLORA.

To run inference again, use the [full procedure](FLORA_COST.md#reproduce-one-condition)
with `MODE=robot-stream N=4 HEADROOM=8` for the complete configuration.
The three-card procedure can fail. Keep its output directory and use
the CPU recovery commands above. The original study stopped after the
two allocations. No failed recording was replaced or retried.
