# Can FLORA caption three camera views on three 24 GiB GPUs?

**Yes, for one real cube transfer.** The [original three-card run](../reports/field-hardware.json)
loaded all weights but failed during the first caption. It requested
270 MiB with 251.94 MiB free on device 1. The new run processed the same
three camera views and completed both captions.

## Three-card pilot

The [pilot report](../reports/field-gdn-pilot.json) covers one 40.65 s
[ArmnetBench recording](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu).
The [frozen engine](https://github.com/sabdulmajid/batch-inference-robotics/tree/d6c4eae)
ran both models in stages on three RTX 3090s. All parameters and nonempty
buffers stayed on GPUs during inference. The four segmentation inputs,
two caption inputs, frame plans, intervals and generated text matched
the [four-card reference](ROBOT_HARDWARE.md). Each of the 48 Gated
DeltaNet layers processed 22,903 input tokens in 12 windows.

| Measurement | Result |
|---|---|
| Peak allocated tensor memory on GPUs 0, 1 and 2 | 22.84, 22.17 and 22.69 GiB |
| Peak memory reserved by PyTorch | 23.19, 22.62 and 22.69 GiB |
| Fresh annotation process through exit | 286.39 s, including 204.67 s loading and 56.895 s generating |
| Isolated CPU resume | 1.14 s, two stages restored, zero model calls or new attempts |
| Entire allocation including checks | 301 s on three GPUs, 0.250833 GPU-hours |

GPU 0 exposed 23.56 GiB. The small margin matters for longer recordings.
The pilot used bounded windows and requested expandable CUDA segments.
The three-recording comparison gives the original and bounded versions
the same allocation setting. Until that comparison
finishes, we cannot attribute the fit to windowing or claim a speedup.

## How the new mode works

FLORA's Captioner uses Qwen3.5. The pinned [PyTorch implementation](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L234-L313)
of Gated DeltaNet (GDN) processes 64 tokens at a time but first creates
many full-length FP32 arrays. A token is one unit of model input.
The failed request had 11,426 tokens. Padding to 11,456 and multiplying
by 48 heads, 128 values and 4 bytes gives 268.5 MiB for one such array.
This is consistent with the allocation failure. The old log has no stack
trace to identify which allocation failed.

The experimental `robot-bounded` condition runs the same PyTorch rule on
at most 2,048 tokens at a time. A window has up to 32 groups. If
the last window would have fewer than 64 tokens, the preceding window
gives it one full group. Only the last group can need padding. The FP32 recurrent state passes to the
next window. One padded FP32 array now needs at most 48 MiB at batch
size one. This bound excludes weights, the full inputs and output,
convolution, cache and the rest of the model.

The [adapter](../src/bir/bounded_gdn.py) checks all 48 layers before
installation. It leaves the single-token decoder, vision encoder, TempSeg,
preprocessing, model placement, weights and generation options alone.
It requires Transformers 5.8.1 and the stock PyTorch rule. A fused
kernel or different architecture fails the check. Numerical agreement
on one device does not guarantee identical results on other devices.

## Fixed validation plan

1. Check the actual PyTorch rule and the final state on CPU. Use isolated
   processes and deterministic BF16 tensors at the failed input shape.
   Record each process's peak resident memory, including imports and
   inputs. Compare the ordered RGB frames in the 12 pinned ACT trials
   for TempSeg and five existing captions from three of those trials.
2. Replay the original first caption on CPU with the verified checkpoint.
   Require its processor tensor digest to match the previous GPU input.
   Run the visual encoder, token embedding, first input normalization and
   first GDN. Compare the rule output, final state and projected output
   byte for byte. Stop before the first feed-forward layer. Preserve any
   input mismatch. This test cannot generate captions.
3. Use three same-node RTX 3090s, batch one and 4 GiB placement
   headroom. Request expandable CUDA segments in all three jobs. Run
   TempSeg and Captioner on the original cube trial first. Verify
   allocation, per-device memory, native inputs and both captions.
   If admitted, compare the stock rule with expandable CUDA segments
   and the bounded rule under the same allocator on the same three
   [preselected recordings](../reports/field-captions.json) in fresh
   processes. Keep failures. Reserve a fresh bounded run and an isolated
   resume before scheduling the comparison. Stop if the pilot fails.
4. Require full CUDA residency, unchanged source clocks, all 13 input
   digests, all five captions, intervals and plans equal to the published
   four-card reference, and per-request evidence from all 48 layers.
   A fresh reproduction must pass the same checks. A resume must perform
   zero new model calls. A one-episode pass is only pilot evidence.
   Measure wall time through process exit and GPU count times that
   duration. Charge the entire allocation separately. Do not infer a
   speedup or cost reduction from historical timings or card count.
   If the simpler stock setup succeeds, report it as an alternative.

The Linux replay checks the first layer independently. Only the GPU
pilot can test complete caption generation. The project allows three
more GPU submissions for this study. The maximum requests are 20 minutes
for the pilot, 30 for the pair and 24 for reproduction. With three cards
these total 3.70 GPU-hours. Prior use was 20.129722 of 24 GPU-hours.
Protect the reproduction slot and 1.20 GPU-hours before the pilot.
The pilot spent 56.895 s generating. For three episodes we counted the
rest of the allocation once and tripled generation time. Adding 25%
and rounding up gave 519 s per run. The 1,038 s estimate for two runs
fits the 30-minute limit. This estimate only determines whether to run.

No changes to the original policy study, selection rules or benchmark
results are part of this experiment.

## CPU evidence

**The real Linux replay failed the byte-for-byte check.** The
[recorded result](../reports/field-gdn-replay.json) used
[revision b752b72](https://github.com/sabdulmajid/batch-inference-robotics/tree/b752b72).
The processor produced the same input digest as the first cube caption
in the GPU pilot. It contained 11,426 tokens, including 10,296 video
tokens. The stock and bounded runs used the same input to the first
Gated DeltaNet layer and separate empty caches.

The rule output, final recurrent state and projected output were finite.
Each had a different hash between the two runs. The report was written
before the program exited with code 1. It records no error magnitudes.
The run used four CPU cores for 2,182 seconds, or 2.424444 core-hours.
It stopped before generating any text. The GPU pilot measured agreement
of inputs, plans and captions. It did not compare internal layer values.

The [follow-up diagnostic](../reports/field-gdn-diagnostic.json) at
[b06643e](https://github.com/sabdulmajid/batch-inference-robotics/tree/b06643e)
reproduced all six output hashes from the first replay. The five inputs
to the rule matched across all runs in the diagnostic. Running the stock
layer twice gave identical results. The bounded version changed 0.33%
of the projected values. The exact check again failed with exit code 1.

| First layer on CPU | Values that changed | Maximum absolute error | Relative L2 error |
|---|---:|---:|---:|
| Rule output (BF16) | 22,201 of 70,201,344 | 0.015625 | 0.00007213 |
| Final state (FP32) | 270,335 of 786,432 | 0.013013 | 0.00025468 |
| Projected output (BF16) | 193,104 of 58,501,120 | 0.125 | 0.00004259 |

Relative L2 error divides the length of the difference vector by the
length of the stock result. Every changed bit pattern also changed
the numerical value. A separate check normalized the query and key
tensors in one pass and in windows. Both first differed at token index
2,856, counting from zero. The rule and projected outputs first differed
there too. This identifies a possible source of the discrepancy. It
does not isolate the cause or measure differences inside the GPU model.
The diagnostic used four CPU cores for 2,635 seconds, or 2.927778 core-hours.

The [operator report](../reports/field-gdn-cpu.json) compares one
cold call per process using generated tensors. The shape was
`[1, 11426, 48, 128]`. The macOS Arm64 process peaked at **2.97 GiB**
for stock and **1.83 GiB** for bounded execution. The BF16 outputs
and FP32 final states matched byte for byte. Peak resident memory
includes imports and input allocation. These numbers describe one CPU
operation. They give no GPU memory or end-to-end speed estimate.

[Linux CI](https://github.com/sabdulmajid/batch-inference-robotics/actions/runs/50709564417)
found a BF16 mismatch on a 2,049-token test. The initial implementation
left one token in the last window. The revised split is 1,984 + 65.
The check still requires exact equality. All five recorded caption
lengths keep the original splits. The real Linux replay used five windows of
2,048 tokens and a final window of 1,186. The short-tail change leaves
these boundaries unchanged.

The [initial Mac run](../reports/field-gdn-cpu-initial.json) measured
3.75 and 1.87 GiB. The variation between runs limits the precision of
these process measurements.

The [Linux](../reports/field-reuse-linux.json) and
[Mac](../reports/field-reuse-macos.json) video checks gave the same reuse
counts. Of 240 frame positions,
13 reused a source index from an earlier request. Only five had matching
normalized RGB pixels. None of 120 consecutive pairs or nine complete
video blocks repeated across requests. The existing TempSeg stream
can reuse more. Of 1,376 pairs, 248 repeated across initial windows.
The check includes padding and ends before visual encoding.

**Run comparisons on the same host.** The cube recording produced
the same frame indices but different images across the
[earlier Linux and Mac decodes](FIELD_MEDIA.md#prepare-a-gpu-annotation-run).
FLORA chooses a common image scale using compressed image size.
For the first caption, the Mac replay selected 0.7 and produced 7,318
tokens. The historical Linux run selected 0.9 and produced 11,426.
The replay guard rejected the Mac result before comparing model outputs.
A matching file hash alone cannot establish equivalent model input.

## Repeat the checks

Use the [field setup](FIELD_MEDIA.md#reproduce-from-the-repository-root)
for the pinned videos and FLORA tree. From the repository root run

```sh
export PYTHONPATH="$PWD/src"
python scripts/field_reuse.py --source third_party/Flora --root .local/field-media/media
```

For the operator check use a separate CPU environment with PyTorch
2.11.0, Transformers 5.8.1, NumPy and PyYAML. The default is a small
test. The full shape needs several GiB of free memory.

```sh
python scripts/benchmark_gdn.py
python scripts/benchmark_gdn.py --full
```

For the real input check use the original [Linux environment and
model cache](REPRODUCTION.md#1-source-and-environment). Use the pinned
media on that machine. The script verifies the full 102 GiB checkpoint
before it loads the selected tensors. Use an authorized CPU allocation.

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
python scripts/field_gdn_replay.py --source "$FLORA_SOURCE" \
  --root .local/field-media/media --checkpoint "$FLORA_MODEL_CACHE/captioner" \
  --output .local/gdn-first-layer.json
```

The script writes the report before exiting nonzero on a mismatch.
To quantify the differences, add `--diagnose` and select a fresh output
path. Use the same host, thread count and checkpoint. Compare the input
and stock hashes across reports before relating their measurements.

## GPU validation procedure

Use the full source checkout and the
[native environment](QUICKSTART.md#prepare-the-native-environment-and-hardware).
Use a fresh directory for each run. A change to any engine source file
or the condition invalidates the resume contract. Old runs can still
be inspected and exported. Resume them with their original engine.

For the one-recording pilot use three RTX 3090s in one authorized SLURM
allocation. The wrappers measure inference and do not submit jobs.

```sh
set -eu
export PYTHONPATH="$PWD/src"
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
export PYTORCH_ALLOC_CONF=expandable_segments:True
D=.local/gdn-pilot
mkdir "$D"
python scripts/field_sample.py --count 1 --output "$D/inputs.jsonl"
python scripts/framework_smoke.py --output "$D/framework.json"
python scripts/field_gpu_run.py --condition robot-bounded --source "$FLORA_SOURCE" \
  --manifest "$D/inputs.jsonl" --gpus 3 --captioner-headroom-gib 4 \
  --run-dir "$D/run" --output "$D/gpu.json"
bir status --run-dir "$D/run"
bir export --run-dir "$D/run" --output "$D/labels.jsonl"
python scripts/field_native_check.py --bounded --run-dir "$D/run" \
  --export "$D/labels.jsonl" --gpu-report "$D/gpu.json" --output "$D/check.json"
python scripts/verify_workflow_resume.py --python "$(command -v python)" --code-root "$PWD" \
  --source-root "$FLORA_SOURCE" --manifest "$D/inputs.jsonl" --condition robot-bounded \
  --captioner-headroom-gib 4 --state-dir "$D/run" --output-dir "$D/resume"
```

For the fresh comparison use `--count 3`. Unset
`PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_NO_CUDA_MEMORY_CACHING`.
Set `PYTORCH_ALLOC_CONF=expandable_segments:True` for both processes.
Record warnings if CUDA rejects this request. A matching setting is
evidence of the request only. Run `robot-stream` then `robot-bounded`
in separate processes. Save separate GPU reports and label exports.
Give the bounded checker the additional `--stock-dir`, `--stock-export`
and `--stock-gpu-report` arguments. An incomplete stock run precludes
a timing comparison. Retain its failure and allocation time.

The hardware checker requires all model inputs, intervals, captions and
plans to match the historical reference. It checks cumulative window counts
per request and per layer. The three-episode sample requires 54,068 tokens
and 29 windows per layer. Only `comparison.full_sample_pass` covers all
three episodes with device measurements. Check scheduler completion
and the separate resume receipt before claiming a reproduction.
