# Can FLORA caption three camera views on three 24 GiB GPUs?

A lab with three GPUs could run the full model if the temporary tensors fit.
The existing [four-card run](ROBOT_HARDWARE.md) provides a reference.
The [three-card run](../reports/field-hardware.json) loaded all weights.
It failed on the first caption for a real ArmnetBench cube transfer.
It requested 270 MiB with 251.94 MiB free on device 1.

## Proposed change

FLORA's Captioner uses Qwen3.5. The pinned [PyTorch implementation](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L234-L313)
of Gated DeltaNet (GDN) processes 64 tokens at a time but first creates
many full-length FP32 arrays. A token is one unit of model input.
The failed request had 11,426 tokens. Padding to 11,456 and multiplying
by 48 heads, 128 values and 4 bytes gives 268.5 MiB for one such array.
This is consistent with the allocation failure. The old log has no stack
trace to identify which allocation failed.

The experimental `robot-bounded` condition runs the same PyTorch rule on
2,048 tokens at a time. Each window contains 32 complete groups. Only
the last group can need padding. The FP32 recurrent state passes to the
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
3. GPU validation requires a revised submission budget. Use three
   same-node RTX 3090s, batch one and 4 GiB placement headroom. Run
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

No changes to the original policy study, selection rules or benchmark
results are part of this experiment.
