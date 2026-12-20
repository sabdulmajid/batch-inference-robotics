# Physical robot hardware validation

## Reader and input checks

- On an RTX 3090, LeRobot 0.7.1 and PyTorch 2.11.0+cu128 loaded
  [8,184 YAM rows](../reports/field-cuda-loader.json) into eight CUDA
  batches. All values matched independent CPU reads. All 14 per-channel
  action ranges matched. The 3.682 s verification loop includes transfers
  back to the CPU. It does not measure training speed.
- On Linux x86-64 the first check against the Mac reference failed on
  cube transfer 3. We retained that failure. The same-host test decoded
  the source using both the pinned native camera path and the streamed
  predictor. All 43 windows and 2,752 ordered images matched within each
  platform. No full-recording image digest matched between platforms.
  PyAV was 16.0.1 on both. The specific cause is unresolved. Compare the
  [Linux](../reports/field-stream-linux.json) and
  [Mac](../reports/field-stream-check.json) digests.

## Scope and decision rules

Use the v0.5.0 inference code. Keep the original FLORA source, model revisions,
precision, frame sampling, camera order, prompts and decoding settings. Use one
request at a time. Do not train or score a policy.

1. Recheck the [CPU inputs](FIELD_MEDIA.md) and the [YAM selection](FIELD_DATA.md)
   on the target system. Use the same LeRobot 0.7.1 reader with CUDA tensors.
   Require every value in all seven columns of 8,184 rows in episodes 36 and 52
   to match the CPU source. Check channel minima and maxima on the GPU.
2. Run the framework check on all three RTX 3090s. The full Captioner requires
   at least three 24 GiB devices. Run the first pinned ArmnetBench cube transfer
   recording, ACT attempt 3, through the new three-camera path. Require native
   TempSeg and Captioner, all parameters and nonempty buffers on CUDA, valid
   intervals, exported text and an isolated resume with zero fresh attempts.
3. If measured time permits, run a fresh matched comparison of the released
   decoded-frame cache (`optimized`) and the streaming adapter (`robot-stream`).
   Fix the ordered sample before the pilot. Use cube transfer 3, lamp door 3
   and candle insertion 4, in that order. Take the longest prefix that fits
   the remaining allocation budget with 25% time margin. Estimate each run by
   charging the entire pilot cost per recording. Do not choose by output.
   Compare actual model inputs, intervals, text and placement. If a stage
   fails, retain its denominator. Do not substitute a successful episode.

Time each fresh command separately, including initialization, source checks,
decoding, inference and serialization. Report GPU capacity cost as elapsed
seconds times allocated devices. Count the entire scheduler allocation,
including validation overhead, toward the project limit. Keep reader
verification and resume outside the annotation timings. Report the observed
ratio only for complete matched work. One order cannot isolate file-cache
effects. No minimum speedup is presumed. These checks establish execution
and agreement. They cannot establish annotation quality or policy success.

## Budget

Carry forward 18.563889 GPU-hours and 16 submissions. Reserve up to three
additional submissions for hardware validation only, with one active job.
Keep the 24 GPU-hour total. Protect 1.5 GPU-hours and one submission for
the fresh reproduction until the pilot establishes its cost. End after
verification. No new paid compute or external inference.

## Reproduce the hardware checks

Start from the repository root. The [CPU walkthrough](../README.md#end-to-end-demo)
provides the pinned YAM data and selection. Use the
[separate reader environment](FIELD_DATA.md#check-the-selection-on-cuda) to
run the CUDA check. Use the [media setup](FIELD_MEDIA.md#reproduce-from-the-repository-root)
for the 36 original ArmnetBench files. In each command below, set
`FLORA_SOURCE` to the clean pinned NVIDIA source directory.

For the exact GPU reader setup, use the native Linux Python 3.12.12
environment with PyTorch 2.11.0+cu128. Install the additional numeric
reader dependencies on CPU in a **separate** directory. This reuses
the existing CUDA libraries. Only the reader process sees the extra
packages. Use the following commands with the YAM data from the CPU
walkthrough. Run the second command only on allocated GPU hardware.

```sh
uv pip install --python "$(command -v python)" --target .local/numeric-reader \
  --only-binary :all: --no-deps -r configs/field-reader-overlay.txt
PYTHONPATH="src:.local/numeric-reader" python scripts/field_loader.py \
  --dataset .local/field/yam --selection .local/rollout-demo/curated/selection.json \
  --device cuda --batch-size 1024
```

Run the camera checks on CPU where you will mount the recordings. The manifest contains
local paths. The original Mac digest check remains the default. The
`--local-reference` option replays the native decoder on this host, checks
every streamed image against it, and counts how many recordings match
the published Mac digests. The mode never changes a pixel or relaxes an
equality test within the host.

```sh
python scripts/field_stream_check.py --source "$FLORA_SOURCE" --local-reference \
  --output .local/stream-linux.json --manifest .local/pilot.jsonl
bir inspect --source "$FLORA_SOURCE" --manifest .local/pilot.jsonl
```

For the GPU commands use the [native setup](QUICKSTART.md#prepare-the-native-environment-and-hardware)
in an authorized three-card allocation. Keep the native dependencies
separate from LeRobot. The measurement wrapper starts a new process
that calls `bir annotate`, records memory peaks, then exits. All run
directories and output files must be new. These commands do not request
hardware or download model files.

```sh
export PYTHONPATH="$PWD/src"
D=.local/pilot
mkdir "$D"
python scripts/framework_smoke.py --output "$D/framework.json"
python scripts/field_gpu_run.py --manifest .local/pilot.jsonl --source "$FLORA_SOURCE" \
  --condition robot-stream --run-dir "$D/robot-stream" --output "$D/robot-stream.gpu.json"
bir status --run-dir "$D/robot-stream"
bir export --run-dir "$D/robot-stream" --output "$D/robot-stream.jsonl"
python scripts/verify_workflow_resume.py --python "$(command -v python)" --code-root "$PWD" \
  --source-root "$FLORA_SOURCE" --manifest .local/pilot.jsonl --condition robot-stream \
  --state-dir "$D/robot-stream" --output-dir "$D/resume"
python scripts/field_native_check.py --run-dir "$D/robot-stream" --export "$D/robot-stream.jsonl" \
  --gpu-report "$D/robot-stream.gpu.json" --output "$D/verified.json"
```

Compare `summary.json` with the verified export. Resume runs on a separate
copy with CUDA hidden. The checker rejects missing or reordered inputs,
offloaded parameters, incomplete labels and new attempts on resume.
Keep raw runs private. They contain source paths and operational details.

## Placement revision after the three-card run

Three RTX 3090s loaded the Captioner but failed during generation on
the first 11,426-token input. Device 1 needed another 270 MiB with only
251.94 MiB free. The parent allocation lasted 415 seconds and consumed
0.345833 GPU-hours. The failed trial stays in the resource totals.
The CUDA reader had already passed. Reuse that receipt.

Use the same source files and algorithm on **four** same-node RTX 3090s.
Set the per-device Captioner headroom to 8 GiB instead of 4 GiB. Keep
the precision, full temporal evidence and generation settings unchanged.
This is a new placement configuration. Both sides of any comparison will
use it. Recompute the maximum paired sample with four devices and the
complete four-card pilot allocation. Use the same ordered prefix and
25% time allowance above. Reserve one submission for this comparison.
