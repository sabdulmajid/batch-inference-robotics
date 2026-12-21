# Three-camera FLORA hardware validation

This report covers the original four-GPU implementation. The
[three-GPU study](FLORA_MEMORY.md) uses these same recordings and labels.

[Play the recordings](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu) · [Predictions](../reports/field-captions.json) · [Dataset labels](../reports/field-outcomes.json) · [Measurements](../reports/field-hardware.json)

## What to check in the video

Choose **Cube transfer · ACT 3**. The task is to move a cube between the
two arms and drop it in the basket. FLORA repeats the same pickup instruction
at 7.2 s. Switch between the overhead and wrist views at the same instant.
ArmnetBench marked this attempt as a **failure**. The caption describes
an action. It cannot confirm that the robot completed the task.

We flag identical text on consecutive intervals within one recording.
This gives reviewers a place to check whether the robot repeated an action
or the model missed a change. The flag does not change the prediction.

[Candle insertion · ACT 4](https://flora-rollout-review.aymanftw.chatgpt.site/?recording=insert_candle/act/000004#gpu)
illustrates a second review question. The source task names a candle and
a lantern. The caption names a loose screw. This mismatch is visible by
comparing the text. We did not measure object recognition accuracy.

[![Candle insertion at 4 seconds, with a predicted loose screw and the task description](images/candle-caption.png)](https://flora-rollout-review.aymanftw.chatgpt.site/?recording=insert_candle/act/000004#gpu)

## Paired results

**All three attempts completed in both modes.** The comparison used
84.45 seconds of recorded activity, with three cameras per attempt.
Both runs used the same four GPUs in one allocation. Each loaded TempSeg
once and Captioner once. The decoded-frame cache ran first. Streaming
ran second. Each started in a fresh process.

| Measurement | Cache | Stream |
|---|---:|---:|
| Full annotation process | 283.93 s | 280.31 s |
| Allocated GPU-hours during the command | 0.31548 | 0.31146 |
| Model loading | 132.02 s | 133.11 s |
| File checks within loading | 66.18 s | 67.25 s |
| Generation across both models | 112.39 s | 111.67 s |
| Frame cache evictions | 763 | 0 |
| Peak retained decoded-frame cache | 255.95 MiB | 199.20 MiB |

The streaming run took **3.62 seconds less** (1.27%, or 1.013× throughput).
One run in each mode cannot separate this small difference from execution
order, filesystem cache or timing variation. The [1.63× CPU result](FIELD_MEDIA.md)
measures preparation alone. Streaming uses a separate bounded RGB queue.
The cache row measures only the shared decoded-frame cache.

The streaming run spent 47.5% of its wall time loading the models and
39.8% generating outputs. Average sampled utilization for GPUs 0–3 was
15.28%, 6.31%, 8.16% and 4.65%, with 134 samples each and zero sampling errors.
Peak allocated tensor memory was 19.31, 18.97, 18.97 and 17.85 GiB.
These are device-level samples during the CLI, including startup. The four
cards mainly provide memory capacity. For these short recordings, put
several attempts in one manifest to share the cost of loading the models.

| ACT attempt | Duration | TempSeg requests | Captions | Point to inspect |
|---|---:|---:|---:|---|
| Cube transfer 3 | 40.65 s | 4 | 2 | Pickup description repeats at 7.2 s |
| Lamp door 3 | 23.25 s | 2 | 2 | The first caption calls the object a gray clock housing |
| Candle insertion 4 | 20.55 s | 2 | 1 | The caption refers to a loose screw |

All 13 ordered input fingerprints, processing plans, five intervals,
five captions and model placement matched. All eight initial windows
used streamed input with zero fallbacks. The lamp and candle predictions
end 0.05 s before their respective recordings end. We preserved those
gaps. The paired run also reproduced the pilot cube inputs and outputs.
An isolated CPU resume reused all six stages in 1.32 s. It made no new
attempts or model calls and left the original evidence unchanged.

The [published labels](../reports/field-labels.json) retain the engine's
record identities. The [viewer](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu)
offers the original JSONL bytes. ArmnetBench labels all three episodes as
failures. It does not provide per-interval references for the descriptions.
This validation measures execution and fidelity. It cannot establish
policy improvement, a repeatable speedup or accurate captions.

## Four-card pilot

The first successful process annotated 40.65 s of video from three cameras.
Four TempSeg windows and two Captioner requests produced two timed labels.
All four windows used the streaming reader. The JSONL export matched the
completed records. A separate CPU process resumed both stages in 1.15 s
with zero attempts, zero model calls and the original artifacts intact.

- Each RTX 3090 passed a CUDA BF16 matrix product. All four cards shared
  one host and communicated through PCIe host bridges. We allocated four
  CPU cores and 128 GiB of host RAM. The run used Python 3.12.12, PyTorch 2.11.0+cu128,
  CUDA 12.8 and Transformers 5.8.1.
- TempSeg placed 17.85 GiB of parameters on device 0. After unloading
  TempSeg, the engine placed 50.96 GiB of Captioner parameters across all
  four devices. All parameters and nonempty buffers stayed on GPU during
  inference. Peak allocated tensor memory was 19.31, 18.93, 18.93 and
  17.82 GiB in device order.
- The annotation process took 473.31 s. Model loading took 372.43 s,
  including 73.80 s for file verification. The six generation calls took
  49.55 s. The full allocation lasted 524 s, including verification,
  export and resume. The pilot is a feasibility test.
- Sampled device utilization averaged 5.39%, 2.03%, 2.09% and 2.12%
  during the annotation CLI. We sampled each card 210 times at about
  two-second intervals. The readings include startup. Four GPUs supplied
  enough memory. Model loading and sequential execution limited use of
  their compute capacity.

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

## Original scope and decision rules

Use the v0.5.0 inference code. Keep the original FLORA source, model revisions,
precision, frame sampling, camera order, prompts and decoding settings. Use one
request at a time. Do not train or score a policy.

1. Recheck the [CPU inputs](FIELD_MEDIA.md) and the [YAM selection](FIELD_DATA.md)
   on the target system. Use the same LeRobot 0.7.1 reader with CUDA tensors.
   Require every value in all seven columns of 8,184 rows in episodes 36 and 52
   to match the CPU source. Check channel minima and maxima on the GPU.
2. Start with the framework check on three RTX 3090s. The full Captioner requires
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

The approved plan was to carry forward 18.563889 GPU-hours and 16 submissions.
We allowed three additional submissions for hardware validation only.
We kept the 24 GPU-hour total, one active job and a reserve of 1.5 GPU-hours
and one submission until the pilot established the reproduction cost.

### Final charges

| Run | State | Allocated seconds | GPUs | GPU-hours |
|---|---|---:|---:|---:|
| First robot caption | Out of memory | 415 | 3 | 0.34583 |
| Four-card pilot and resume | Completed | 524 | 4 | 0.58222 |
| Cache, stream and resume | Completed | 574 | 4 | 0.63778 |

We charged **1.56583 GPU-hours** for this validation. This includes failures,
idle time, and checks outside the annotation commands. The two CPU-only
allocations used four cores for 11 seconds (failed) and 260 seconds
(completed). At the end of this study, cumulative use was **20.12972 of 24 GPU-hours**, **19 of 19 GPU
submissions** and **5.33556 of 32 CPU-only core-hours**. All allocations
for that study ended. See [current status](STATUS.md) for the later
three-card experiment. The project used no paid services.

## Configuration notes

The first allocation used the three-card placement that previously worked
on human video. Its first 11,426-token robot caption input failed. See
[the placement revision](#placement-revision-after-the-three-card-run)
before choosing hardware. The commands below request 8 GiB of headroom
per device for loading. This setting limits weight placement. It cannot
guarantee that a particular input fits.

## Reproduce the hardware checks

Start from the repository root. The [CPU walkthrough](OTHER_STUDIES.md#choose-training-data-on-cpu)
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
in an authorized four-card allocation. Keep the native dependencies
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
  --gpus 4 --captioner-headroom-gib 8 --condition robot-stream --run-dir "$D/robot-stream" --output "$D/robot-stream.gpu.json"
bir status --run-dir "$D/robot-stream"
bir export --run-dir "$D/robot-stream" --output "$D/robot-stream.jsonl"
python scripts/verify_workflow_resume.py --python "$(command -v python)" --code-root "$PWD" \
  --source-root "$FLORA_SOURCE" --manifest .local/pilot.jsonl --condition robot-stream \
  --captioner-headroom-gib 8 --state-dir "$D/robot-stream" --output-dir "$D/resume"
python scripts/field_native_check.py --run-dir "$D/robot-stream" --export "$D/robot-stream.jsonl" \
  --gpu-report "$D/robot-stream.gpu.json" --output "$D/verified.json"
```

The annotation checker compares recorded source hashes to the pinned manifest.
It checks the recorded tensor hashes, stage order, CUDA placement and export.
The separate resume helper works on a copy with CUDA hidden. It checks
that no new attempt or model call occurs and that the original files stay intact.
Keep raw runs private. They contain source paths and operational details.

## Placement revision after the three-card run

Three RTX 3090s loaded the Captioner but failed during generation on
the first 11,426-token input. Device 1 needed another 270 MiB with only
251.94 MiB free. The parent allocation lasted 415 seconds and consumed
0.345833 GPU-hours. The failed trial stays in the resource totals.
The CUDA reader had already passed. Reuse that receipt.

We kept the same source files and algorithm on **four** same-node RTX 3090s.
We increased the per-device Captioner headroom from 4 to 8 GiB. Precision,
temporal input and generation settings stayed the same. We used this
placement for both runs. The complete four-card pilot took 524 seconds.
The remaining budget allowed 67 whole minutes on four GPUs. We requested
66 minutes for three episodes in two modes, with 25% margin and rounding
up to the next minute. We chose the list before seeing outcome labels.

## Run the paired check

Use the same native environment and four GPUs as the pilot. Start fresh
processes in one allocation. Keep the order fixed. Use the same recordings
for both commands. For this comparison the admitted count was 3.

```sh
set -eu
export PYTHONPATH="$PWD/src"
D=.local/paired
mkdir "$D"
python scripts/field_sample.py --count 3 --output "$D/inputs.jsonl"
python scripts/framework_smoke.py --output "$D/framework.json"
for mode in optimized robot-stream
do
  python scripts/field_gpu_run.py --manifest "$D/inputs.jsonl" --source "$FLORA_SOURCE" \
    --condition "$mode" --run-dir "$D/$mode" --output "$D/$mode.gpu.json" \
    --gpus 4 --captioner-headroom-gib 8
  bir status --run-dir "$D/$mode"
  bir export --run-dir "$D/$mode" --output "$D/$mode.jsonl"
done
python scripts/verify_workflow_resume.py --python "$(command -v python)" --code-root "$PWD" \
  --source-root "$FLORA_SOURCE" --manifest "$D/inputs.jsonl" --condition robot-stream \
  --captioner-headroom-gib 8 --state-dir "$D/robot-stream" --output-dir "$D/resume"
python scripts/field_native_check.py --run-dir "$D/robot-stream" --export "$D/robot-stream.jsonl" \
  --gpu-report "$D/robot-stream.gpu.json" --output "$D/verified.json" \
  --baseline-dir "$D/optimized" --baseline-export "$D/optimized.jsonl" \
  --baseline-gpu-report "$D/optimized.gpu.json"
```

Check the episode list against the admission record. A mismatch in the
inputs, intervals, captions, processing steps or model placement prevents
a speed comparison. Inspect `verified.json` and `resume/receipt.json`.
Use the repository checkout. The timing and resume wrappers require an
authorized SLURM job. Verification of saved outputs works offline.

## Verify the dataset outcomes on CPU

The [ArmnetBench source](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer/tree/v1.0/bimanual_so101)
stores one row per camera. After fixing the GPU sample, we joined each video
path to its source metadata. All nine camera paths matched exactly once.
Each group of three shared a trajectory ID, a task and the label
`failure`. These are recorded ACT executions. No policy ran in this test.
The outcome labels never enter the model prompt or the choice of recordings.

Use the CPU walkthrough environment with PyArrow. The script verifies
the source digest before loading the 5.71 MB file.

```sh
mkdir -p .local
curl -qfsSL --proto '=https' --max-filesize 5714574 \
  https://huggingface.co/datasets/armnet/armnetbench_v01_robometer/resolve/v1.0/bimanual_so101/train-00000-of-00001.parquet \
  -o .local/armnet-evaluation.parquet
python scripts/field_outcomes.py --source .local/armnet-evaluation.parquet \
  --output .local/outcomes.json
cmp .local/outcomes.json reports/field-outcomes.json
```
