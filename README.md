# FLORA inference for robot video

Turn an overhead recording and two synchronized wrist videos into
timestamped action captions. The engine runs NVIDIA FLORA, saves each
stage and exports one JSONL row per interval. Use the timestamps to
find actions in the video and the camera hashes to trace each label
back to its source.

**Four RTX 3090s finished all 12 ArmnetBench recordings.** Three cards
finished 11. When one caption ran out of GPU memory, the worker
continued with the next recording. A CPU export recovered the 22 saved
captions and flagged the two missing labels.

[Watch a real cube transfer](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu) · [Read all 24 predictions](reports/field-cost-labels.json) · [Check the hardware results](docs/FLORA_COST_RESULTS.md)

## Get the measured output on CPU

Run these commands from the repository root on Linux or macOS with
Python 3.11 or later. They check the saved evidence and write the
original four-GPU export. You need no videos, weights or GPU.
Choose a new output name each time.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
mkdir -p .local
python scripts/field_cost_check.py --export .local/armnet.jsonl
```

The file contains 24 predictions for 12 three-camera attempts across
four tasks. Join these two runs on `episode_id` and `interval_index`.
For your own runs, verify the camera hashes and timestamps before
joining. Check `inference_status` before using a label.

## What did the robot do?

[Open the recording](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu)
and select **7.2–40.65 s**. Switch to **Left wrist**. FLORA repeats
“Pick up the orange block from the table with the left hand.”
The task required a handoff and a drop into the basket. ArmnetBench marked
this attempt as a **failure**.

[![A real cube transfer attempt with both FLORA intervals, a repeated caption flag and the dataset outcome](docs/images/robot-captions.png)](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu)

The viewer flags the repeated text for review. It keeps both predictions.
[Try the candle recording](https://flora-rollout-review.aymanftw.chatgpt.site/?recording=insert_candle/act/000004#gpu)
for another check. The task says “candle.” The caption says “loose screw.”

The browser shows the [earlier three recordings](reports/field-labels.json).
**Download labels (JSONL)** gives those five predictions.
**Download dataset labels** gives the task and recorded outcome.
Join on `episode_id` in the export and `id` in the outcome file.

## Which hardware should I use?

For this workload, use **four 24 GiB RTX 3090s on one machine**.
The engine loads each model once and prepares upcoming video windows
while inference runs. The optional three-card mode limits memory use
during the Captioner’s Gated DeltaNet calculation.

| Same 36 camera files | Recordings complete | Captions saved | Allocated GPU-hours |
|---|---:|---:|---:|
| [Four cards, `robot-stream`](reports/field-cost-stream.json) | 12/12 | 24/24 | 1.1844 |
| [Three cards, `robot-bounded`](reports/field-cost-bounded.json) | 11/12 | 22/24 | 0.8617 |

All 66 inputs reached by both runs and all 22 shared captions matched.
The three-card failure prevents a savings estimate. An isolated CPU
resume restored all 24 stages of the four-card run in **1.89 seconds**
with zero new model calls.

## Run the same recordings

With Git and curl installed, use the environment above to fetch the
36 [pinned videos](docs/FIELD_MEDIA.md) (32.91 MB). The input check runs
on CPU and should report 12 episodes and zero model calls.

```sh
python -m pip install -e '.[field]'
git clone https://github.com/NVIDIA/Flora.git third_party/Flora
git -C third_party/Flora checkout --detach 129a2ada74c526ee4692f3d1b111bea6ca19d5b7
python scripts/field_media.py --root .local/field-media/media --download-only
python scripts/field_sample.py --cost-panel --output .local/armnet-12.jsonl
bir inspect --source third_party/Flora --manifest .local/armnet-12.jsonl
```

For fresh inference, use Python 3.12.12 and follow the [Linux model setup](docs/QUICKSTART.md#prepare-the-native-environment-and-hardware).
Use the prepared GPU environment and set `FLORA_SOURCE` to the pinned
source directory. Create the manifest on the machine that holds the
videos. Its paths are local to that machine.

```sh
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
export PYTORCH_ALLOC_CONF=expandable_segments:True
bir annotate --source "$FLORA_SOURCE" --manifest .local/armnet-12.jsonl \
  --run-dir .local/robot-run --condition robot-stream --captioner-headroom-gib 8
bir status --run-dir .local/robot-run
bir export --run-dir .local/robot-run --output .local/robot-labels.jsonl
```

Repeat the annotation command with the same code and environment to resume.
Use a fresh directory for a different condition. See the [benchmark protocol](docs/FLORA_COST.md)
for timing, placement checks and the three-card settings.

## Research tools and evidence

- The [earlier three-recording study](docs/FLORA_MEMORY.md) tested the
  memory change twice. A separate CPU test found numerical differences
  inside the first layer. The bounded mode remains optional.
- [CPU frame preparation](docs/FIELD_MEDIA.md) took 19.65 s instead of
  32.00 s for the 12 recordings. This excludes model inference.
- The earlier [single-view benchmark](docs/PHASE2_RESULTS.md) measured
  1.57× throughput on six videos. The full eleven-video test was incomplete.
- [Inspect LeRobot data](docs/OTHER_STUDIES.md#choose-training-data-on-cpu),
  [compare simulator policies](docs/POLICY_STUDY.md), or
  [export trajectories for robomimic](docs/ROLLOUT_QUICKSTART.md).
  These separate studies do not establish a policy benefit from FLORA.
- [Review and correct saved labels](docs/QUICKSTART.md). The
  [Rewarder integration](docs/REWARDER.md) awaits native validation.

[Status](docs/STATUS.md) · [Source and media terms](THIRD_PARTY_NOTICES.md)

NVIDIA FLORA is restricted to non-commercial research and evaluation.
Dataset and media terms apply separately.
