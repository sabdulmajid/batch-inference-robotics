# FLORA inference for robot video

Turn synchronized robot recordings into timestamped action captions.
Give the engine an overhead video and two wrist videos per attempt.
It runs NVIDIA FLORA, saves each stage and exports one JSONL record
per interval. Each record identifies the source videos and the model output.

[**Watch a real cube transfer attempt**](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu) · [Read the labels](reports/field-labels.json) · [Check the hardware results](docs/ROBOT_HARDWARE.md)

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

**Download labels (JSONL)** gives the exact engine export with times, IDs
and camera hashes. **Download dataset labels** gives the task and recorded
outcome. Join on `episode_id` in the export and `id` in the outcome file.
The browser plays saved results without an account or GPU.

## What fits on lab hardware?

| Test | Result |
|---|---|
| Three physical robot attempts on four RTX 3090s | [Five captions in 280.31 s](docs/ROBOT_HARDWARE.md). Streaming and cached runs agreed on all 13 model inputs, intervals and captions. The time difference was 1.27% in one pair. |
| Resume after completion | The engine restored all six stages in 1.32 s on CPU with zero new model calls. |
| Same cube video on three RTX 3090s | The [three-card pilot](docs/FLORA_MEMORY.md#three-card-pilot) finished the recording that previously ran out of memory. All six model inputs, both captions and their intervals matched the four-card reference. The pilot also requested expandable CUDA segments. A separate [CPU check](docs/FLORA_MEMORY.md#cpu-evidence) found different first-layer values at the byte level. |

The engine keeps each model loaded across recordings. It prepares the
next video window while the GPU processes the current one. On 12 real
ACT recordings, [CPU preparation](docs/FIELD_MEDIA.md) took 19.65 s
instead of 32.00 s. Model inference was outside that timer.

## Check the inputs on CPU

Run from a clean checkout with Python 3.12, Git and curl. The download
contains 36 original ArmnetBench videos (32.91 MB). The commands select
the same three recordings as the GPU run. No model download is required.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[field]'
git clone https://github.com/NVIDIA/Flora.git third_party/Flora
git -C third_party/Flora checkout --detach 129a2ada74c526ee4692f3d1b111bea6ca19d5b7
python scripts/field_media.py --root .local/field-media/media --download-only
python scripts/field_sample.py --count 3 --output .local/robot.jsonl
bir inspect --source third_party/Flora --manifest .local/robot.jsonl
```

Expect three episodes and zero model calls. For your own [supported
inputs](docs/QUICKSTART.md), keep the camera order and source clocks intact.

## Generate labels on GPUs

Use a separate [pinned Linux environment and model snapshots](docs/REPRODUCTION.md#1-source-and-environment).
The tested three-camera setup used four RTX 3090s on one machine.
Generate the manifest on that machine so its video paths resolve there.

```sh
bir annotate --source third_party/Flora --manifest .local/robot.jsonl \
  --run-dir .local/robot-run --condition robot-stream --captioner-headroom-gib 8
bir status --run-dir .local/robot-run
bir export --run-dir .local/robot-run --output .local/robot-labels.jsonl
```

Repeat the annotation command with the same code and environment to resume.
Use a new directory for a different condition. Keep prior checkouts to resume
old runs. The earlier [six-video result](docs/PHASE2_RESULTS.md) measured
1.57× throughput on single-view video. Memory failures left the full
eleven-video comparison incomplete.

## Research tools and evidence

- [Reproduce the memory checks](docs/FLORA_MEMORY.md) or
  [the four-card benchmark](docs/ROBOT_HARDWARE.md#reproduce-the-hardware-checks).
- [Inspect LeRobot data](docs/OTHER_STUDIES.md#choose-training-data-on-cpu),
  [compare simulator policies](docs/POLICY_STUDY.md), or
  [export trajectories for robomimic](docs/ROLLOUT_QUICKSTART.md).
  These separate studies do not establish a policy benefit from FLORA.
- [Review and correct saved labels](docs/QUICKSTART.md). The
  [Rewarder integration](docs/REWARDER.md) awaits native validation.

[Status](docs/STATUS.md) · [Source and media terms](THIRD_PARTY_NOTICES.md)

NVIDIA FLORA is restricted to non-commercial research and evaluation.
Dataset and media terms apply separately.
