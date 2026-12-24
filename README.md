# FLORA inference for robot video

Turn synchronized robot recordings into timestamped action captions.
Give the engine an overhead video and two wrist videos per attempt.
It runs NVIDIA FLORA, saves each stage and exports one JSONL record
per interval. Each record identifies the source videos and the model output.

**Three RTX 3090s captioned 11 of 12 real robot recordings.**
The optional `robot-bounded` mode processes the Captioner’s Gated DeltaNet
calculation in smaller windows. One cube transfer ran out of GPU memory.
A CPU export recovered 22 saved captions and flagged two missing labels.
[See the measurements and failure](docs/FLORA_COST_RESULTS.md).

[**Watch a real cube transfer attempt**](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu) · [Read the example labels](reports/field-labels.json) · [Inspect all 12 results](reports/field-cost-bounded.json)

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

The earlier tests below used only three recordings. On those inputs,
the original three-card configuration ran out of memory on each attempt.
The bounded mode finished all three twice.

| Test | Result |
|---|---|
| [Three RTX 3090s](docs/FLORA_MEMORY.md#three-recording-comparison) | The first run took 369.87 s and the [fresh run](docs/FLORA_MEMORY.md#fresh-reproduction) took 310.90 s. Both matched all 13 model inputs, five captions, intervals and plans. |
| Resume on CPU | Restored all six stages in 1.41 s and 1.10 s. Neither resume called a model. |
| [Four RTX 3090s](docs/ROBOT_HARDWARE.md) | The original streaming path completed all three recordings in 280.31 s in an earlier run. |

On three cards, both modes used the same placement settings. The original
run did not record its exact layer map. A [separate CPU test](docs/FLORA_MEMORY.md#cpu-evidence) found numerical differences
inside the first layer. The bounded mode remains optional.

The engine keeps each model loaded across recordings. It prepares the
next video window while the GPU processes the current one. On 12 real
ACT recordings, [CPU preparation](docs/FIELD_MEDIA.md) took 19.65 s
instead of 32.00 s. Model inference was outside that timer.

## Check the inputs on CPU

Run from a clean checkout with Python 3.12, Git and curl. The download
contains 36 original ArmnetBench videos (32.91 MB). The commands select
the three recordings from the earlier memory test. No model download is required.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[field]'
python scripts/field_memory_check.py
git clone https://github.com/NVIDIA/Flora.git third_party/Flora
git -C third_party/Flora checkout --detach 129a2ada74c526ee4692f3d1b111bea6ca19d5b7
python scripts/field_media.py --root .local/field-media/media --download-only
python scripts/field_sample.py --count 3 --output .local/robot.jsonl
bir inspect --source third_party/Flora --manifest .local/robot.jsonl
```

The first check compares saved evidence and needs no media. The final
command should report three episodes and zero model calls. For your own [supported
inputs](docs/QUICKSTART.md), keep the camera order and source clocks intact.

## Generate labels on GPUs

Follow the [Linux setup and hardware checks](docs/QUICKSTART.md#prepare-the-native-environment-and-hardware)
to prepare the models and set `FLORA_SOURCE`. Run the media download and
`field_sample.py` commands above in that checkout so the manifest paths
resolve there. Use three RTX 3090s on one machine.

```sh
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
export PYTORCH_ALLOC_CONF=expandable_segments:True
bir annotate --source "$FLORA_SOURCE" --manifest .local/robot.jsonl \
  --run-dir .local/robot-run --condition robot-bounded --captioner-headroom-gib 4
bir status --run-dir .local/robot-run
bir export --run-dir .local/robot-run --output .local/robot-labels.jsonl
```

For the original rule, follow the [four-GPU instructions](docs/FIELD_MEDIA.md#prepare-a-gpu-annotation-run).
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
