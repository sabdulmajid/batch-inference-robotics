# Rollout Inspector

[**Compare trained policies**](https://flora-rollout-review.aymanftw.chatgpt.site/#policy) · [Inspect a real robot rollout](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu) · [Review a LeRobot dataset](https://flora-rollout-review.aymanftw.chatgpt.site/#inspect)

Choose robot demonstrations for training and check whether the choice helps.
Inspect camera recordings, export training selections, and compare policies
from identical simulator starts.

## Should you keep only the shortest demonstrations?

We trained the same robomimic policy on three selections of recorded human
demonstrations. Each version learned to imitate the actions from the robot
and object state. We tested it on fresh simulator starts with four training
seeds and equal training budgets.

| Simulator task | All 270 | Random half | Shortest half |
|---|---:|---:|---:|
| Lift a cube | 9/16 | 10/16 | **13/16** |
| Place a can | 1/16 | **5/16** | 2/16 |

**Keep longer demonstrations available.** The shortest half led on Lift,
but one group of four starts accounted for its entire margin over all data.
On Can, the random half did better. The filter failed the consistency test.

[**Replay the same start**](https://flora-rollout-review.aymanftw.chatgpt.site/#policy)
to see how the first Can trial ended. The policy trained on all data timed
out. The one trained on shorter demonstrations placed the can in 7.65 s.
This was one of its two successes. Open **See all 32 matched starts**
to inspect every trial.

[![First simulated Can trial. The gripper and can paths show a timeout on the left and a successful placement on the right.](docs/images/policy-pair.png)](https://flora-rollout-review.aymanftw.chatgpt.site/#policy)

### Try the selector on CPU

Run these commands from a fresh checkout. They download the Lift state
dataset and create training selections without loading a model. The [download and training guide](docs/POLICY_STUDY.md#use-the-training-masks)
includes both datasets and the commands to repeat the experiment.

```sh
python3.11 -m venv .venv-selection
. .venv-selection/bin/activate
python -m pip install numpy==1.26.4 h5py==3.12.1
mkdir -p .local/policy
REV=74fa018461f479cd9fd15b924a16103012096203
BASE=https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve
curl -fL "$BASE/$REV/v1.5/lift/mh/low_dim_v15.hdf5" -o .local/policy/lift.hdf5
echo "d8bc0de2ca48d0b834ab36561182182d101f4e84bfcec365291ec7acf12124dd  .local/policy/lift.hdf5" | shasum -a 256 -c - &&
python scripts/policy_select.py --task lift --dataset .local/policy/lift.hdf5 \
  --seed 11 --out .local/lift-selection
```

Review `selection.csv`. Point robomimic at the new `selected.hdf5` and
set `train.hdf5_filter_key` to `bir_short`, `bir_random` or `train`.
Both subsets keep the same number of recordings from each starting area.
Your original file stays intact. This test used recorded state and action
data in simulation. The physical robot and FLORA checks below are separate.

[All 96 trials](reports/policy-results.json) · [Study and limits](docs/POLICY_STUDY.md) · [Loader checks](reports/policy-loader.json)

## Inspect a physical robot failure

**Did the robot transfer the cube?** [Open the recording](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu)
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

[FLORA labels](reports/field-labels.json) · [Dataset outcomes](reports/field-outcomes.json) · [Hardware measurements](docs/ROBOT_HARDWARE.md) · [Recording credits](THIRD_PARTY_NOTICES.md#armnetbench-recordings)

### What the GPU test showed

| Three ArmnetBench attempts · nine camera files | Result |
|---|---|
| Full run on four RTX 3090s | 283.93 s with the frame cache, 280.31 s with streaming |
| Agreement between runs | All 13 model inputs, five intervals and five captions matched |
| Restart on CPU | All six stages resumed in 1.32 s with zero model calls |

Streaming took **1.27% less time** in one comparison. Loading and generation
took 87% of the streaming run. This small test verifies execution and
agreement. It cannot establish a repeatable speedup or caption accuracy.
The dataset marks all three recorded attempts as failures.

## Run on your own GPUs

We ran native FLORA TempSeg and Captioner on **four RTX 3090s** in one
machine. The first three-card run ran out of memory. Use the
[model setup and camera checks](docs/FIELD_MEDIA.md#prepare-a-gpu-annotation-run)
to prepare the pinned example and `.local/robot.jsonl`.

```sh
bir annotate --source third_party/Flora --manifest .local/robot.jsonl \
  --run-dir .local/robot-run --condition robot-stream --captioner-headroom-gib 8
bir status --run-dir .local/robot-run
bir export --run-dir .local/robot-run --output .local/robot-labels.jsonl
```

Repeat the first command to resume. The engine prepares the next video
window on CPU while the GPU processes the current one. It loads each
model once per run. [Reproduce the measurements](docs/ROBOT_HARDWARE.md#reproduce-the-hardware-checks).

## Choose training data on CPU

This separate YAM example has recorded actions and one camera. It tests
the path from raw LeRobot data to a verified training selection.

**When did a person take over?** In YAM episode 36, two robot arms put
screwdrivers in a rack. The gap between commanded and measured positions
flags **50–52 s** for review. The operator record shows a takeover at
**52.975 s**. Compare the video with the record before deciding what to keep.

[![Episode 36 on the robot timeline, camera playback, review decisions and LeRobot verification of 8,184 rows](docs/images/rollout-walkthrough.gif)](https://flora-rollout-review.aymanftw.chatgpt.site/#yam)

[Open the timeline](https://flora-rollout-review.aymanftw.chatgpt.site/#yam) · [Still image](docs/images/field-results.png) · [Video by Kevin Patel](THIRD_PARTY_NOTICES.md#yam-video-excerpt) · [Verified output](reports/field-demo.json)

Run this example with Python 3.11–3.13 and curl. The script downloads
20.5 MB of pinned data. Add `--video` to fetch the original camera file
as well (198 MB). Use a new output directory for each run.

```sh
git clone https://github.com/sabdulmajid/batch-inference-robotics.git
cd batch-inference-robotics
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[field]'
python scripts/field_demo.py --fetch --output .local/rollout-demo
```

1. **Inspect.** The script checks 189,312 rows in 66 episodes and locates
   the takeover. With `--video`, [select the downloaded camera file](docs/FIELD_DATASETS.md#check-the-video-clock)
   on the timeline. Episode time 52.975 s maps to 285.225 s in that file.
2. **Select.** The script repeats the two example **keep** decisions for a
   reader test. To make your own, open [Review dataset](https://flora-rollout-review.aymanftw.chatgpt.site/#inspect),
   import `.local/rollout-demo/inspection.json` and [save your decisions](#choose-lerobot-episodes).
3. **Load.** Episodes 36 and 52 give **8,184 rows** in
   `.local/rollout-demo/selected.parquet`. This file is a subset. Use
   `.local/rollout-demo/curated/selection.json` with the original dataset for the
   [LeRobot reader](docs/FIELD_DATA.md#verify-a-selection-in-lerobot-on-cpu).
   All [seven columns matched](reports/field-loader.json). The selection
   tests data integrity and says nothing about task success.

The optional [CUDA reader](docs/FIELD_DATA.md#check-the-selection-on-cuda)
also verified all **8,184 rows** and all 14 action ranges on an RTX 3090.
This checks the training inputs. It does not train a policy.

## What worked on real recordings

We selected [100 attempts](docs/FIELD_PROTOCOL.md) before scoring.
The table summarizes the original CPU study. The separate GPU check above
used recordings from the same sample. All policy executions were recorded.

| Research question | Measured result | Practical use |
|---|---|---|
| [YAM · 30 attempts](docs/FIELD_DATASETS.md#yam-tool-rack) · Can motion prioritize review? | Inspecting 193 of 963 two-second windows found **23 of 56** takeovers. Random selection would average 11.22. Command change found 2. | Start with large differences between commanded and measured positions. Expect false alerts. We counted 170 and missed 33 takeovers. |
| [ArmnetBench · 28 folds](docs/FIELD_DATASETS.md#armnetbench-folding) · Can a small difference identify good demonstrations? | **0 of 7** picks succeeded. Shortest first found all six successes, but successful recordings had been trimmed. | Check actual outcomes before keeping episodes. Duration can expose how recordings were edited. |
| [RoboArena · 30 attempts](docs/FIELD_ARENA.md) · Do failure labels hide differences? | Both policies failed in 10 of 15 pairs. Humans still preferred one in **8 of those 10**. | Compare partial completion within each pair. The sample is too small for a policy ranking. |
| [ArmnetBench · 12 ACT attempts](docs/FIELD_MEDIA.md) · Can we prepare three cameras faster? | **1.63×** on CPU, 32.00 to 19.65 s. Peak memory fell from 558 to 239 MiB. All 2,752 ordered image slots matched. | Stream overlapping FLORA windows once per recording. This timing ends before model inference. |

## Choose LeRobot episodes

Use the environment above. Set `DATASET` to `.local/field/yam` for the
walkthrough or to your own LeRobot v3.0 directory with metadata and
Parquet files. The command checks clocks, episode boundaries, tasks,
action dimensions and repeated commands.

```sh
DATASET=.local/field/yam
bir dataset-inspect --dataset "$DATASET" --verify-rows --output inspection.json
```

1. Open [Review dataset](https://flora-rollout-review.aymanftw.chatgpt.site/#inspect).
   Import `inspection.json`. Filter warnings and select an episode.
2. Record **keep**, **exclude** or **review** with a reason. Download
   `choices.json`. Your data stays in the browser. Save the file before closing.
3. Save the download as `choices.json` in the checkout, then run this command.

```sh
bir curate --dataset "$DATASET" --selection choices.json --output curated
```

Only explicit keeps enter `curated/selection.json` as `keep_indices`.
The CLI rechecks source hashes. It leaves the recordings intact.
Without `--verify-rows`, decisions bind to metadata only. Check split membership
before training. In the wider ArmnetBench inventory, **311 of 3,718**
episode statistics counts differed from retained lengths. The inspector
flags these counts and withholds unverified ranges.

## Video annotation and other workflows

- [Open a local review bundle](https://flora-rollout-review.aymanftw.chatgpt.site/review.html).
  The browser can replay matching media and save corrections separately.
  Bundles and `reviews.jsonl` retain history. Label JSONL exports the latest applicable edit.
- [Run native FLORA annotation](docs/QUICKSTART.md) with supported GPUs,
  model files and the pinned runtime. [Earlier measurements](docs/PHASE2_RESULTS.md)
  found 1.57× throughput on six videos with 121 captions and 170 model inputs
  unchanged. Baseline memory failures prevented a full eleven-video comparison.
- [Trajectory bundles and robomimic](docs/ROLLOUT_QUICKSTART.md) use a separate
  export contract. [Native Rewarder](docs/REWARDER.md) remains unvalidated.
  We used the published outcomes for the physical robot scores above.

[Reproduce the checks](docs/REPRODUCTION.md) · [Run the site locally](web/README.md) ·
[Release status](docs/STATUS.md) · [Source terms and attribution](THIRD_PARTY_NOTICES.md)

NVIDIA FLORA is restricted to non-commercial research and evaluation.
Dataset and media terms apply separately.
