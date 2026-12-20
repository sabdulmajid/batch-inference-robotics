# Rollout Inspector

[**Explore 100 physical robot attempts**](https://flora-rollout-review.aymanftw.chatgpt.site) · [Review a LeRobot dataset](https://flora-rollout-review.aymanftw.chatgpt.site/#inspect) · [Download the measurements](reports/field-results.json)

Find the moments when a person took over, check recorded actions, and choose
episodes for your training loader. Keep the original data and a reason for
each decision.

## End-to-end demo

**When did a person take over?** In YAM episode 36, two robot arms put
screwdrivers in a rack. The gap between commanded and measured positions
flags **50–52 s** for review. The operator record shows a takeover at
**52.975 s**. Compare the video with the record before deciding what to keep.

[![Episode 36 on the robot timeline, camera playback, review decisions and LeRobot verification of 8,184 rows](docs/images/rollout-walkthrough.gif)](https://flora-rollout-review.aymanftw.chatgpt.site/#yam)

[Open the timeline](https://flora-rollout-review.aymanftw.chatgpt.site/#yam) · [Still image](docs/images/field-results.png) · [Video by Kevin Patel](THIRD_PARTY_NOTICES.md#yam-video-excerpt) · [Verified output](reports/field-demo.json)

Run this on CPU with Python 3.11–3.13 and curl. The script downloads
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

## GPU options

The walkthrough runs on CPU. The following two options need separate
environments. **Both await GPU validation.**

- **Load the selected actions on an NVIDIA GPU.** With the
  [LeRobot reader environment](docs/FIELD_DATA.md#check-the-selection-on-cuda)
  and CUDA PyTorch, run the command below. It queues the next transfer
  on a separate stream and checks action ranges and every row against the original.

```sh
PYTHONPATH=src .local/reader/bin/python scripts/field_loader.py \
  --dataset .local/field/yam --selection .local/rollout-demo/curated/selection.json \
  --device cuda --batch-size 1024
```

- **Generate FLORA labels from three cameras.** Follow the
  [ArmnetBench GPU instructions](docs/FIELD_MEDIA.md#prepare-a-gpu-annotation-run).
  The new `bir annotate --condition robot-stream` path prepares the next
  video window while the GPU processes the current one. On CPU,
  [all 2,752 image inputs matched](reports/field-stream-check.json).
  The single camera in the walkthrough cannot supply the two wrist views.

## What worked on real recordings

We fixed [100 attempts](docs/FIELD_PROTOCOL.md) before scoring. These are
analyses of recorded policy executions. We ran no new policies or GPU models.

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
  No FLORA predictions enter the physical robot scores above.

[Reproduce the checks](docs/REPRODUCTION.md) · [Run the site locally](web/README.md) ·
[Release status](docs/STATUS.md) · [Source terms and attribution](THIRD_PARTY_NOTICES.md)

NVIDIA FLORA is restricted to non-commercial research and evaluation.
Dataset and media terms apply separately.
