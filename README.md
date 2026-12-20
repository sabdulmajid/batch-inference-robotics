# Rollout Inspector

[**Explore 100 physical robot attempts**](https://flora-rollout-review.aymanftw.chatgpt.site) · [Review a LeRobot dataset](https://flora-rollout-review.aymanftw.chatgpt.site/#inspect) · [Download the measurements](reports/field-results.json)

Find the moments when a person took over, check recorded actions, and choose
episodes for your training loader. Keep the original data and a reason for
each decision.

**Start with YAM episode 36.** A robot is putting screwdrivers into a rack.
The review tool flags seconds 50–52. A person takes control at 52.975 s.
Open the [timeline](https://flora-rollout-review.aymanftw.chatgpt.site/#yam)
to compare the alert with the operator record. To see what happened, select
the [matching source video](docs/FIELD_DATASETS.md#check-the-video-clock).
The timing alone cannot explain the cause.

[![YAM episode 36, review yield and operator takeover interval](docs/images/field-results.png)](https://flora-rollout-review.aymanftw.chatgpt.site/#yam)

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

Use Python 3.11–3.13. From the checkout, install the CPU tools in a fresh
environment. Set `DATASET` to a local LeRobot v3.0 directory with metadata
and Parquet files. The command checks clocks, episode boundaries, tasks,
action dimensions and repeated commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[field]'
DATASET=/path/to/dataset
bir dataset-inspect --dataset "$DATASET" --verify-rows --output inspection.json
```

1. Open [Review dataset](https://flora-rollout-review.aymanftw.chatgpt.site/#inspect).
   Import `inspection.json`. Filter warnings and select an episode.
2. Record **keep**, **exclude** or **review** with a reason. Download
   `choices.json`. Your data stays in the browser. Save the file before closing.
3. Run the following command from the directory containing the download.

```sh
bir curate --dataset "$DATASET" --selection choices.json --output curated
```

Only explicit keeps enter `curated/selection.json` as `keep_indices`.
The CLI rechecks source hashes. It leaves the recordings intact.
Without `--verify-rows`, decisions bind to metadata only. Check split membership
before training. In the wider ArmnetBench inventory, **311 of 3,718**
episode statistics counts differed from retained lengths. The inspector
flags these counts and withholds unverified ranges.

**No local dataset yet?** [Fetch the pinned 42 MB input subset](docs/FIELD_DATASETS.md#reproduce-on-cpu)
or [verify a selection in LeRobot](docs/FIELD_DATA.md#verify-a-selection-in-lerobot-on-cpu).
The LeRobot 0.7.1 Parquet reader and PyTorch CPU loader preserved
[all 8,184 rows across seven columns](reports/field-loader.json) for YAM
episodes 36 and 52. This checks loading and order. We did not train a policy.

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
