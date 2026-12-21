# Inspect and select LeRobot episodes

Check recorded commands before choosing episodes for training. For example,
[ArmnetBench SO101](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_so101/tree/v1.0)
episode 3 has **240 retained frames**, but its action and state statistics
each count **332**. The inspector flags this difference and hides the
reported range. Check the retained rows before using those statistics.
The discrepancy alone cannot establish a recording failure.

## Run on real recordings

From the checkout, use Python 3.11 and a fresh environment. The
[manifest](../manifests/field-data.json) identifies the files and checksums.
The fetch step only needs the selected data and metadata files. It omits video.

```bash
python -m pip install '.[field]'
mkdir -p .local
python scripts/field_results.py --fetch --output .local/results.json
bir dataset-inspect --dataset .local/field/arm --output .local/arm.json
bir dataset-inspect --dataset .local/field/yam --verify-rows --output .local/yam.json
```

Use a new output name each time. Open the inspection JSON in the browser
review tool. For your own dataset, give `--dataset` the directory containing
`meta/`. Skip the fetch step. The CLI reads local files without uploading them.

| Recording | Episodes | Declared frames | Episodes with count mismatch | Rows checked here |
| --- | ---: | ---: | ---: | ---: |
| SO101 | 2,499 | 1,127,881 | 218 | Metadata only |
| [Bimanual SO101](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_bimanual_so101/tree/v1.0) | 1,219 | 743,964 | 93 | Metadata only |
| [YAM tool rack](https://huggingface.co/datasets/knpt/yam_bimanual_tool_rack/tree/f54bf2cc1c22d035007b0531b0708d295f659689) | 66 | 189,312 | 0 | 189,312 |

On YAM, 6,516 commands exactly repeated the previous command in their
episode. Episode 52 alone had 308 repeats in 4,474 samples. Its longest
sequence of identical commands lasted only two samples at 40 Hz. Check
the length of each hold before treating a high repeat count as a stall.
These checks measure command values. They cannot establish robot motion,
video quality or task success.

## Save decisions

Download the browser decisions. Use the matching source directory to
validate them. The example assumes a download saved as `.local/choices.json`.

```bash
bir curate --dataset .local/field/yam --selection .local/choices.json --output .local/curated
```

The input format is `bir.selection.v1`. This example flags the real YAM
episode for review and keeps the training selection empty.

```json
{
  "schema": "bir.selection.v1",
  "dataset_id": "d692bf5006a63f4a1ddacc9fd2c49c945c700d940b27cf396320e9ec7b26b8d0",
  "rows_id": "f7b51182bdd43c8e8d4b7991ad6bd57927237df6073c5500a11a257105bc8c33",
  "episodes": [
    {"episode_index": 52, "decision": "review", "reason": "Check the short command repeats."}
  ]
}
```

`selection.json` in the new output directory records each decision and
reason, counts, source identities and sorted `keep_indices`. Only explicit
`keep` decisions enter this list. Episodes marked `review`, `exclude` or left
unmentioned stay out. Duplicate or unknown IDs and blank reasons fail.
No rows or video files change. Check split membership before training.

## Verify a selection in LeRobot on CPU

We selected YAM episodes 36 and 52 to test the reader. **All 8,184 rows**
matched the original data across all seven columns. See the
[CPU reader receipt](../reports/field-loader.json). Episode 36 contributed
3,710 rows and episode 52 contributed 4,474. This verifies row filtering,
order, values and conversion to CPU tensors. The selection makes no claim
about demonstration quality.

The [check](../scripts/field_loader.py) calls
[LeRobot 0.7.1's Parquet reader](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/io_utils.py)
with `episodes=selection["keep_indices"]`. It applies LeRobot's tensor
transform and reads batches of 64 through PyTorch. An independent Parquet
scan checks action, state if present, timestamp, frame, episode, global row
and task IDs. The script repeats row verification and rejects stale or
empty selections. It makes no downloads. The full
[LeRobotDataset reader](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/dataset_reader.py)
also checks for cached media. We did not load video, train or run a policy.

Use the [README walkthrough](OTHER_STUDIES.md#choose-training-data-on-cpu) first.
It creates `.local/rollout-demo/curated/selection.json`. To test your own
choices instead, pass the selection file that `bir curate` produced and
point `--dataset` at the same source directory that you reviewed.

Use a separate Python 3.13 environment. LeRobot 0.7.1 needs Python 3.12+
and PyAV 15 for its dataset extra. The project's field extra uses PyAV 16.
The tested CPU reader used macOS arm64, Python 3.13.7 and the versions below.
The environment can reuse installed packages that match these requirements.

```bash
python3.13 -m venv .local/reader
.local/reader/bin/python -m pip install 'lerobot[dataset]==0.7.1' datasets==4.8.0 \
    pyarrow==21.0.0 av==15.1.0 torch==2.11.0 torchvision==0.26.0 torchcodec==0.11.0 \
    numpy==2.5.4 pandas==3.1.2 fsspec==2026.2.0
PYTHONPATH=src .local/reader/bin/python scripts/field_loader.py \
    --dataset .local/field/yam --selection .local/rollout-demo/curated/selection.json
```

For other selections, use numeric Parquet columns compatible with LeRobot's
tensor transform. The script reads the source data for verification and
uses temporary disk space for the filtered Hugging Face dataset. Keep the
snapshot unchanged during the check. LeRobot's helper is version specific.
The check compares values exactly, so a change in numeric precision can
cause a mismatch.

## Check the selection on CUDA

[The CUDA run](../reports/field-cuda-loader.json) on one RTX 3090 matched
all 8,184 rows across seven columns. GPU minima and maxima for all 14 action
channels matched the independent CPU scan. The batch loop took 3.682 s
including the checks. The largest batch had 1,024 rows. The final batch
had 1,016. See the [exact Linux setup](ROBOT_HARDWARE.md#reproduce-the-hardware-checks)
for the tested package versions. Alternatively use a separate LeRobot
environment as above on a supported NVIDIA system. Install a CUDA build of
PyTorch and matching torchvision there. The script stops if the requested
GPU is unavailable. The CPU walkthrough needs neither CUDA nor FLORA.

```bash
PYTHONPATH=src .local/reader/bin/python scripts/field_loader.py \
  --dataset .local/field/yam --selection .local/rollout-demo/curated/selection.json \
  --device cuda --batch-size 1024
```

The [batch iterator](../src/bir/field_batches.py) keeps row order, data types
and the last partial batch. It uses page-locked host memory and queues one
transfer ahead on a separate CUDA stream. The consuming stream waits for
the current batch. The iterator limits outstanding work to bound memory.
To reuse it, call `iter_batches(rows, device="cuda", batch_size=1024)` on
the filtered numeric dataset after applying `hf_transform_to_torch`.
Consume tensors on the current stream. Close the iterator on early exit.

The verification command checks tensor placement. It computes action
minima and maxima by channel on the GPU. It copies values back to compare
all columns with the original Parquet rows on CPU. Expect 8,184 checked
rows, a device name, peak tensor allocation in bytes and per-channel bounds.
The reported wall time includes the batch loop, CPU comparisons and return
copies. It excludes initial dataset checks and construction. This is an
integrity check. It gives no estimate of training throughput.

## What the report covers

[LeRobot v3](https://huggingface.co/docs/lerobot/main/lerobot-dataset-v3)
uses shared files for multiple episodes. This inspector supports v3.0
with contiguous, zero-based episode and row IDs, standard Parquet paths,
vector actions, optional vector state and one sample rate.

- `bir.inspection.v1` includes `fps`, `episode_count`, `frame_count`,
  `task_count`, `action_dim`, `camera_keys`, `stats_count_mismatches` and
  `episodes`. A true `split_verified` means declared start:stop ranges
  cover all episodes without gaps or overlaps. Absent splits give false.
- Each episode includes `episode_index`, `tasks`, `policy_type` if known,
  `length`, `duration_s`, `action_stats_count`, `state_stats_count` and
  `stats_count_mismatch`. Check camera intervals against length divided
  by fps, with at most 1 ms tolerance. Intervals may have gaps within a
  video file. The inspector does not decode or hash media.
- `action_range` is the maximum minus minimum for each channel in source
  units. `constant_action_channels` lists zero-based channels with range
  zero. Missing or inconsistent action statistics leave these fields null
  until verification recomputes them.
- `--verify-rows` needs every data shard and `meta/tasks.parquet`. It checks
  IDs, task membership, clocks, dimensions and finite action and state
  values. `static_steps` counts exact adjacent repeats within one episode.
  `longest_hold` locates the first longest repeated command interval from
  `start_frame` through `stop_frame` exclusive. It is null without repeats
  or without verification. The first sample counts toward hold length.
- `dataset_id` covers only `meta/info.json` and
  `meta/episodes/chunk-*/file-*.parquet`. `rows_id` separately covers
  `meta/tasks.parquet` and all data shards. Each ID hashes UTF-8 records
  in relative path order with SHA-256. Each record contains the relative
  POSIX path, a zero byte, the lowercase SHA-256 file digest and a newline.
  `curate` repeats the full check when `rows_id` is present. A null or
  omitted `rows_id` checks metadata alone and reports `verified_rows: 0`.
  A metadata-only selection cannot detect changed data or video files.
