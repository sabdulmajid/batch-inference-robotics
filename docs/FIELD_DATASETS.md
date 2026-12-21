# Rank recorded robot motion for review

A large command–state gap helped locate operator interventions on YAM.
A small gap missed every successful towel fold. Use these scores to
prioritize inspection. They do not establish task success.

## Reproduce on CPU

From the repository root, use Python 3.11, curl and a fresh output path.
The [script](../scripts/field_results.py) checks the [manifest](../manifests/field-data.json)
and 42.27 MB of pinned metadata and trajectory files. It needs no videos or models.

```sh
python -m pip install '.[field]'
mkdir -p .local
python scripts/field_results.py --fetch --output .local/results.json
bir dataset-inspect --dataset .local/field/yam --verify-rows --output .local/yam.json
```

Omit `--fetch` to reuse verified files offline. Compare `folding` and `rack`
with the [published results](../reports/field-results.json). The separate
`inventory` also includes [single-arm SO101](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_so101/tree/v1.0)
metadata. See [dataset inspection](FIELD_DATA.md) to review your own files.

## ArmnetBench folding

For [bimanual SO101 v1.0](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_bimanual_so101/tree/v1.0),
select “Fold the brown tea towel” and exclude teleoperation. Sort by episode
ID within each of seven policies. Keep zero-based positions 6–9. Operators
marked 6 successful, 2 suboptimal and 20 failures. Three action statistics
counts exceeded retained lengths by 206 rows in total. Use the 21,753
retained samples at 20 Hz for scoring.

The gap is the mean absolute difference between command and observed state
across all channels and samples in source units. Among seven reviews, the
smallest gaps selected **0 successes**. All seven came from just two policies.
Shortest first found **6**. Successful recordings were trimmed, so duration
can reveal how the data was edited. Uniform sampling would average **1.5**.

## YAM tool rack

In [episodes 36–65](https://huggingface.co/datasets/knpt/yam_bimanual_tool_rack/tree/f54bf2cc1c22d035007b0531b0708d295f659689),
merge consecutive `intv` labels. Each interval includes its first frame and
excludes its stop frame. Divide frame numbers by 40 for seconds. Episode 36
has an intervention at `[2119, 3068)`. The selected window `[2000, 2080)`
counts as a hit because the onset falls in `[2080, 2160)`.

Start every 80 frames from episode start. Require a full two seconds of
`robot` or `preintv` rows and two more observed seconds. Only the first
window supplies motion scores. Rank by largest gap or largest mean absolute
change between consecutive commands. Break ties by episode ID then frame.
The report stores `[episode, start, gap, change, onset_frames]` with scores
rounded after ranking.

The top fifth (193 of 963 windows) found **23 of 56** onsets by gap,
**2** by command change and **11.22** in expectation by uniform sampling.
The gap cleared the [1.5× target](FIELD_PROTOCOL.md) against the stronger
baseline. It still produced 170 false alerts and missed 33 onsets. All
56 onsets were eligible. Each positive window contained one. Prior
inspection informed task selection. These retrospective results cannot
establish live detection accuracy or review time saved.

## Check the video clock

Open [the takeover timeline](https://flora-rollout-review.aymanftw.chatgpt.site/#yam).
Select episode 36. Expand **Check this episode against the source video**.
If you ran the [walkthrough](OTHER_STUDIES.md#choose-training-data-on-cpu) with `--video`,
select `.local/field/yam/videos/observation.images.egocentric/chunk-000/file-002.mp4`.
You can paste the path into the file picker. Otherwise download the original
egocentric recording from its source and select it locally.
The browser checks its [size and SHA-256](../manifests/field-camera.json).
Use an AV1-capable browser. The first file in this panel is about 198 MB.

The shared file starts episode 36 at 232.250 seconds. Selecting 50–52 s
seeks to 282.250 seconds in that file. At 285.225 seconds the intervention
begins. These times come from frame IDs, released takeover labels and the
camera offset. The motion rule does not explain why the operator intervened.
The report stores camera offsets separately from the ranking. Adding these
offsets left all scores, labels and rankings unchanged.
