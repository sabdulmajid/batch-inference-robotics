# Physical robot evaluation protocol

This protocol covers the original CPU study. The later [GPU validation](ROBOT_HARDWARE.md)
uses a subset of the same recordings and reports its results separately.

Freeze before final scoring. All experiments use the released recordings.
The benchmark measures inspection and processing of recorded policy behavior.
We cannot measure live policy latency, infer physical causes from telemetry
alone or attribute dataset differences to the policy architecture.

## Allocation

Use at most 100 evaluation attempts across the following four disjoint panels.
Keep failed inputs in their assigned group. A missing or malformed input
blocks the affected conclusion. Do not replace it. No training, new policy
execution, GPU calls, cluster submissions or paid services. Local CPU pilot
uses one previously studied ACT transfer. Descriptive metadata inventory,
source validation and digest verification are separate from evaluation.

1. **ArmnetBench media · 12.** Use the 36 camera files in
   [the media manifest](../manifests/field-media.json). ACT attempts 3–5 per
   task follow the exploratory 0–2. Use the compact released video edition
   and the pinned native parallel-gripper three-camera preparation code.
   Time validation, planning, decoding and composition. Compare the released
   256 MiB cache against bounded reuse. Two paired runs in opposite order.
   Require identical ordered RGB pixels, frame indices and relative clocks,
   every initial TempSeg window and at least 1.5× median speed for the CPU
   target. Report peak resident memory. No neural inference in this timer.
2. **ArmnetBench folding · 28.** Use bimanual v1.0 task Fold the brown tea
   towel. Take zero-based positions 6 through 9 by episode ID per policy
   excluding teleoperation. Report the three operator outcomes separately.
   Inspect retained state/action rows and compare published statistics counts.
   As an exploratory screening test, select seven demonstrations for clean
   imitation. Rank by lowest mean absolute command versus measured position
   difference across joints and steps, in source units. Compare with shortest
   first and expected yield of uniform sampling. Break ties by episode ID.
   No label, reward, policy ID or filename enters the motion score.
   Report clean examples in seven and fraction of all clean attempts found.
   Successful recordings were trimmed. Duration is a biased comparator.
3. **RoboArena · 30.** Use the [frozen session prefix](../manifests/field-arena.json).
   Within 15 A/B pairs report recorded wins, ties, binary and partial results.
   No universal ranking across unrelated tasks. Omit evaluator details and text.
4. **YAM tool rack · 30.** Use policy recordings 36–65 in knpt/yam_bimanual_tool_rack
   revision f54bf2cc1c22d035007b0531b0708d295f659689. Group contiguous intv
   rows into half-open operator interventions on the 40 Hz export clock.
   Report their onset times and duration. These times are known from prior
   inspection. Test a new, exploratory triage rule on non-overlapping full
   two-second windows from episode start, entirely robot or preintv.
   Does the next two seconds contain an intervention onset? Rank windows
   using mean absolute command versus state difference, compare with largest
   mean absolute step change in command and expected random yield. Never use
   the provenance class or future actions to rank. Sort ties by episode and
   window start. Inspect the top fifth rounded up. Report eligible onsets,
   hits, missed onsets and alerts without a subsequent intervention. The
   1.5× yield goal requires more hits and at least 1.5 times the stronger of
   motion-change and random baselines. This retrospective test cannot
   establish causes, review time saved or live detection reliability.

Aggregate inventories and previous analysis informed task choice. No claim
of a blind independent replication. Review rates describe these fixed
samples only. No tuning after scoring. No comparison with visual models
until genuine inference is separately authorized and measured.
