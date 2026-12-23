# Project status

## Active benchmark · Three GPUs or four?

Can a lab caption the same recordings with one fewer GPU and spend
fewer GPU-hours per minute of video? The [memory study](FLORA_MEMORY.md)
established feasibility on three attempts. The [cost protocol](FLORA_COST.md)
fixes the workload and decision rule before inference. All 36 camera files
passed the local CPU inspection with zero model calls.

1. Use all [12 ArmnetBench recordings](../manifests/field-media.json)
   across four tasks. Report the three previous GPU cases and the nine
   new GPU cases separately. The nine include three longer towel folds.
2. Record layer placement before inference, even if a request later fails.
   Compare fresh four-GPU `robot-stream` and three-GPU `robot-bounded`
   runs with the same files, camera order, decoding and model versions.
   Include startup. Repeat in reverse order if fidelity and budget permit.
3. Report completions out of 12, peak memory, elapsed time and allocated
   GPU-seconds per completed source minute. Count each attempt's duration
   once across its cameras. Include failed and idle time. Check all inputs,
   intervals, plans and captions. Publish differences and failures. Only
   claim savings for equivalent, complete work. With fixed GPU counts,
   three GPUs break even at 4/3 of the four-GPU allocation time.

On 2026-12-23 the [project limits](../configs/resource_policy.yaml)
increased to 48 cumulative GPU-hours and 30 submissions. The ledger
started the comparison with 21.349722 GPU-hours and 22 submissions used.
Protect one submission and 1.50 GPU-hours for the fresh three-card repeat.

## FLORA Captioner memory

The [three-GPU comparison](FLORA_MEMORY.md#three-recording-comparison)
and [fresh reproduction](FLORA_MEMORY.md#fresh-reproduction) are complete.
Both bounded runs matched all 13 inputs, five captions, intervals and
plans from the four-GPU reference. Each isolated CPU resume restored
six stages with zero new model calls. The original rule ran out of
memory on all three caption stages. Its exact layer map is unavailable.
The incomplete control prevents a speed or cost comparison.

The pilot used 0.250833 GPU-hours, the comparison used 0.701667 and
the reproduction used 0.267500. The study closed at 21.349722 of
24 GPU-hours and 22 of 22 submissions under the previous limits.
All 34 allocations were reconciled. No jobs or reservations remained.

The [Linux first-layer replay](FLORA_MEMORY.md#cpu-evidence) failed
exact agreement on the real 11,426-token input. All three result hashes
differed. The [diagnostic](../reports/field-gdn-diagnostic.json) reproduced
the failure. The original layer repeated exactly. The bounded version
changed 193,104 of 58,501,120 projected values. The two CPU runs used
2.424444 and 2.927778 core-hours. Cumulative CPU-only use is 10.687778
of 32 core-hours. GPU caption agreement remains a separate result.

The CPU suite passed 437 tests. It skipped two optional trainer tests
that require robomimic. The packaged evidence check also passed.
Earlier results below retain their scope.

## Policy data selection

The [fixed comparison](POLICY_STUDY.md) is complete. The shorter half
scored 13/16 on Lift and 2/16 on Can. A random half scored 10/16
and 5/16. All data scored 9/16 and 1/16. Keep filtering optional.
The consistency rule failed. This result is limited to one state-based
behavior cloning policy on two simulator tasks.

- Trained and reloaded 24 models on local CPUs. All 96 trials and 32
  matched starts passed independent accounting checks. Four extra
  replays reproduced the expected steps and outcomes. The final study
  used 100 of 100 allowed episodes including replays. Two earlier
  pipeline checks used separate seeds.
- [Training masks](POLICY_STUDY.md#use-the-training-masks) loaded in
  robomimic. All 1,080 first and last transition checks passed. The
  [viewer](https://flora-rollout-review.aymanftw.chatgpt.site/#policy)
  separates these simulator measurements from the robot recordings.
- The lightweight suite passed 373 tests. The two skipped policy tests
  passed in the isolated CPU trainer environment, where all 32 focused
  tests passed. All 39 web tests passed. The existing engine identity
  and cumulative GPU and scheduler allocations are unchanged.

## Robot hardware validation

- The first three-card attempt ran out of memory during Captioner generation.
  The CUDA reader passed all 8,184 rows before the failure.
- The four-card pilot passed on a real three-camera cube transfer.
  We verified four segmentation windows, two timed captions, CUDA residency,
  the exported labels and an isolated resume with zero new model calls.
  See [hardware measurements](ROBOT_HARDWARE.md).
- The paired comparison completed three preselected ACT recordings.
  The cache took 283.93 s and the stream took 280.31 s. All 13 model
  inputs and five predictions matched. One run per mode does not prove
  sustained acceleration. Six stages resumed with zero new model calls.
- The [public viewer](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu)
  plays all nine original camera files. It separates the five generated
  descriptions from three published failure outcomes. We verified
  playback, seeking, file checks and downloads without signing in.
- The hardware update passed 343 Python tests and 38 web tests.
  The installed wheel produced the same static build as the checkout.
- This earlier validation closed at 20.129722 of 24 GPU-hours,
  19 of 19 GPU submissions and 5.335556 of 32 CPU-only core-hours.
  All allocations for that study ended. It excluded Rewarder and
  policy training.

## Version 0.5.0 · Recorded rollout walkthrough (historical)

- The [README](OTHER_STUDIES.md#choose-training-data-on-cpu) follows a recorded YAM
  operator takeover. The [CPU script](../scripts/field_demo.py) checked
  189,312 rows. We replayed the browser download and verified the same
  two episodes in LeRobot. All 8,184 selected rows matched the source.
- The [three-camera check](FIELD_MEDIA.md#prepare-a-gpu-annotation-run)
  matched 43 initial windows and 2,752 images at the processor input.
  The initial CPU test used no model weights. See the later GPU checks above.
- Local validation passed 314 Python tests and 35 web tests. The installed
  wheel reproduced the curated selection and Parquet subset byte for byte.
- This update used local CPU only. GPU use then stood at 16 of 16
  submissions and 18.563889 of 24 allocated GPU-hours. No jobs were submitted.

## Physical robot evaluation

Version 0.4.0 covers [100 recorded physical attempts](FIELD_PROTOCOL.md).
The [public inspector](https://flora-rollout-review.aymanftw.chatgpt.site)
opens the reports and local files. Earlier examples remain as tests and
archived evidence. The [release overview](../README.md) lists measured limits.

- [Motion review](FIELD_DATASETS.md) found 23 of 56 YAM takeovers in 193
  windows. Selecting the seven smallest gaps found zero successful folds.
- [Paired outcomes](FIELD_ARENA.md) show eight decisive preferences among
  ten pairs with two failures.
- [Streaming CPU preparation](FIELD_MEDIA.md) measured 1.63× on 12 recordings.
  The 0.4.0 benchmark excluded model execution.
- [LeRobot inspection and curation](FIELD_DATA.md) checked 189,312 rows.
  The CPU reader preserved 8,184 selected rows. No policy training ran.

The full local CPU environment passed 294 Python tests. All 35 browser
component tests passed. An isolated wheel reproduced the field measurements
for folding and tool-rack review byte for byte, and matched the static build.
See [deployment verification](DEPLOYMENT.md) for the anonymous browser test.

This phase used local CPU and existing public datasets only. No job, paid
service or GPU activity was added. The shared allocation totals below stand.
GPU work remains paused. Older phases follow in reverse chronological order.

## Rollout integration phase (historical)

The [rollout release](ROLLOUT_RESULTS.md) adds versioned real trajectories,
explicit clocks and reward selection, robomimic IQL export, a separate Rewarder
worker, and local video review.
The [quickstart](ROLLOUT_QUICKSTART.md) covers the installable workflow.

Real Lift data passed exact checks on 117 transitions. CPU IQL completed 20
optimizer updates, checkpoint reload, and one further update. Two fresh policy
episodes produced 0/2 successes: integration smoke evidence only. The archived
robot replay contains 59 clock-matched frames rendered with OSMesa/llvmpipe.
Native robot captions and Rewarder results remain unavailable. The historical
human example supplies 15 precomputed native captions and editable review history.

At that release, GPU work was paused. The ledger showed **18.563889/24 GPU-hours**
and **16/16 GPU submissions**. CPU-only allocated use is **5.034444 core-hours**,
including the failed CMake setup and successful replay retry. No active jobs or
reservations remain. Measured task storage is about **138.22 GiB**, below the
250 GiB cap, with 1 GiB reserved for release files. See [resource closure](../reports/rollout-resources.json).
No counters were reset and no new GPU inference ran. Native Rewarder and policy
improvement remain unvalidated; the later GPU proposal needs explicit approval
of the pause and submission-limit changes.

## Delivered phase two (historical)

Phase two delivers native preparation acceleration and an annotation, review,
resume, and export workflow. See [the practical results](PHASE2_RESULTS.md) and
[quickstart](QUICKSTART.md). The six-episode comparison measured 1.57× throughput;
the full eleven-episode criterion did not pass because the baseline failed in
the other block. All results and limits follow the [phase-two brief](PHASE2_PROMPT.md).

Phase-two implementation and final workflow reproduction are complete. Source-only selection is frozen in
[`manifests/phase2-native.json`](../manifests/phase2-native.json): eleven new
complete episodes, 726.897933 source seconds, in two counterbalanced blocks.
All eleven original videos passed scheduled CPU preparation with unchanged
bytes, durations, and geometry. This used 132 seconds on four CPU cores.

The selected optimization removes lossless PNG serialization/readback from
human single-view caption preparation and prepares one next request during
generation. A real two-request CPU check measured 17.688 s for the original
path and 7.535 s for direct preparation, with exact processor tensors and
frame/clock/prompt agreement. This is not an end-to-end GPU speedup result.
The GPU compatibility pilot passed: all 45 captions and 65 ordered native model
inputs match the accepted optimized baseline. The accelerated three-episode
subprocess took 836.677 seconds with one load per model and batch size one.
This is not a matched speedup comparison. The profiled baseline recorded about
188 seconds in PNG saving on one development episode, supporting the selected
transport optimization. See [the pilot evidence](../reports/phase2-native-pilot.json).
The scheduled CPU check passed all 45 development caption requests using the exact
native processor, including concurrent tokenizer access. All tensor digests also
match the prior actual GPU Captioner inputs in order. The check loaded no weights
and performed no inference. It used 1,008 allocated seconds on four CPU cores.
See [the preparation evidence](../reports/phase2-preparation-check.json).
The reviewed candidate is `87fff61`; CI passed.

A bounded metadata spill cache repairs the eight-entry reuse limit. Runtime
dependency versions now enter the execution identity. The lightweight
annotation/review/export workflow passed local browser playback, correction,
HTTP, and export checks on real precomputed output. An independent review and
actual CLI tests cover isolated CPU resume verification. The fresh GPU workflow
reproduction also passed. Existing phase-one evidence remains unchanged. Follow [the finite protocol](PHASE2_PROTOCOL.md);
the budget does not reset. One pending profile submission was cancelled before
allocation after a manifest relocation error was found. It used zero GPU time
but consumed one submission. Profiling and the successful pilot shared one
corrected allocation.
The [frozen execution plan](../manifests/phase2-execution.json) admits both
unchanged blocks at 116 minutes each on three GPUs. Their requested 11.6 GPU-hours
plus 1.5 protected reproduction hours fit the 13.748611 hours available at
admission. The three submission slots then available were assigned. The selection and success target
remain unchanged.

The first broader block failed in the previous optimized baseline. Captioner
ran out of GPU memory on episodes 59 and 60. The other three episodes completed
with 65 serialized captions. All five segmentation stages passed. The accelerated
condition did not start. Identical input shapes succeeded elsewhere, so this
does not establish a universal input-size limit or prove allocator fragmentation.
See [the preserved failure evidence](../reports/phase2-block0-failure.json).

All eleven episodes remain counted. The complete eleven-episode paired success
criterion did not pass. The unchanged second block completed all six preselected
episodes in both versions. The new path took 2,246.460 subprocess seconds versus
3,534.320 for the previous optimized path: **1.573284× throughput and 36.438699%
less GPU capacity-time** on the same three RTX 3090 GPUs. All 121 captions and
170 ordered native model inputs match. Independent review confirmed source,
frame, prompt, parameter, placement, runtime, identity, and output agreement.

This is one candidate-first block. It does not replace the failed block or
establish the full-corpus target. The [combined comparison report](../reports/phase2-comparison.json)
retains all eleven episodes, both allocations, the incomplete status, and no
pooled speedup. The two comparison allocations used 7.612500 GPU-hours,
including the failed baseline work.

Final reproduction passed with 45 captions and 65 ordered model inputs matching
the pilot and accepted baseline. The isolated CPU resume reused six stages with
zero new attempts, preparation, or model calls. Status and all 45 exported records
match the saved checkpoints. Independent artifact review passed. See
[the reproduction report](../reports/phase2-reproduction.json).

Final aggregate accounting: **18.563889 GPU-hours used**, zero reserved, and
**16 of 16 GPU submission slots used**. CPU-only use is 4.274444 core-hours.
All 22 parent allocations are reconciled. No project job remains active.
Recorded storage is about 130.85 GiB under the 250 GiB cap. See
[phase-two resource closure](../reports/phase2-resources.json). The submission
limit is exhausted; no more GPU experiments are permitted within this envelope.

## Delivered baseline (historical)

The native batch-one research release is implemented and independently verified.
It follows planning commit `459f49d`. See the [final report](FINAL_REPORT.md) for
the delivered scope, measured results, reproduction commands, and limits.
The installed WATcloud skill and account reference were read. Current SSH,
account association, scheduler, and storage access were checked. No old expiry
notice was treated as a current failure.

The user approved changing the project storage headroom check to available
space >=120% of remaining planned new writes. The 250 GiB project cap is
unchanged. This replaces the original whole-filesystem 20%-free rule; it is a
project policy choice, not a cluster quota change.

- Native stage adapter, placement guard, decoded-frame cache, resumable store,
  staged engine, resource ledger, and evaluation functions are implemented.
- Local tests exercise actual synthetic video decoding and native frame planning.
- CPU preparation completed. Pinned model files total 129,079,719,871 bytes.
  The preparation allocation used 2.752222 CPU core-hours. All required assets
  and the isolated Linux environment are present.
- Framework GPU test passed on one RTX 3090 using PyTorch 2.11.0+cu128.
  The numerical BF16 result was correct. The allocation completed in 41 seconds.
- Native TempSeg passed on three development episodes after the diagnostic
  serialization fix. The job completed in 395 seconds, used one RTX 3090,
  and retained one model across 45 generated segments. All checkpoint
  signatures passed verification. Peak GPU allocation was 18.353 GiB.
- The earlier failed allocation is retained and counted. See
  [the successful measurement](../reports/native-tempseg.json) and
  [the earlier failure](../reports/tempseg-initial-failure.json).
- Gate C passed. Captioner completed all three initial development episodes and
  serialized 45 nonempty captions on three same-node RTX 3090 GPUs. The 1,276
  second allocation completed with exit code zero. One model instance served
  all three episodes. Native parameter checks and GPU residency passed.
  See [the end-to-end evidence](../reports/native-end-to-end.json).
- The adaptive protocol and task-separated split are frozen. All three exact
  development/final videos passed preparation with original bytes and clocks.
- Native development AI reference review is complete. Temporal micro F1 is
  0.6118; joint temporal/AI reference-event micro F1 is 0.0941. This three-episode
  development result does not measure held-out or visual accuracy.
  See [the reference review](../reports/native-reference-review.json).
- The CPU-only resume check passed on an isolated state backup. It resumed all
  six stages with zero fresh attempts and no model-load or generation events.
  Request identities, stage artifact hashes, and original evidence were unchanged.
- CPU caption-pair preparation and ordered replay passed. This does not admit
  GPU batching. See [the CPU preparation report](../reports/caption-batch-cpu-preparation.json).
- Controlled native performance is measured. Adaptive development is complete;
  held-out adaptive quality remains unvalidated.
- The first native benchmark was stopped after the reference path failed a later
  Captioner placement check. Its successful and failed work is preserved.
  A bounded two-episode diagnosis reproduced the rejection and recorded a typed
  fatal-load failure. Local tests verify that later fresh stages are blocked.
  The model object was released, but unused allocator reserve remained on two
  GPUs. The capacity check omitted that owned cache.
  See [the diagnostic evidence](../reports/native-lifecycle-diagnosis.json).
- The corrected capacity check passed a fresh two-episode native reload test.
  Both TempSeg and Captioner loaded twice. All 30 captions, segment boundaries,
  and native input audits exactly matched the prior Gate C outputs. Actual model
  placement was unchanged, and the check retained 4 GiB headroom per GPU.
  The allocation completed in 916 seconds and used 0.763333 GPU-hours.
  This validates repeated loading for this configuration. It does not establish
  benchmark speedup or adaptive quality.
  See [the reload verification](../reports/native-reload-verification.json).
- The full native benchmark passed independent review on three same-node RTX 3090
  GPUs. Optimized execution took 1,328.397 subprocess seconds versus 1,487.463
  for reference: 10.694% less wall time in one ordered trial. All 45 captions and
  native inputs matched. All three cache-only resume checks passed. The optimized
  retained-frame cache stayed within 256 MiB. See
  [the measurements and limits](NATIVE_BENCHMARK.md).
- Adaptive development completed all 21 items. Compact used 7.942% less
  interval-policy time than native and produced the same seven captions.
  Two blinded AI reviews gave every policy 3/7 reference-event agreement.
  The frozen rule selected compact as the fixed comparator.
- Final adaptive evaluation was not admitted. The unchanged conservative
  projection is 117.693 minutes, above the frozen 90-minute limit. No final
  inference ran. Targets and rules remain unchanged; quality is inconclusive.
  See [the adaptive results and limits](ADAPTIVE_RESULTS.md).
- The bounded batch calibration completed three generation calls. Both batch
  captions matched native singles and Gate C. Peak reserved memory left only
  0.37–0.46 GiB per GPU, below the predeclared 2 GiB reserve. Stress and collector
  tests were skipped; no batch admission was written. Native batch size one
  remains the default. See [the calibration result](BATCH_CALIBRATION.md#gpu-calibration-result).
- The protected final reproduction passed. All three original episodes completed
  in fresh state, with 45 captions and all 65 model inputs matching the optimized
  benchmark and Gate C. The isolated CPU resume reused six stages with zero
  new attempts, preparation, model loads, or generation. Original evidence
  remained unchanged. Independent engine and native reviews passed.
  See [the reproduction evidence](../reports/final-reproduction.json).

## Delivered phase-one resource closure (historical)

- GPU-hours used/reserved: 8.773056 / 0 of 24, including failed allocations.
  The stopped benchmark used 0.639167 GPU-hours. The diagnosis used another
  0.554167 GPU-hours, and the successful reload used 0.763333 GPU-hours.
  The successful full benchmark used another 3.5 GPU-hours.
  Adaptive development used 0.715833 GPU-hours.
  Batch calibration used 0.138333 GPU-hours.
  Final reproduction, including its CPU-only resume, used 1.131667 GPU-hours.
  All completed allocation outcomes are reconciled.
- GPU submissions and reservations: 11 of 16.
- CPU-only core-hours used/reserved: 3.007778 / 0 of 32.
- All 15 parent allocations are reconciled: 12 completed, two failed, and one
  was cancelled during diagnosis. No project jobs or reservations remain.
- The final reproduction fulfilled its protected allowance. Unused reserved
  time is released and is not counted as allocated use.
- Combined measured remote and local project storage is about 130.13 GiB,
  below the 250 GiB cap. See [the resource closure report](../reports/resources.json)
  for exact totals, measurement times, and CPU accounting boundaries.
- A durable coordinator marker and private operational ledger are established.

## Historical phase-two follow-up

Use the quickstart to inspect the precomputed example or annotate supported
videos in a prepared environment. Review generated labels before research use.
The phase-two finite run plan is complete. Further hardware or workload experiments
need a new explicit resource decision; this release does not reset the ledger.
The original adaptive experiment and its inconclusive result remain unchanged.

Private records retain exact job IDs, connection settings, output paths, skill
hashes, and scheduler output. Public reports contain sanitized measurements.
