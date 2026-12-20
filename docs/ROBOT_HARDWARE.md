# Physical robot hardware validation

## Scope and decision rules

Use the v0.5.0 inference code. Keep the original FLORA source, model revisions,
precision, frame sampling, camera order, prompts and decoding settings. Use one
request at a time. Do not train or score a policy.

1. Recheck the [CPU inputs](FIELD_MEDIA.md) and the [YAM selection](FIELD_DATA.md)
   on the target system. Use the same LeRobot 0.7.1 reader with CUDA tensors.
   Require every value in all seven columns of 8,184 rows in episodes 36 and 52
   to match the CPU source. Check channel minima and maxima on the GPU.
2. Run the framework check on all three RTX 3090s. The full Captioner requires
   at least three 24 GiB devices. Run the first pinned ArmnetBench cube transfer
   recording, ACT attempt 3, through the new three-camera path. Require native
   TempSeg and Captioner, all parameters and nonempty buffers on CUDA, valid
   intervals, exported text and an isolated resume with zero fresh attempts.
3. If measured time permits, run a fresh matched comparison of the released
   decoded-frame cache (`optimized`) and the streaming adapter (`robot-stream`).
   Fix the ordered sample before the pilot. Use cube transfer 3, lamp door 3
   and candle insertion 4, in that order. Take the longest prefix that fits
   the remaining allocation budget with 25% time margin. Estimate each run by
   charging the entire pilot cost per recording. Do not choose by output.
   Compare actual model inputs, intervals, text and placement. If a stage
   fails, retain its denominator. Do not substitute a successful episode.

Time each fresh command separately, including initialization, source checks,
decoding, inference and serialization. Report GPU capacity cost as elapsed
seconds times allocated devices. Count the entire scheduler allocation,
including validation overhead, toward the project limit. Keep reader
verification and resume outside the annotation timings. Report the observed
ratio only for complete matched work. One order cannot isolate file-cache
effects. No minimum speedup is presumed. These checks establish execution
and agreement. They cannot establish annotation quality or policy success.

## Budget

Carry forward 18.563889 GPU-hours and 16 submissions. Reserve up to three
additional submissions for hardware validation only, with one active job.
Keep the 24 GPU-hour total. Protect 1.5 GPU-hours and one submission for
the fresh reproduction until the pilot establishes its cost. End after
verification. No new paid compute or external inference.
