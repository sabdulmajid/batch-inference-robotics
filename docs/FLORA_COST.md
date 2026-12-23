# Three GPUs or four for robot video annotation?

This protocol fixes the comparison before new inference. A lab with three
24 GiB cards wants to know whether it can run the full workload and how
much GPU time each completed video minute requires.

## Work and controls

Use all [12 ACT attempts](../manifests/field-media.json) in manifest order.
The 36 camera files cover **448.4 seconds** of robot activity. Count time
once per attempt. Report the [three previously captioned recordings](FLORA_MEMORY.md)
(84.45 s) and the nine additional recordings (363.95 s) separately. All
12 have CPU preparation evidence. No replacements, shorter cuts, tuned
prompts or removal of failures.

| Deployment | Same-node RTX 3090s | Captioner placement headroom per card |
|---|---:|---:|
| B · `robot-bounded` | 3 | 4 GiB |
| A · `robot-stream` | 4 | 8 GiB |

These are the two working placements from the earlier studies. We measure
the combined deployment choice. The comparison cannot isolate windowing
alone. Use the same engine revision, pinned Linux environment, BF16/FP32
weights, CUDA allocator settings, streaming reader, frame plans, prompts,
decoding and batch size one. Request expandable segments in both arms.
Capture placement before generation. Load TempSeg once and Captioner once
per fresh process. Save device peaks, utilization samples and load times.

## Decision rule

1. Run B then A, one separate allocation per deployment. Check the parent
   state and all artifacts. Keep every failure in the results. Run the
   other deployment even if one runs out of memory, unless a shared defect
   makes it unsafe or uninformative.
2. Require 12 complete attempts per run. Compare ordered model input
   digests, intervals, processing plans and exact caption text. Check the
   original three against the published four-card reference. Verify a CPU
   resume of all 24 stages with no new attempts or model calls.
3. If both deployments pass the content checks and measured costs fit,
   repeat in the order A then B regardless of which used less GPU time.
   The final B is the fresh reproduction. Otherwise stop the comparison,
   diagnose and disclose the failure. Do not spend a repeat to replace
   an unfavorable result. Keep the existing release allowance protected
   until the final run or closure.
4. For each run divide **allocated GPUs × allocation seconds** by
   **448.4 / 60**. This includes startup, loading, annotation, export,
   verification, CPU resume and allocated idle time. Exclude queue time.
   Separately report process wall time from launch through shutdown.
   Keep incomplete costs in the ledger and show coverage. Do not compute
   savings on partial or mismatched work.
5. Show both pair results and aggregate allocated GPU-seconds over equal
   work. Three cards cost less GPU time if their elapsed allocation is
   below four thirds of the four-card time. Report a repeatable saving
   only if both pairs show it. Identify reversals. Two pairs cannot
   establish a population estimate. No dollar, caption accuracy or
   policy performance claims follow from this comparison.

## Sizing and stopping

The [four-card pilot](ROBOT_HARDWARE.md) used 524 s including 49.551 s
generating. The slower of the two previous complete bounded processes
spent 136.385 s generating on 84.45 s of video. Scaling that component
by duration, adding 60 s for other work and 25% margin gives an estimate
of 1,573.3 s. Request 30 minutes per run. The first pair can use at most
3.5 GPU-hours. Protect 1.5 GPU-hours and one slot for the final B. Recheck
the ledger and measured cost before the second pair. Four runs request
at most seven GPU-hours. Stop if the request cannot fit. Keep all prior
charges. No model or scheduler work is needed to inspect the saved data.

## Reproduce one condition

Use the [native environment](QUICKSTART.md#prepare-the-native-environment-and-hardware)
and [verified camera files](FIELD_MEDIA.md#reproduce-from-the-repository-root).
Run from the same revision in a fresh authorized allocation. Set `D` to a
new directory. For A replace the first line with `MODE=robot-stream N=4 HEADROOM=8`.

```sh
MODE=robot-bounded N=3 HEADROOM=4
set -eu
mkdir "${D:?choose a fresh output directory}"
export PYTHONPATH="$PWD/src:$PWD/scripts"
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
export PYTORCH_ALLOC_CONF=expandable_segments:True
python scripts/framework_smoke.py --output "$D/framework.json"
python -m bir.cli source-check --source "$FLORA_SOURCE" > "$D/source.json"
python scripts/field_sample.py --cost-panel --output "$D/inputs.jsonl"
python -m bir.cli inspect --source "$FLORA_SOURCE" --manifest "$D/inputs.jsonl" > "$D/inspect.json"
python scripts/field_gpu_run.py --record-placement --source "$FLORA_SOURCE" \
  --manifest "$D/inputs.jsonl" --gpus "$N" --condition "$MODE" \
  --captioner-headroom-gib "$HEADROOM" --run-dir "$D/$MODE" --output "$D/$MODE.gpu.json"
python -m bir.cli status --run-dir "$D/$MODE" > "$D/$MODE.status.json"
python -m bir.cli export --run-dir "$D/$MODE" --output "$D/$MODE.jsonl"
python scripts/field_native_check.py --cost-panel --run-dir "$D/$MODE" \
  --export "$D/$MODE.jsonl" --gpu-report "$D/$MODE.gpu.json" --output "$D/check.json"
python scripts/verify_workflow_resume.py --cost-panel --python "$(command -v python)" --code-root "$PWD" \
  --source-root "$FLORA_SOURCE" --manifest "$D/inputs.jsonl" --condition "$MODE" \
  --captioner-headroom-gib "$HEADROOM" --state-dir "$D/$MODE" --output-dir "$D/resume"
```

Keep raw logs, local paths and device maps private. Verify the placement
file digest against the GPU receipt, and the residency digest against
each completed episode. Check allocation time and exit status separately.

## Compare saved receipts on CPU

For each verified run, create a JSON object with the exact engine
`code_commit`, the full `check.json` under `fresh`, and the isolated CPU
receipt under `resume`. Keep only its status, return code, elapsed seconds,
resumed stage count, new model call and attempt counts, and original
evidence check. Add the final scheduler parent under `allocation`. Include
`gpu_count`, `cpu_count`, `elapsed_seconds`, `restart_index`, `state` and
`exit_code`. Exclude private identifiers. The comparator rejects incomplete
receipts. It writes differences before exiting on a content mismatch.

```sh
python scripts/field_cost_compare.py --runs b1.json a1.json a2.json b2.json --output comparison.json
```

For the initial pair supply only `b1.json a1.json` and a different output
path. Each report must come from a distinct GPU process.
