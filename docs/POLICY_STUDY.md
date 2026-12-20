# Does selecting shorter demonstrations improve a robot policy?

## Result

**Keep longer demonstrations available.** The shorter half led on Lift.
A random half led on Can. This comparison did not show that a duration
filter reliably improves the policy.

| Task | All 270 | Random 135 | Short 135 | Short vs All | Short vs Random |
|---|---:|---:|---:|---:|---:|
| Lift | 9/16 | 10/16 | 13/16 | 6 gains, 2 losses | 3 gains, 0 losses |
| Can | 1/16 | 5/16 | 2/16 | 2 gains, 1 loss | 2 gains, 5 losses |

A gain means Short succeeded where the other policy failed from the
same start. The same number of training updates went to every policy.
[Open the paired replays](https://flora-rollout-review.aymanftw.chatgpt.site/#policy)
or download [all 96 trials](../reports/policy-results.json),
[replay positions](../reports/policy-replay.json) and
[training loader checks](../reports/policy-loader.json).
The [original protocol and code](https://github.com/sabdulmajid/batch-inference-robotics/tree/fa1a0ae10da7e8dc662bac01e6545c1b7986b106)
were public before the final runs.

| Training seed | Lift All | Random | Short | Can All | Random | Short |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 4 | 3 | 4 | 0 | 1 | 2 |
| 22 | 4 | 2 | 3 | 0 | 2 | 0 |
| 33 | 1 | 2 | 2 | 0 | 1 | 0 |
| 44 | 0 | 3 | 4 | 1 | 1 | 0 |

Each cell gives successes out of four. All four net gains over All on
Lift came from the seed-44 group. Each group has different test starts,
so we cannot isolate the effect of initialization. Both Can successes
for Short came from the seed-11 group. The replay shows its first trial.
From that start, Short placed the can in 153 steps. All timed out at
500. The other 15 starts matter just as much. Short beat All in only
two of four groups on Lift and one on Can. It beat Random in three
groups on Lift and one on Can. The fixed decision rule failed.

**What changed in the training data?** Short retained 9,761 of 28,172
transitions on Lift and 19,369 of 56,186 on Can. Random retained
14,087–14,526 and 27,202–29,048 respectively. Short increased the share
of demonstrations from the dataset's two most proficient operators.
They supplied 90/270 training demonstrations per task and 73/135 of
Short on Lift and 74/135 on Can. The selection also repeats individual
transitions more often under the fixed training budget. This experiment
cannot separate those effects. It provides no evidence about FLORA
labels, LeRobot field recordings, physical deployment or other policies.

**Checks.** Two local CPU workers finished in 405.63 s for Lift and
528.72 s for Can, including setup and evaluation. Both exited successfully.
All 24 checkpoints reloaded. All 32 starts were unique and matched across
conditions. No trial was excluded. A separate 19.75 s verification run
reproduced both pairs of outcomes and step counts. Local timings include
CPU contention. The official loader
read all four seed-11 masks. All 1,080 first and last transition checks
matched the source actions and state after conversion to float32.

## Fixed comparison

Compare two [robomimic multi-human datasets](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)
with one policy family. These are human demonstrations in simulation.
Lift requires raising a cube. Can requires moving a can into its target bin.
Shorter successful recordings may contain fewer pauses or corrections.
They can also omit useful recovery actions. Duration is a hypothesis about
training value. It is not a quality label.

Use [pinned low-dimensional v1.5 files](https://huggingface.co/datasets/robomimic/robomimic_datasets/tree/74fa018461f479cd9fd15b924a16103012096203/v1.5)
and the [fixed settings](../configs/rl/policy-study.json). Each task has 300
demonstrations. Leave 30 validation demonstrations unused. Each of the 270
training demonstrations reaches positive reward at least once. One Can
demonstration ends at zero. Keep it eligible under the same rule as the rest.

| Condition | Training demonstrations per task |
|---|---|
| All | All 270 |
| Random | 135 sampled without replacement, 15 per starting area |
| Short | 135 with fewest recorded steps, 15 per starting area |

Group initial object positions by X rank into thirds. Within each third,
group Y rank into thirds. This gives nine groups of 30. Use world X and Y
from the first object vector at indices 0–1 for Lift and 7–8 for Can. Break
ties by numeric demonstration ID. Draw random controls in group order with
NumPy default_rng(training seed + 100000) from numerically sorted IDs.
Only training records determine membership. Do not use skill labels,
rewards, validation examples, captions or simulator outcomes for selection.
Report step counts and operator group composition as diagnostics only.
Matching locations and episode counts does not match every difficulty
factor, operator, orientation or number of unique transitions.

## Training and decision rule

- Train [robomimic behavior cloning](https://robomimic.github.io/docs/introduction/implemented_algorithms.html)
  on CPU. The policy learns to predict the human action from the current
  end effector position and quaternion, gripper positions and object state.
  No images, future states, rewards or human skill labels enter the network.
- Use two 256-unit ReLU layers, tanh output, seven actions, no normalization,
  mean squared error and Adam at 0.001. Train four times per condition with
  seeds 11, 22, 33 and 44. Pair initialization within seed. Draw 100 steps
  uniformly with replacement from the selected transitions for each of
  10,000 updates. Use a separate random stream seeded at training seed
  + 200000. Each condition sees one million draws per seed. Keep only the
  last checkpoint. Load it into a fresh actor and check its prediction.
- For each seed, run four new starts for each condition. Use consecutive
  seeds 71000–71015 for Lift and 72000–72015 for Can in training seed order.
  Match simulated state, geometry, mass and policy observations by hash.
  Use the native simulator task success flag within 500 actions. Stop at
  first success. Count timeouts as failures. Missing trials, unmatched
  starts or execution errors invalidate the full comparison. No reselection.
- Primary outcome is successes out of 16 per condition per task. There are
  96 trials, 32 matched starting states and four training seed groups per
  task. Count gains, losses and ties against each control. Call a result
  directionally positive only if Short beats each control on both tasks
  in total and in at least three of four seed groups for each comparison.
  Otherwise report mixed or inconclusive evidence. Never pool away a task.
  Even four wins in four independent seed groups give a minimum one-sided
  sign-test probability of 1/16 under equal odds. This is exploratory.
- The native Can reset supplies zeros in the first seven relative pose
  fields at the initial observation. None of the 270 Can training starts
  had that pattern. Keep the native reset in all conditions. The absolute
  object position used for grouping is available.
- Two separate pipeline checks used seed 999, simulator seed 777 and
  400 updates. Both timed out at 500 actions. Exclude them from the test.
  They measured 0.41–0.48 seconds per 400 updates and 3.03–4.71 seconds
  per timeout. Estimated serial training and simulation take about 12
  minutes before setup. Limit local work to two single-thread workers
  for at most one hour each. No scheduler or GPU use.

## Use the training masks

Work from this checkout with Python 3.11 and uv. Use a fresh directory.
These commands use the [robomimic multi-human collection](https://huggingface.co/datasets/robomimic/robomimic_datasets)
at its pinned revision. Keep the original files locally. Check the two
hashes against [the study settings](../configs/rl/policy-study.json).
The training command rejects other hashes.

```sh
uv venv .venv-policy --python 3.11
. .venv-policy/bin/activate
uv pip install numpy==1.26.4 h5py==3.12.1
D=.local/policy
mkdir -p "$D"
REV=74fa018461f479cd9fd15b924a16103012096203
BASE=https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve
for t in lift can; do
  curl -fL "$BASE/$REV/v1.5/$t/mh/low_dim_v15.hdf5" -o "$D/$t.hdf5"
  python -c 'import hashlib,json,sys,pathlib as p
plan = json.loads(p.Path("configs/rl/policy-study.json").read_text())
with open(sys.argv[2], "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != plan["tasks"][sys.argv[1]]["sha256"]:
        raise SystemExit("Dataset hash mismatch")' "$t" "$D/$t.hdf5" || break
  python scripts/policy_select.py --dataset "$D/$t.hdf5" --task "$t" \
    --seed 11 --out "$D/loader/$t"
done
```

Inspect `selection.csv` for step counts, starting areas and selection
decisions. `selection.json` records hashes and episode IDs.
`selected.hdf5` is a new copy. The original masks remain intact.
Use `train.hdf5_filter_key` set to `bir_short`, `bir_random` or `train`
on this copy. Set `train.hdf5_validation_filter_key` to `valid` only
when validation is enabled. Each export needs a new output directory.

Use only trusted HDF5 files in these two low-dimensional profiles with
complete, disjoint train and validation masks. The tool assumes one task
and a constant control rate per file. It does not establish success or
detect a recording that ends early. Inspect those cases first. For other
counts it keeps half per group rounded down. A random selection can
overlap the short selection. Use [the LeRobot workflow](FIELD_DATA.md)
for LeRobot v3 data.

## Reproduce the study

Continue in the same shell on CPU. We tested macOS arm64 with Python
3.11.12. See [Linux build dependencies](TRAINER_INTEGRATION.md#install-the-isolated-cpu-profile)
for the CPU PyTorch wheel and compiler setup. Use the original files for
training. The runner regenerates the same masks in memory for each seed.
The loader check verifies the separate files for seed 11.

```sh
uv pip install cmake==3.31.6
uv pip install -r configs/rl/requirements-cpu.txt
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
for t in lift can; do
  python scripts/policy_check.py --dataset "$D/$t.hdf5" \
    --selection "$D/loader/$t" --out "$D/$t-loader.json"
  python scripts/policy_study.py --dataset "$D/$t.hdf5" --task "$t" --out "$D/run-$t"
done
python scripts/policy_report.py --data "$D" --runs "$D" --out "$D/results.json"
python scripts/policy_replay.py --data "$D" --runs "$D" --out "$D/replay.json"
```

Each run directory keeps 12 local inference checkpoints and trial records.
Keep partial directories for diagnosis. Use a fresh path for any new run.
The report checks training membership, source, code, plan and checkpoint
hashes. It checks starting observations and model predictions across
conditions. Numerical results may vary with platform and dependencies.

The replay command executes four verification runs. It loads the first
All and Short pair per task. Each must reproduce the starting hash, outcome
and exact step count. These runs contribute no extra successes to the test.
The viewer plots projected gripper and object positions sampled at 20 Hz
and rounded to millimeters. It omits one horizontal axis. Success comes
from the simulator. The plotted points are neither camera footage nor a
substitute for the simulator checks.
