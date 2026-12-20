# Does selecting shorter demonstrations improve a robot policy?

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
