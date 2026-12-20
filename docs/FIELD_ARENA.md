# RoboArena paired policy review

A binary success flag hides differences between attempts that both fail or both
succeed. This check counts how often a human preferred one attempt in those
sessions. It also compares preferences with graded task completion.

## What the binary score missed

In **10 of 15 sessions**, both policies failed by the recorded binary measure.
The evaluator still chose one attempt in **8 of those 10**. In the other five
sessions, exactly one policy succeeded. Across all sessions, the evaluator
chose the attempt with higher partial success in all 13 decisive comparisons.
Two preferences were ties. These ratings come from the same evaluation.
Their agreement cannot validate a separate model.

The 30 attempts cover 10 policy labels and 11 distinct matchups. Each matchup
occurs only once or twice. Use the shared failure cases to inspect progress
before failure. A preferred failure still counts as a failure.

## Source and selection

We use the [RoboArena July 17, 2026 snapshot](https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026/tree/7931db81f3f6a48a3245427f7213a4c461f92ccc)
and its [benchmark paper](https://arxiv.org/abs/2506.18123). The source marks
the dataset MIT. This analysis reads human ratings from recorded physical robot
attempts. It runs no policies or visual models.

The [frozen manifest](../manifests/field-arena.json) fixes the dataset revision,
source checksums, sample and metrics. Read the pinned Hub tree in ascending
session UUID order. Exclude the previously inspected session listed in the
manifest. Stop at 15 sessions with exactly two distinct indexed policies A and
B, one task, a valid preference and both success measures. The first 17
entries supply these 15 pairs. Two sessions with seven attempts each fall
outside the paired design. The prior case falls outside this prefix. No
selection depends on who won or on how close the scores are. Missing or
unexpected source records stop reproduction.

## Reproduce

Use Python 3.11 or newer with the project's PyYAML dependency and curl. From the
checkout root, use a private cache. The source metadata contains personal
fields and free text. Keep that cache out of Git.

```bash
mkdir -p .local/field-arena
python scripts/field_arena.py --fetch --output .local/field-arena/results.json
cmp .local/field-arena/results.json reports/field-arena.json
python -m pytest tests/test_field_arena.py -q
```

The script checks every SHA-256 before parsing. Omit `--fetch` to use only
the cache. Use a new output name on each run. The [public report](../reports/field-arena.json)
retains public session IDs, policy labels and numerical outcomes. It omits
evaluator identity, location, feedback, task text and timestamps.

## Interpretation

- **Preference** counts direct selections by the human evaluator. A tie gives
  neither policy a win. A and B in `rows` are session-local letters.
  `comparisons` sorts policy names first so swapping sides cannot reverse a
  result. Read the count of shared sessions with each pairing.
- **Binary success** is the source's 0 or 1 label per attempt.
  `binary_tied_decisive` counts sessions with the same binary result and a
  decisive preference.
- **Partial success** is the source's graded completion from 0 to 1.
  `partial_vs_preference` puts preference ties in their own category first.
  It then counts tied completion scores, agreement with the higher score and
  preference for the lower score.

Task difficulty and opponents differ across policies. A shared session does
not ensure identical resets. Multiple sessions may share operators or sites.
Use these descriptive counts to choose pairs for investigation. They cannot
support a population ranking, identify a cause of failure or estimate model
accuracy against independent raters.
