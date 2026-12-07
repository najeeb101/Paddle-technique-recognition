# Scoring sensitivity trial — 7 December 2026

## Scope

The only scoring behaviour changed is `SOFTNESS = 2.0` to `1.75` in `padel/scoring.py`. Detection, quality gates, feature definitions, reference files, DTW, temporal weights, aspect aggregation, and the overall 50% mean / 50% weakest-two combination are unchanged. No extra rejection rule or UI panel was added.

Recovery commit: `0d9a4c0f2197e425753f5e080f03f1e1500db33e`, tag `before-scoring-tuning-2026-12-07`. The tag identifies the version before this trial.

## Comparison method

Four candidates were compared using the same extracted poses, detected window and reference: original uniform softness 2.0; uniform 1.75; uniform 1.5; and 1.5 only in the existing action interval with 2.0 elsewhere. The final analyser was then run with its new default on all 14 files. Its selected windows, tracking quality, confidence and acceptance decisions matched the baseline.

The sample includes three normal clips per stroke type, three intended-error clips per stroke type, plus two additional high-baseline forehands from the intended-error recording to examine the upper end of the scale. Normal and intended-error are recording conditions, not expert quality labels. Multiple clips come from the same player/recordings. This is a controlled sensitivity check, not independent coaching validation.

## Why 1.75

Uniform 1.5 reduced the sampled normal scores by about 8–12 points. A change to 1.75 gives a smaller first adjustment (3.1–5.2 points in these six normal files), while increasing penalties on non-matching measurements. High-baseline examples of 91.9 and 95.1 became 89.8 and 93.8. This does not establish that the higher scores correspond to correct technique.

The alternative that changes softness only near the action adds a phase-dependent policy and did not demonstrate enough advantage here to justify that additional rule. Changing one constant keeps the effect easy to inspect and reverse.

## Recorded before/after scores

| Clip label | Original 2.0 | Trial 1.75 | Compared 1.5 | Compared action-only 1.5 |
|---|---:|---:|---:|---:|
| forehand / normal / segment 1 | 86.2 | 82.6 | 77.5 | 81.5 |
| forehand / normal / segment 6 | 88.6 | 85.5 | 81.1 | 84.6 |
| forehand / normal / segment 10 | 87.2 | 83.8 | 78.9 | 82.7 |
| backhand / normal / segment 1 | 83.6 | 79.4 | 73.5 | 77.8 |
| backhand / normal / segment 5 | 79.1 | 74.5 | 68.6 | 73.2 |
| backhand / normal / segment 10 | 76.7 | 71.5 | 64.6 | 70.6 |
| forehand / intended error / segment 1 | 86.3 | 82.8 | 77.9 | 82.0 |
| forehand / intended error / segment 2 | 91.9 | 89.8 | 86.7 | 89.2 |
| forehand / intended error / segment 3 | 95.1 | 93.8 | 91.8 | 93.6 |
| forehand / intended error / segment 6 | 85.0 | 81.1 | 75.8 | 80.4 |
| forehand / intended error / segment 7 | 85.9 | 82.3 | 77.3 | 82.0 |
| backhand / intended error / segment 1 | 89.0 | 86.2 | 82.2 | 85.4 |
| backhand / intended error / segment 6 | 84.5 | 80.7 | 75.5 | 80.0 |
| backhand / intended error / segment 12 | 82.3 | 78.2 | 72.6 | 76.9 |

All 14 selected files produced a score before and after. The six normal files averaged 83.6 before and 79.5 after. This score decrease is not itself evidence of improved validity.

## Limits and next review

The intended-error group does not consistently rank below the normal group in this sample. A lower softness can change score sensitivity without fixing reference noise, timing alignment, interpolation, or missing unmeasured aspects of technique. Review whether the affected aspect changes appropriately in visually checked matched cases; do not optimise settings just to force folder labels into an expected order.

The original score regression snapshots remain unchanged and are checked explicitly with `softness=2.0`. Comparison-curve reproduction uses the actual default constant. Added tests check that exact reference matches stay at 100, small variations stay high, and a sustained deviation receives a stronger penalty without changing the measured deviation or coverage.

To reverse only the scoring trial, restore `SOFTNESS = 2.0`. The full pre-trial system is recorded by the recovery commit/tag. No footage or pose caches from this sensitivity check belong in the repository.
