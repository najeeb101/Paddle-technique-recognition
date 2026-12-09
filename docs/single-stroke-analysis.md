# Single-stroke clip analysis

The app accepts a clip containing one intended forehand or backhand and returns zero or one scored
stroke. A future continuous-video splitter can call the same analyser per segment. Multiple speed
peaks are motion evidence, not multiple scored swings. No compulsory preparation or follow-through
phase or automatic stroke-type classifier has been added. Backhands can use the optional
visible-ball timing cue described below; forehands retain their existing motion-only path.

## Observation and gap handling

`prepare_keypoints` retains an observed mask and a short-interpolation mask. Confidence below 0.3 is
missing. The interpolation limit is 0.1 seconds (three frames at 30 fps), and unbounded/edge gaps stay
missing. A very large isolated coordinate that jumps out and immediately back is marked missing
before smoothing; otherwise smoothing can turn a one-frame error into sustained apparent movement.
The original measurement arrays are not modified.

Speed smoothing is performed separately on finite runs. Only bounded speed gaps up to 0.1 seconds
are filled. Longer gaps are neither connected by a velocity difference nor smoothed across.

## One main movement

`single_stroke.select_stroke` uses body-relative wrist speed, elbow speed as an independent backup,
and a small optional shoulder-line-motion contribution. It does not access the professional reference,
score the candidates, require all signals to peak together, or use a good/bad-posture threshold.

Initial heuristics, to evaluate on more footage:

- Background activity is the tenth percentile; the high threshold is max(2, twice background), in
  body-size-normalised units. The lower boundary threshold is max(0.4, min(1.5 times background,
  half the high threshold)). This does not require a lengthy idle period in a compact clip.
- Elbow speed is scaled by 1.5 to supply support when the wrist is hidden. Brief quiet pauses up to
  0.12 seconds can join an episode, provided arm-motion measurements exist throughout the pause.
- Episodes need movement in at least three samples (or 0.08 seconds at higher frame rates), not a
  single coordinate spike. A short-neighbourhood average must exceed the high threshold.
- Integrated activity above the lower threshold ranks episodes. Shoulder-line movement contributes
  at most 15 percent extra support; it is not required. If a second separated episode has at least
  75 percent of the strongest episode's support, the clip is reported as unclear.
- The provisional main-action anchor is the strongest supported short neighbourhood. The selected
  episode's competing peaks are checked for an uncertain joint reacquisition as described below.
  The final anchor remains approximate motion evidence, not verified ball contact. Context extends
  by 0.1 seconds around the active episode, capped at 0.7 seconds on either side of the final anchor.

### Uncertain reacquisition peaks

A wrist can disappear during the forward action and return during recovery with an exaggerated or
uncertain movement estimate. Previously, that later peak could replace the actual hitting movement
within the same episode. Selection now receives the observed mask and records supported local peaks
inside the chosen episode before finalising the anchor. Episode ranking itself is unchanged.

The correction is deliberately limited:

- A joint must have returned after a bounded missing run longer than 0.1 seconds. Initial acquisition
  at the start of a clip and short filled gaps do not trigger this rule.
- A candidate's neighbourhood (about 0.1 seconds either side) must overlap the first 0.15 seconds
  after that return, and its median directly observed joint confidence must be below 0.5.
- Only that joint's movement contribution is multiplied by its local observed confidence. The
  other arm signal remains available. These confidence values are supporting detector evidence,
  not calibrated probabilities of correct tracking and not deductions from technique scores.
- Only when the original winning peak has such a reduced joint does the selector reconsider its
  competitors using this adjusted support. Otherwise it keeps the original anchor exactly. It
  does not globally choose the most visible movement or always choose the earliest peak.
- The winning support must still exceed the existing high threshold. If no supported peak remains,
  the clip is unclear rather than forced to produce a hit. Existing scoring-coverage checks then
  apply independently to whichever action was selected.

This is a conservative guard against a particular uncertain-return failure, not a semantic classifier
of forward swing versus recovery. Well-tracked recovery can still be a difficult case. No compulsory
preparation or follow-through, fixed image direction or professional-score-based choice is used by
this guard. It cannot prove the precise physical collision time.

Diagnostics include `initial_contact_frame`, `contact_candidates` with original/adjusted supports
and reduced joint indices, `contact_refined`, and `selected_contact_frame`. Episode `contact` values
are provisional peaks; `selected_contact_frame` and the final window hold the final decision.

### Optional visible-ball cue for backhands

Crossed-arm pose errors can create a recovery speed peak even without a missing-joint run.
`contact.ball_contact` therefore checks a second cue for backhands only, using the original video:

- Find small compact yellow-green regions in a bounded area around the tracked player's upper
  body, then associate them by motion and reasonably stable size. Large shirt regions and static
  balls cannot supply the required moving trajectory. A short occlusion is allowed.
- Fit smooth flight with and without a sudden velocity change. Three observations on each side,
  a fit error below 0.025 torso lengths, a velocity change above 3 torso lengths/second, and an
  eightfold fit improvement are required. Half-frame fits handle impacts between decoded frames.
- The fitted event must be within 1.5 torso lengths of the racket hand. Multiple distinct plausible
  events make the cue ambiguous, so no hint is returned. These are initial geometric heuristics,
  not a trained ball model or calibrated probability of contact.
- A hint can refine only the dominant arm-motion episode already selected by the existing code.
  It cannot create a stroke, resolve equally strong episodes, or bypass any scoring quality gate.
  A short quiet pause within the episode is allowed; wrist speed need not peak at physical impact.
- If the ball is unsuitable, hidden, too blurred, not yellow-green, or ambiguous, the existing
  wrist/elbow estimate is retained. This is not guaranteed contact detection for arbitrary footage.

No pose-model settings, joint cleaning, score weights, softness, DTW or references are changed.
Scores and advice can change because a corrected anchor selects the appropriate action window.
Diagnostics record `ball_contact` and its `used` flag, plus `anchor_source=ball_trajectory` when used.
No ball data or extra video copies are written by this cue. The local scan adds processing time.

## Independent scoring eligibility

The selected main action is checked before scoring. A failed main action never causes a fallback to
better-tracked preparation. Requirements apply to the racket shoulder, elbow and wrist, not all 17
body points, and do not test whether the posture resembles the professionals.

- At least half the selected window must have all three usable arm points.
- Within about 0.15 seconds either side of the anchor, usable arm-point coverage must be at least
  80 percent, and directly observed coverage at least 60 percent. Brief marked interpolation is allowed.
- Missing runs are recorded for diagnostics, but their full length outside the critical interval is
  not a rejection criterion. A longer wrist occlusion later in follow-through can pass when the
  action itself and enough of its context remain visible. Partial arm tracking produces a warning.
- At least 60 percent of the nine scored feature values must be available in the selected window.

The existing DTW, feature equations, professional reference files, and technique-score formula are
unchanged. Selection and coverage can change results. The existing reference resampler interpolates
feature curves, including missing follow-through values, so partially tracked results are approximate.
The coverage gates reject a largely unobserved main action, without requiring perfect tracking
throughout preparation or follow-through. Long gaps still cannot manufacture a motion-selection peak.

`selection` in the result JSON records candidate episodes, the selected window and quality evidence,
including on an ungraded clip. It is diagnostic data, not an extra technical panel in the website.
The website displays the sole result or its existing friendly failure screen; there is no swing selector.

## Evaluation and regression

The batch evaluator uses the same selector and gates as the app. It no longer chooses the fastest
scored candidate or sweeps the obsolete multi-swing thresholds. Pose caches are versioned because
legacy caches lack observation masks. Report group labels are normal and intended error; old CSV
labels good/fault remain readable for compatibility and do not imply expert-labelled correctness.

`tests/fixtures/forehand_preparation_occlusion.npz` contains pose coordinates/confidences only, with
no video or identifying filename. It records one real forehand previously split into preparation at
frame 17 and a second event at frame 45. The racket wrist is unavailable on frames 45-59. The
regression requires selection of the main action and a score with a tracking warning despite the
later wrist occlusion, including when mirrored left-handed. A separate case keeps the main wrist
motion detectable while removing the elbow through that action: scoring must stop without falling
back to preparation. Other tests cover compact strokes, brief gaps, missing facial and non-racket-arm
points, isolated coordinate spikes, and ambiguous repeated actions.

Synthetic regressions also cover an uncertain later return competing with an earlier action, right-
and left-handed cases at 30/60 FPS, retaining a reliable later action, retaining locally supported
elbow motion despite an uncertain wrist, low wrist confidence without reacquisition, and refusing an
unsupported reacquisition when no plausible action remains. No new personal video/pose cache is
included in those tests.

On 9 December 2026, 260 tests passed. A local replay of 17 cached recordings changed the late-anchor
case from frame 51 (1.70 s) to frame 38 (1.27 s), consistent with its visually reviewed hitting interval.
Its score changed from 82.3 to 80.7 because the selected window/alignment changed. The other 16 cached
cases retained their selected frames, scores, confidence, findings and outcomes, with no new rejections.
This is a bounded regression check, not a measured population accuracy. Scoring softness, aggregation,
references, quality thresholds and missing-feature filling were not changed.

These checks verify intended software behaviour; they do not establish coaching accuracy or that
all real strokes can be tracked. Further court clips should be reviewed before adjusting thresholds.
