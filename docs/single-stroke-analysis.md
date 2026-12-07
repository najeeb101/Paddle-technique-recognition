# Single-stroke clip analysis

The app accepts a clip containing one intended forehand or backhand and returns zero or one scored
stroke. A future continuous-video splitter can call the same analyser per segment. Multiple speed
peaks are motion evidence, not multiple scored swings. No compulsory preparation or follow-through
phase, automatic stroke-type classifier, or ball-contact detector has been added.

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
- The main-action anchor is the strongest supported short neighbourhood. It remains an approximate
  motion anchor, not verified ball contact. Context extends by 0.1 seconds around the active episode,
  capped at 0.7 seconds on either side of the anchor, consistent with the existing reference window.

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

These checks verify intended software behaviour; they do not establish coaching accuracy or that
all real strokes can be tracked. Further court clips should be reviewed before adjusting thresholds.
