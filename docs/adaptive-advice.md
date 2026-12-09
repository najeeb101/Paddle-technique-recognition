# Relevant advice and result notices

The app no longer fills a fixed quota of three coaching cards. It requests all scored-measurement
differences, then displays one card per measurement whose unrounded similarity is below 0.90,
ordered from lowest similarity upward. The count can be zero, one, or more than three, up to the
number of available measurements. It is not calculated from overall-score bands.

The cutoff is an initial presentation setting, not a coach-validated error threshold. A score of
90 or more does not establish correct technique. Display rounding can show 90 for a measurement
whose underlying score is slightly below 90. No score, reference, detection window, quality gate,
confidence calculation, or softness setting is changed by this advice filter.

The score function retains its standalone default of three ranked differences for compatibility
with the older synthetic-fault evaluation. The app explicitly requests all differences using
`max_deviations=None`, then filters them. The own-clips evaluator uses the app's advice and computes
its random-selection comparison using each clip's actual advice count and available features.

When no measurement qualifies, the website and PDF say: "No major differences stood out in this
clip." The same feedback list is used on both. The PDF's three-plot limit is a layout choice;
it does not limit the number of advice items printed.

The routine "more than one person ... followed the player first seen as the largest" notice is
filtered from the analysis result, including when supplied from an older pose cache. Pose extraction
can retain that diagnostic internally. Lost-player, missing-person and unclear-arm tracking warnings
remain, and the player-following algorithm is unchanged.

Pose confidence remains the lower of (a) the available fraction of the scored feature measurements,
before feature-curve resampling fills gaps, and (b) the fraction of selected-window frames with all
three racket-arm joints directly observed. Short interpolations can contribute to (a), but do not
count as direct observations in (b). This is a rounded coverage indicator, not a calibrated probability
that the pose or coaching result is correct. It is not the mean of the YOLO joint confidences.
