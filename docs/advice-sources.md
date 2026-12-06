# Advice and results presentation

The results screen adds advice, aspect scores, aligned movement curves and report/video downloads.
The pose model, filtering, contact estimate, professional references, scoring formula, finding selection
and maximum-deviation calculation are unchanged. `padel/scoring.py` is unchanged.

## Coaching sources reviewed

- [LTA Padel: forehands and backhands](https://www.ltapadel.org.uk/play/padel-tips-and-techniques/forehands-and-backhands):
  preparation, a short backswing, controlled forward movement and comfortable contact space.
- [The Padel School: tips for a better forehand](https://thepadelschool.com/resources/blog/tips-for-a-better-forehand):
  compact preparation, positioning and situation-dependent stance choices.
- [The Padel School: the padel forehand](https://thepadelschool.com/resources/padel-tips/the-padel-forehand):
  preparation, positioning, using the body and a controlled groundstroke hand path.
- [KNLTB: Kijkwijzer Padel](https://www.knltb.nl/media/rulnkr5n/kijkwijzer-padel.pdf),
  printed pages 4, 6 and 7 (forehand, backhand, backhand after the glass): a comfortable knee bend,
  space for the elbows, body participation and a forward finish. These are beginner teaching cues,
  not quantitative limits for this application's scores.

The wording is original and adapted to the app's measured features. Five-repetition shadow drills are
practice suggestions authored for this project; the sources do not establish that exact repetition count.
The advice library is not represented as having been validated by a coach or in a controlled trial.

## Mapping and limits

| Finding | Explanation and practice focus | Basis |
|---|---|---|
| Elbow more bent / straighter | Comfortable arm space / relaxed extension, adapted to phase | Pose geometry; KNLTB, LTA |
| Arm closer / further from body | Room beside the body / avoid reaching, controlled recovery | Pose geometry; KNLTB, The Padel School |
| Either knee more bent / straighter | Comfortable rather than excessive bend, leg-height adjustment, smooth finish | Pose geometry; KNLTB |
| Hand higher / lower | Compact preparation, standard groundstroke hand path and controlled finish | Pose geometry; LTA, The Padel School |
| Torso leans toward / away from racket side | Centred upper body, small positioning steps and a stable recovery practice | Pose geometry; positioning cues above |
| Shoulder, hip or separation angle differs | Comfortable body participation and a comparison drill | KNLTB, The Padel School; **not** a diagnosis of excessive/insufficient 3D rotation |
| Turn timing (optional scorer only) | Connect preparation and forward swing | LTA preparation cues; no change to the default timing-off setting |

Both forehands and backhands and all three existing phases are covered. The advice uses racket-side
language so it works for left- and right-handed players, and does not assume a one-handed backhand.
It does not claim to detect grip, racket-face angle, ball trajectory, actual impact or tactical faults.
The original numerical feedback remains available in the comparison view.

## Additional scores and curves

- Arm position: mean of the reported elbow and shoulder feature scores.
- Knee bend: mean of the two reported knee scores.
- Body posture: mean of shoulder direction, hip direction, separation and torso lean scores.
- Wrist height: the reported wrist-height score.

Aspect scores use the existing rounded feature scores and require all components of the aspect to be
present. Missing aspects display a dash. They do not replace or recompute the overall score, whose
existing formula gives extra weight to the two weakest features. These remain similarity scores.

Charts reproduce the scorer's resampling and DTW alignment using the same available scored features.
The band is the stored professional mean plus/minus one standard deviation (typical variation), not
a confidence interval or the minimum and maximum observed values. Charts use aligned swing progress,
not wall-clock time. A missing value breaks a curve rather than becoming zero.

## Downloads

PDF reports contain all scored swings in a clip, their original scores, aspect scores, the same advice,
up to three relevant comparison charts per swing and the detailed feature scores. ReportLab generates
the PDF from the saved result object without running pose estimation or rescoring. The separate video
download serves the existing overlay and respects the skeleton-only choice. No source/provenance
paragraphs are added to the player interface or downloadable player report.

The report library is the only new runtime dependency: `python -m pip install reportlab`.
