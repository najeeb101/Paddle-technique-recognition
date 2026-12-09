# Shared testing set

Four original clips selected from the open result tabs for teammate testing and possible demo/report use.
These are unchanged copies of the source recordings, without the generated skeleton or score text.

## Try the clips

Follow the [project setup instructions](../README.md), start the app, then upload a clip below.
Choose **Right** as the racket hand for all four clips and select the matching stroke.

| Clip | Stroke | Recording context | Observed score |
|---|---|---|---:|
| [forehand/professional.MP4](forehand/professional.MP4) | Forehand | Professional example | 91.5 |
| [forehand/team-intended-error.MOV](forehand/team-intended-error.MOV) | Forehand | Team intended-error attempt | 81.1 |
| [backhand/professional.MP4](backhand/professional.MP4) | Backhand | Professional example | 89.3 |
| [backhand/team-intended-error.MOV](backhand/team-intended-error.MOV) | Backhand | Team intended-error attempt | 78.2 |

Scores are observations from the local app on 9 December 2026, not required outcomes or expert grades.
The website rounds these to 92, 81, 89 and 78 respectively. Intended error describes the recording
intention; it is not a verified label that every part of the stroke is incorrect. This is a small,
selected demonstration set, not an independent benchmark of scoring accuracy.

## Known observations

- The team forehand returned 53% pose confidence and an arm-tracking caution. Keep that limitation
  visible when discussing its result.
- The team backhand currently selects contact at about 1.97 seconds; visual review places contact
  around 1.67–1.70 seconds. This approximation was retained for the current prototype. A diagnostic
  timing correction produced about 82 instead of 78; no scoring formula was changed.

`manifest.json` records each original filename, source path relative to the project, file size and
SHA-256 checksum so these copies can be traced and checked. The original `Videos/` folder stays ignored;
only this deliberately selected folder is shared through Git.
