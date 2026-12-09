# Padel Technique Analysis

Analyse one padel forehand or backhand from a short fixed-camera video and compare its pose-derived movement with professional reference data.

**Start with the [detailed team guide](docs/team-guide.md).** It builds the foundations before explaining the current tools, professional-data preparation, pose processing, hit estimation, DTW, scoring, advice, interface, storage, setup and testing. It also records the limitations of the current examples.

## How it works

1. The user uploads a short clip and selects the stroke type and racket hand.
2. YOLO11m-pose estimates body points frame by frame; our code follows one player and prepares the estimates.
3. The application selects one dominant movement and checks racket-arm evidence. An optional colour/trajectory cue can refine backhand timing.
4. It calculates movement features, resamples and aligns them with the selected professional reference using DTW.
5. It returns similarity scores, pose-coverage information, relevant advice, comparison charts and an analysed video. A PDF is available separately.

The score measures similarity under the implemented features and reference. It is not a validated coach's technique grade. The user chooses forehand/backhand; the app does not automatically classify the stroke.

## Run the app

See the guide's [installation and setup chapter](docs/team-guide.md#20-installing-and-running-the-project) for environment creation, package roles, Windows commands and the inspected version snapshot.

On the configured Mac, double-click `Start Padel.command`. Alternatively, from this directory:

```sh
.venv/bin/python -m padel.server
```

Place `yolo11m-pose.pt` in a `models/` folder beside the repository, or set `PADEL_WEIGHTS` to its path. Install FFmpeg and make it available on the system's `PATH` for normal H.264 output. The built references in `reference/` are already supplied; the full professional match archive is not needed for runtime.

Open `http://localhost:8000` on the laptop, or its printed network address on a phone on the same Wi-Fi. Keep the server terminal open; use Control+C there to stop it.

## Shared examples and verification

The [shared testing set](testing-set/README.md) contains four original clips for teammate testing and possible demonstration use. All four use the right racket hand. Its manifest records provenance and checksums.

The latest implementation verification recorded 294 passing automated tests, eleven unchanged cached forehand cases and seven fresh application uploads. Those checks establish specific software/regression observations, not universal scoring accuracy. Run the software checks with:

```sh
.venv/bin/python -m pytest -q
```

The selected professional clips scored above the selected team intended-error clips for both stroke types. A known timing approximation remains in the shared team backhand: the selected anchor is about 1.97 s, while visual contact is around 1.67–1.70 s. The team forehand also has reduced pose coverage. See the guide's [testing chapter](docs/team-guide.md#21-testing-the-implementation-and-interpreting-the-evidence) for the recorded results and their interpretation.

## Scope and storage

The local prototype supports one selected player and one intended forehand or backhand in a clip up to 20 seconds. Its two-dimensional measurements do not recover racket-face orientation, ball speed or full three-dimensional biomechanics. The optional backhand ball cue supports timing; it is not a scored ball-performance feature.

Uploaded copies are normally deleted after processing. Generated results expire after 24 hours without use, with cleanup at startup, before new analyses and periodically. Originals, saved downloads and the shared testing set are not cleanup targets. Results are not restored as a permanent database after restarting the server. See [result-retention.md](docs/result-retention.md).

## Repository map

- `padel/`: analysis, pose preparation, features, references, scoring and presentation code.
- `padel/server/`: local server and browser interface.
- `reference/`: the built forehand and backhand statistical references.
- `scripts/`: professional-data preparation, inspection and evaluation utilities.
- `tests/`: repeatable software and regression checks.
- `testing-set/`: the deliberately shared original demonstration clips.
- `docs/team-guide.md`: the consolidated current explanation for the team.

Earlier planning and experiment documents remain in `docs/`, including [project-plan.md](docs/project-plan.md), [design.md](docs/design.md), [datasets.md](docs/datasets.md), [model-choice.md](docs/model-choice.md), [measurements.md](docs/measurements.md) and [results.md](docs/results.md). Read their dates and experiment settings: historical counts, timings and proposed features do not override the current implementation or consolidated guide.
