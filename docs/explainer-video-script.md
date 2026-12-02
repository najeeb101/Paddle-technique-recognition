# Explainer video script: Paddle Technique Recognition (oral exam and demo prep)

Target length about 22 minutes, about 3,300 spoken words of narration. Sources: docs/oral-exam.md, pipeline.md, results.md, model-choice.md, filming-guide.md, label-suspects.md, and the code in `padel/` and `scripts/` (code wins where they disagree). Line numbers are for the repo as of commit `8464ecb`. Every live change in section 11 was tried on a scratch copy of the repo and the tests were run; the outcome is written next to it.

Doc fixes already made on 2026-12-02: README.md now says 87 tests (was 62); pipeline.md says 87 pass (was 83) and the reference counts are 125 forehand / 128 backhand (was 174 / 155). Also fixed: `docs/project-plan.md` (87 tests, 125 / 128) and the README.md "Scoring" paragraph (now 96% / 89% hold-out, AUC 0.49 to 0.67). Also fixed: `docs/measurements.md` (reference 125 / 128, 87 tests, current hold-out) and the pipeline.md "Pose" row (now describes following the player by box overlap). results.md sections 1 and 5 (342 strokes, 174 / 155) are a dated log and are superseded by its section 6e.

---

## 1. The problem and the one-minute pitch (2:00)

**Narration**

A padel player puts a phone on a tripod behind the baseline and films one forehand or one backhand, from behind. Our system sends back two things: a score from 0 to 100 that says how similar the stroke is to professional players, and the three features that differ most, written as plain tips, for example "Elbow is about 18 degrees more bent than the professionals at contact."

Why a similarity score and not a "good or bad" classifier? Because no public padel dataset labels technique quality. The professional footage we have is labelled with stroke type only: forehand, backhand, and so on. A classifier needs examples of bad technique with labels, and they do not exist. So the honest claim is "how close are you to the pros", not "your technique is correct".

The MVP scope is narrow on purpose: one fixed camera, one player, the player tells the app which hand and which stroke, and only forehand and backhand. Out of scope: smash, serve, dropshot, bandeja and víbora, automatic stroke classification, ball tracking, shot speed, several players at once, live scoring, and any medical or "correct or incorrect" judgement.

**On screen**
- Title card, then a phone on a tripod behind a player (diagram, not footage).
- Example result card: "Forehand 78/100" plus three tip lines (illustrative layout; the numbers are not a real result).
- Table from README.md "Scope (MVP)" and the out-of-scope list.
- Quote box, README.md: "No public padel dataset labels technique as good or bad."

---

## 2. Full pipeline overview (2:00)

**Narration**

Here is the whole live path. The phone clip goes to a laptop. YOLO11-pose finds 17 body points in every frame. We drop unsure points, fill short gaps and smooth. Then we fix frames where the model swapped left and right. From the cleaned points we compute 10 features per frame: joint angles, body turn, wrist height and wrist speed. We find the swing from the racket wrist's speed. The swing is stretched to 60 steps with contact at step 40, lined up in time with the professional reference by DTW, and every feature at every step becomes a z-score against the pros. That gives the score and the feedback. Finally we draw a skeleton overlay video, and a FastAPI server sends everything back to a web page on the phone.

The reference was built once, offline. We start from PadelTracker100, cut 575 stroke windows, track the four players, decide who hit the ball, keep only players on the near side of the court, label the racket hand by eye, compute the same 10 features, and average them into one reference per stroke type. One rule ties both paths together: the phone and the pros go through the same feature code, so a difference in format never shows up as a difference in technique.

**On screen**
- Diagram, live path (left to right): Phone clip → `pose.clip_keypoints` (YOLO11m-pose, clean, fill, smooth) → `features.fix_lr_all` → `features.stroke_features` (10 features) → `swings.detect_swings` → `reference.resample` (60 steps, contact 40) → `reference.align_to` (DTW) → z-scores → `scoring.score_stroke` → `analyze.analyze_keypoints` (JSON + feedback text) → `overlay.render_overlay` → `server/app.py` → phone page.
- Diagram, offline path: PadelTracker100 → `data.stroke_windows` (575) → `tracking.track_players` → `strokes.analyse_window_ball` (hitter, contact) → `court.is_near_side` → hand labels by eye → `stroke_features` → `scripts/repose_strokes.py` (zoomed YOLO) → `scripts/build_reference.py` → `reference/forehand.npz`, `backhand.npz`.

---

## 3. Data (3:00)

**Narration**

PadelTracker100 has two 2022 Barcelona finals, the women's and the men's, with pose, shot and ball labels. `stroke_windows` in data.py groups consecutive frames with the same shot label into one window. That gives 575 windows: 293 forehands and 282 backhands.

The pose files use COCO-17. COCO-17 is the standard list of 17 body points, from the nose and eyes down to the ankles, each with x, y and a confidence. One trap: the men's file lists its keypoint names with left and right swapped, but the coordinates are in the standard order. We settled it by drawing the points by name with `scripts/check_lr.py`, and `NAMES_TRUSTED` tells the loader to ignore the names for the men's file.

The pose files have no player IDs, so we track. `track_players` takes each person's hip centre and matches detections to four tracks with the Hungarian algorithm. The Hungarian algorithm finds the cheapest one-to-one matching between two sets; here the cost is the pixel distance. A detection can only join a track within 120 pixels, plus 30 more pixels for every frame the track was missed. Tracks are never deleted, because the same four players stay on court.

Next: who hit? The first rule took the player with the fastest wrist. We checked 40 windows by eye: 23 right, 10 wrong, 7 unclear. The typical mistake was a player standing in the ready position, where one keypoint jump beat the real swing. The new rule uses the labelled ball. `ball_turn` finds the frame where the ball changes direction most, and the hitter is the player whose wrist is nearest the ball there. It agreed with all 33 clear cases. The hitter changed in 191 of 575 windows.

Contact is still the racket wrist's speed peak. That is a proxy, not true ball contact, because the phone app has no ball tracking. On the pro data it lies within 4 frames of the ball turn at the median.

To keep only players seen from behind, like the phone, we use the court homography. A homography is a 3-by-3 matrix that maps image pixels to positions on a flat surface, here the court in metres. We map the feet to the court; y above 10 metres means the camera's half. With the ball rule, 259 strokes remain: 131 forehands and 128 backhands.

Handedness was labelled by eye from the racket, because the automatic rules were only 60 to 64% right. There is one left-hander among the eight pros. Finally, 13 forehand labels look suspicious: at contact the wrist is on the wrong side for a forehand. Six look like backhands, seven are ambiguous. We do not change labels; we exclude them from the reference.

**On screen**
- `padel/data.py` `stroke_windows`, lines 59 to 73.
- `padel/data.py` lines 26 to 28 (`NAMES_TRUSTED`) and line 39 in `load_poses`:
  ```python
  order = [names.index(n) for n in COCO17] if trust_names else list(range(17))
  ```
- `padel/tracking.py` `track_players`, lines 18, 34 to 41:
  ```python
  def track_players(poses, n_players=4, gate=120.0, gate_growth=30.0):
      limit = gate + gate_growth * (f - t["seen"] - 1)
      cost[i] = np.where(d <= limit, d, 1e9)
  for i, j in zip(*linear_sum_assignment(cost)):
  ```
- `padel/strokes.py` `ball_turn`, lines 64 to 77 (angle between the two ball steps, largest wins), and `analyse_window_ball` lines 100 to 113 (nearest wrist in torso lengths; contact = `sp.argmax()` on line 113).
- `padel/court.py` lines 14 and 43 to 45:
  ```python
  NET_Y = 10.0
  def is_near_side(H, kp):
      return bool(to_court(H, feet_point(kp))[1] > NET_Y)
  ```
- Table: hitter check (23 right, 10 wrong, 7 unclear; ball rule 33 of 33 clear); counts 575 → 259 (131 FH, 128 BH) → reference 125 FH, 128 BH.
- `docs/label-suspects.md` table.

---

## 4. Pose model (2:00)

**Narration**

The pose model had to output COCO-17, because the reference is in COCO-17; find several people; work on small, distant players; and run on a laptop. We chose YOLO11-pose, medium size. It is one stage: it finds every person and their 17 points in one pass.

The alternatives. MediaPipe is built for one large person and outputs 33 landmarks that need mapping. On a broadcast clip YOLO found 2.02 people per frame, MediaPipe 0.30. ViTPose is the most accurate and made the dataset's own poses, but it is heavy and needs a separate person detector. RTMPose is fast and accurate but needs MMPose and a detector; not tried. OpenPose is older and a study on athletics footage judged it unsuitable.

Speed: medium takes 0.224 seconds per frame on our CPU, about 67 seconds for a 10-second clip, which misses the 60-second target. On a GTX 1650 Ti all three sizes take about 9 to 11 seconds, so on a GPU there is no reason to give up accuracy. Nano or small can be selected with the `PADEL_WEIGHTS` variable on a CPU-only laptop.

Cleaning in pose.py: points with confidence below 0.3 become missing. Gaps up to 3 frames are filled by a straight line; longer gaps stay missing, because guessing over long gaps invents motion. Then a Savitzky-Golay filter with window 7 and order 2. A Savitzky-Golay filter fits a small polynomial in a sliding window, so it removes jitter but keeps fast peaks like the swing better than a plain average.

We follow one player by IoU. IoU, intersection over union, is the overlap area of two boxes divided by their combined area. The first player is the largest person; after that we take the box that overlaps the last one by at least 0.1. After 15 frames lost, we take the largest person again. Taking the largest person every frame made the analysis jump to the partner.

Two caveats. YOLO11 is AGPL-3.0 licensed, fine for a course, not for a product. And the dataset poses came from ViTPose while the phone uses YOLO. To shrink that gap we re-ran YOLO on zoomed crops of every pro stroke, and the shipped references come from those poses.

**On screen**
- Comparison table from `docs/model-choice.md` section 3 (YOLO11-pose, MediaPipe, ViTPose, RTMPose, OpenPose).
- Benchmark table: YOLO11m 2.02 people/frame, 0.227 s/frame; MediaPipe heavy 0.30, 0.140 s/frame.
- Size table: CPU n 0.064 / s 0.114 / m 0.224 s per frame (19 / 34 / 67 s per 10 s clip); GPU GTX 1650 Ti 0.034 / 0.037 / 0.030 s per frame.
- `padel/pose.py` `clean_keypoints`, lines 29, 35 and 40:
  ```python
  def clean_keypoints(kp, min_conf=0.3, max_gap=3):
      bad = ~(out[:, :, 2] >= min_conf)  # also catches NaN conf
          if f == 0 or g == T or g - f > max_gap:
              continue
  ```
- `smooth_keypoints`, lines 48 and 55: `savgol_filter(out[f:g, j, :2], window, order, axis=0)` with window 7, order 2.
- `extract_keypoints`, lines 77 and 92 to 97 (largest person first, then `box_iou(last, boxes)` with `min_iou=0.1`, `reset_after=15`).
- `clip_keypoints`, line 157: `smooth_keypoints(clean_keypoints(raw))`.

---

## 5. Features and the left/right fix (3:00)

**Narration**

features.py turns keypoints into 10 numbers per frame. First, `as_right_handed`: a left-handed stroke is mirrored, x becomes minus x, and left and right joints swap, so one reference serves both hands.

The features. Elbow angle: the angle at the racket elbow between shoulder and wrist. Shoulder angle: at the racket shoulder, between hip and elbow. Two knee angles, racket side and other side, between hip and ankle. Shoulder rotation and hip rotation: the image direction of the shoulder line and the hip line. Separation: shoulder rotation minus hip rotation, wrapped to plus or minus 180. Torso lean: the hip-to-shoulder line against vertical. Wrist height: shoulder y minus wrist y, divided by torso length. Wrist speed: wrist movement per frame, divided by torso length, times frames per second.

Why divide by torso length? It makes distances independent of how far the player stands from the camera. Why unwrap rotation? An angle can jump from 179 to minus 179 degrees while the body turned only 2 degrees; unwrapping removes those 360-degree jumps. And the hip mask: when the two hip points almost overlap, under 0.15 torso lengths apart, the hip line's direction is noise, so hip rotation and separation are set to missing there.

Now the left/right fix. The pose model swaps left and right labels for stretches inside a stroke: 112 of 342 strokes had shoulder swaps, and hips and legs flipped on their own in 94. `fix_lr_flips` is a two-state Viterbi. Viterbi is dynamic programming that finds the cheapest sequence of hidden states over time. Here the hidden state of each frame is "normal" or "swapped".

Step by step. One: the transition cost is how far the paired joints move from the last valid frame, in torso lengths, under each choice of labelling for both frames. Real bodies move smoothly, so a swapped frame looks like a big jump. Two: a weak prior, weight 0.5: the shoulder line should point image-right, as it does for a player seen from behind. Three: for each frame and state keep the cheapest cost plus a back-pointer. Four: at the end, take the cheaper state and follow the back-pointers. Swapped frames are swapped back.

Why not just swap frames where the shoulders point the wrong way? Because rotation is exactly what we measure; a direction rule would undo real turns. Continuity is the main cost, direction only a weak hint.

`fix_lr_all` runs two passes: first the whole body anchored on the shoulders, then only hips, knees and ankles anchored on the hips. Evidence: the hip rotation band of the reference fell from about plus or minus 75 degrees to about plus or minus 17.

**On screen**
- `padel/features.py` `FEATURES`, lines 13 to 17; `MIN_HIP_WIDTH = 0.15`, line 21.
- `as_right_handed`, lines 109 to 111:
  ```python
  if hand == "left":
      xy = xy[:, _SWAP]
      xy[..., 0] *= -1
  ```
- `stroke_features`, lines 151, 156 to 158, 162 and the `cols` dict lines 164 to 175:
  ```python
  torso = np.linalg.norm(mid_sh - mid_hip, axis=1)
  narrow = np.linalg.norm(p[:, R_HIP, :2] - p[:, L_HIP, :2], axis=1) / torso < min_hip_width
  speed[1:] = np.linalg.norm(np.diff(p[:, R_WR], axis=0), axis=1) / torso[1:] * fps
  "separation": wrap(sh_rot - hip_rot),
  "wrist_height": (p[:, R_SH, 1] - p[:, R_WR, 1]) / torso,
  ```
- Formula card: joint angle = arccos(u·v / |u||v|) (`joint_angle`, lines 117 to 121); direction = atan2(-dy, dx) with image y pointing down (`direction`, line 127).
- `fix_lr_flips`, prior (line 65), recurrence (lines 79 to 84), backtrack (lines 87 to 92):
  ```python
  unary[t, s] = anchor_weight * (1 - np.cos(np.arctan2(-(b - a)[1], (b - a)[0])))
  trans = dist(swap_lr(cur, swap_joints) if s else cur, swap_lr(xy[prev_valid], swap_joints) if r else xy[prev_valid])
  cost[t, s] = best[0] + unary[t, s]
  state[-1] = int(np.argmin(cost[-1]))
  for t in range(T - 1, 0, -1):
      state[t - 1] = back[t, state[t]]
  ```
- `fix_lr_all`, lines 98 to 100 (two passes).
- Trellis diagram: two rows (normal / swapped) across frames, arrows with costs, highlighted cheapest path.
- Before/after: hip rotation band about ±75 degrees → about ±17 degrees; 127 of 342 strokes changed; residual 9 strokes (10 frames) with a hip flip, 1 with a shoulder flip.

---

## 6. Reference and DTW (3:00)

**Narration**

reference.py turns many strokes into one mean curve and one spread per feature. And this is our from-scratch step: the course requires one core step built from first principles, and ours is DTW, written by hand in numpy.

DTW, dynamic time warping, lines up two sequences that move at different speeds by finding the cheapest path through a cost matrix. Walk through `dtw`. First `_local_cost` builds an n-by-m matrix: the Euclidean distance between every step of A and every step of B. If a feature is missing in one of them, it is skipped and the sum is scaled back up to the full number of features. Then the accumulated matrix D starts at infinity. D at zero, zero is just the local cost. For every other cell, D of i, j equals the local cost plus the minimum of three neighbours: the cell above, the cell to the left, and the diagonal. A diagonal move means both sequences advance; the other two mean one waits for the other.

The loop over j only runs inside the Sakoe-Chiba band. The Sakoe-Chiba band limits DTW so step i can only match steps within a fixed distance, here 12 of 60. That stops absurd warps, like the start matched to the end, and cuts the work from 60 times 60 cells to about 60 times 25. Then backtracking: start in the bottom-right corner and step to the cheapest of the three neighbours until you reach zero, zero. Reversed, that list is the warping path.

Before DTW come three steps. Fill short missing runs by interpolation. Resample every stroke to 60 steps with contact at step 40; the part before contact and the part after are stretched separately, so contact always lands on step 40. And divide each feature by its overall spread, because angles are in tens of degrees and wrist height in fractions; otherwise angles would decide the whole path.

Then the medoid. The medoid is the real stroke with the smallest total DTW distance to all others. Why not the mean as the target? The mean of unaligned strokes is blurred; the medoid is a real stroke with sharp timing. Every stroke is aligned to the medoid, and for each medoid step we average the stroke steps matched to it. That gives the mean and the std per step. Last, a std floor of 0.25 times the feature's scale: where strokes happen to agree, the std would be near zero and any tiny difference would look huge. The shipped references average 125 forehands and 128 backhands.

**On screen**
- `padel/reference.py` line 6: `N_STEPS, CONTACT_STEP, BAND = 60, 40, 12`.
- `_local_cost`, lines 43 to 47:
  ```python
  sq = (a[:, None, :] - b[None, :, :]) ** 2
  valid = np.isfinite(sq)
  cnt = valid.sum(-1)
  tot = np.where(valid, sq, 0.0).sum(-1)
  return np.sqrt(tot * a.shape[1] / np.maximum(cnt, 1))
  ```
- `dtw`, lines 56 to 75, shown in three highlighted parts (band, recurrence, backtrack):
  ```python
  w = max(band if band is not None else max(n, m), abs(n - m))
  for i in range(n):
      for j in range(max(0, i - w), min(m, i + w + 1)):
          ...
          best = min(D[i - 1, j] if i else inf, D[i, j - 1] if j else inf, D[i - 1, j - 1] if i and j else inf)
          D[i, j] = d[i, j] + best
  i, j, path = n - 1, m - 1, [(n - 1, m - 1)]
  while i or j:
      ...
      _, i, j = min(cands)
  ```
- Animated 4x4 grid from `tests/test_reference.py` `test_dtw_worked_example` (a = 0,1,2,2; b = 0,1,1,2; cost 0), filling D cell by cell, then the backtrack path.
- `resample`, lines 28 to 31 (two `linspace` parts around contact).
- `build_reference`, lines 101 to 107:
  ```python
  scale = np.nanstd(np.concatenate(seqs), axis=0)
  z = [s / scale for s in seqs]
  m = medoid(z, band)
  aligned = np.stack([align_to(s, z[m], band) for s in z]) * scale
  std = np.maximum(np.nanstd(aligned, axis=0), std_floor * scale)
  ```
- Plot: one feature's mean curve with ± std band over 60 steps, contact line at step 40 (from `reference/forehand.npz`).

---

## 7. Scoring and feedback (2:00)

**Narration**

`score_stroke` resamples the player's stroke the same way, aligns it with DTW to the reference mean, and computes a z-score at every step. A z-score is value minus mean, divided by std: how many spreads you are from the pros.

Each z becomes a similarity: e to the minus one half times z over 2, squared. At z equal to zero it is 1; it falls smoothly, so any shift costs a little. The 2 is the softness. Steps 30 to 50, around contact, count double. The overall score is 100 times half the mean of all features plus half the mean of the two worst. Why mix in the two worst? Otherwise one clearly wrong feature is hidden by eight normal ones.

Wrist speed is not scored. Contact is defined as the wrist speed peak, so scoring it would partly score our own definition. That is circular.

Softness 2 and mix 0.5 were picked by a grid search in `scripts/tune_scoring.py`, on a validation split of the training strokes only. The hold-out was never used. Softness 1.5 and 2 tied; 2 gives clean pros about 84 instead of 72.

Feedback: take the three lowest-scoring features. For each, find the step with the largest absolute z. That step gives the phase, before, at or after contact; the sign of the difference gives the direction; and the difference itself gives the size, in degrees or torso lengths. analyze.py turns that into a sentence.

**On screen**
- `padel/scoring.py` constants, lines 23 to 30 (`DEFAULT_FEATURES` without `wrist_speed`, `CONTACT_WINDOW = (30, 50)`, `SOFTNESS = 2.0`, `WORST_MIX = 0.5`, `WORST_K = 2`).
- Formula card: sim(z) = exp(-0.5 (z / 2)²); feature score = Σ w·sim / Σ w, w = 2 on steps 30 to 50, else 1; score = 100 × (0.5 × mean + 0.5 × mean of two lowest).
- `step_weights` line 61; `similarity` line 94; `combine` lines 98 to 99.
- `score_stroke`, lines 114, 115, 121, 128, 136 and 137:
  ```python
  aligned = align_to(seq[:, use] / scale[use], ref["mean"][:, use] / scale[use]) * scale[use]
  z = (aligned - ref["mean"][:, use]) / ref["std"][:, use]
  per[names[c]] = float((w[ok] * similarity(z[ok, k], softness)).sum() / w[ok].sum())
  worst = sorted(per, key=per.get)[:3]
  step = int(np.nanargmax(np.abs(z[:, k])))
  diff = float(aligned[step, k] - ref["mean"][step, use[k]])
  ```
- Small curve: sim(z) for softness 1.5 and 2, z from 0 to 4.
- `padel/analyze.py` `feedback_text`, lines 35 to 49 (example sentence).

---

## 8. Phone app (2:00)

**Narration**

swings.py finds the swing. `swing_speed` measures the racket wrist relative to the body centre, the mean of shoulders and hips, in torso lengths per second. Why relative? On match video the player runs and the camera pans, so plain image speed is high all the time. Relative to the body, the swing peak is about 4.5 times the clip median instead of 2.6 times.

`detect_swings` smooths speed with a 5-frame moving average. A swing is a local peak above 3 times the clip median and above 2 torso lengths per second. Peaks closer than 0.8 seconds keep only the highest. The window runs out to where speed drops under 1.5 times the median, at most 0.7 seconds each side.

analyze.py fails instead of giving a low score, because a score from a bad clip would look like a real result. Four failure codes: `clip_too_long` over 20 seconds, `no_person`, `no_swing`, and `low_pose_quality`, each with a message telling the player what to fix. A swing is scored only if the racket arm is seen in at least half its frames; under 80% adds a warning.

overlay.py draws the skeleton, the score during the swing, and a ring on the wrist at contact. OpenCV writes mp4v, which many phones will not play, so ffmpeg re-encodes to H.264. The server uses one background worker thread with a queue: the model loads once and jobs run one at a time. Uploads are deleted after processing, for privacy.

**On screen**
- `padel/swings.py` `swing_speed`, lines 16 to 20; `detect_swings` signature lines 24 to 25 and lines 39 to 42:
  ```python
  def detect_swings(speed, fps, peak_factor=3.0, low_factor=1.5, min_peak=2.0,
                    min_gap_s=0.8, max_side_s=0.7, smooth=5):
  s = np.convolve(s, np.ones(smooth) / smooth, mode="same")
  high, low = max(peak_factor * med, min_peak), low_factor * med
  ```
- `padel/analyze.py` lines 18 to 28 (`MAX_CLIP_S`, `MIN_ARM_FRACTION`, `WARN_ARM_FRACTION`, `FAILURES`) and lines 81 to 91 (arm-seen check, warning).
- `padel/overlay.py` line 58 (`mp4v`) and lines 67 to 71 (`ffmpeg ... libx264 -pix_fmt yuv420p -movflags +faststart`).
- `padel/server/app.py` lines 57 to 71 (worker loop, `video.unlink(missing_ok=True)` on line 70) and the four endpoints `/analyze`, `/status/{job}`, `/result/{job}`, `/video/{job}`.
- Phone page screenshot (record it during rehearsal).

---

## 9. Evaluation and honest results (2:00)

**Narration**

Four tests. The hold-out: 80% of strokes build the reference, the other 20% are scored against both stroke types. Hold-out means strokes kept out of building the reference and used only for testing. Over seeds 0 to 4, a held-out forehand scores higher against the forehand reference about 96% of the time, a backhand about 89%. That shows the reference captures the stroke type. It does not show it judges quality.

The flawed-stroke test. We have no labelled bad strokes, so faults.py edits one feature of a real stroke by a known amount: elbow 20 degrees more bent, racket knee 20 degrees straighter, shoulder line 20 degrees, wrist 0.3 torso lengths lower, contact 0.1 seconds late. Then we measure AUC: the chance a random clean stroke scores higher than a random flawed one. 0.5 is guessing, 1 is perfect. Ours is 0.49 to 0.67. Weak.

Why? The oracle comparison. A baseline that already knows which feature was faulted reaches only 0.47 to 0.78. The pros' own spread is as large as the faults: elbow std at contact is about 39 to 46 degrees, the fault is 20. The limit is the reference, broadcast pose noise and eight players mixed, not the formula.

Swing detection on all pro strokes cut as 3-second clips finds 44 to 61%. Weaknesses, plainly: weak fault separation; timing faults not detected, because the pros' timing spread, about 0.14 to 0.16 seconds, is bigger than the 0.1-second fault; about half of pro swings found; 2D angles change with the camera position; and only two matches and eight players.

**On screen**
- Table, hold-out (docs/results.md 6f, zoomed + hip mask): own type higher FH 96% (88 to 100), BH 89% (77 to 100); own minus wrong type 14.6 / 9.5 points.
- `padel/faults.py` `FAULTS`, lines 23 to 29, and `auc`, lines 48 to 51:
  ```python
  return float(((a > b) + 0.5 * (a == b)).mean())
  ```
- Table, flawed-stroke AUC at x1: 0.49 to 0.67 (all faults); oracle 0.47 to 0.78 (results.md 6b).
- Table, swing detection (results.md 6d): wrist_speed 26.3 to 43.8%; swing_speed 44.2 to 60.9%.
- Weakness table from docs/oral-exam.md "Honest weaknesses".

---

## 10. Running the demo (1:00)

**Narration**

Install with one pip command, then run the tests: `py -m pytest -q`; all 87 should pass. Put `yolo11m-pose.pt` in a `models` folder next to the repo folder, not inside it, or set `PADEL_WEIGHTS` to the file. ffmpeg must be on the PATH for phone-playable video. Start the server with `py -m padel.server`; it prints an address. Open it on a phone on the same Wi-Fi; Windows may ask to let Python through the firewall.

Filming: tripod behind the baseline on the centre line, landscape, 1080p, 30 frames per second, whole body and about a metre of margin in frame, one stroke per clip of 3 to 6 seconds, and nobody else near the camera.

If it fails live: read the failure message aloud, it is designed to say what to fix, and refilm. If the phone or Wi-Fi fails, open `http://localhost:8000` on the laptop and upload a clip from disk. If a stroke scores oddly, say what the score is: similarity to pros, with known weak fault separation.

**On screen**
- Terminal:
  ```
  py -m pip install numpy opencv-python pytest scipy ultralytics mediapipe matplotlib fastapi uvicorn python-multipart
  py -m pytest -q            # 87 passed
  py -m padel.server         # Open http://<laptop-ip>:8000 on your phone (same Wi-Fi)
  ```
- Folder tree: `GitHub/Paddle-technique-recognition/` and `GitHub/models/yolo11m-pose.pt` (from `padel/server/app.py` line 48: `ROOT.parent / "models" / "yolo11m-pose.pt"`). On the main laptop this folder does not exist yet (checked 2026-12-02): create it before demo day.
- Checklist from `docs/filming-guide.md`.

---

## 11. Exam drill (3:00 or more)

**Narration (intro)**

Last part: questions and live changes. Pause the video after each question and answer out loud before the answer appears.

### (a) 25 likely questions, easy to hard

| # | Question | Short answer (grounded in the code) |
|---|---|---|
| 1 | What does the system output? | A 0 to 100 similarity to pros and the three lowest-scoring features as tips (`score_stroke`, `feedback_text`). |
| 2 | Why similarity, not a good/bad classifier? | No public padel dataset labels technique quality, only stroke type. |
| 3 | What is COCO-17 and why use it? | 17 body points with x, y, confidence. The reference uses it, YOLO11-pose outputs it, so no conversion. |
| 4 | Why YOLO11-pose and not MediaPipe? | Benchmark: 2.02 vs 0.30 people per frame on broadcast video; MediaPipe is built for one large person and has 33 landmarks. |
| 5 | Why the medium size? | Most accurate of n/s/m (64.9 vs 58.9 vs 50.0 mAP50-95); same speed on GPU. On CPU-only it misses 60 s; switch with `PADEL_WEIGHTS`. |
| 6 | Why the 0.3 confidence cut, and what if it were 0.5? | Below 0.3 a point is treated as missing (`clean_keypoints`). At 0.5 more points go missing: fewer bad points, more gaps, possibly more `low_pose_quality`. The reason for 0.3 itself is not in the source. |
| 7 | Why fill only 3-frame gaps? | Longer guesses invent motion; missing values lower confidence instead (`clean_keypoints` line 40). |
| 8 | Why Savitzky-Golay and not a moving average? | It fits a polynomial in a window, so it keeps the shape of fast peaks like the swing. |
| 9 | Why divide by torso length? | Distance to the camera stops mattering. |
| 10 | Why unwrap rotation? | Removes fake 360-degree jumps at ±180. |
| 11 | Why mirror left-handers? | One reference serves both hands (`as_right_handed`). |
| 12 | Why is wrist_speed not scored? | Contact is its peak; scoring it would be circular (`DEFAULT_FEATURES`). |
| 13 | Why not take the hitter from the fastest wrist? | Wrong in 10 of 40 checked windows (23 right, 7 unclear); ready-stance jumps beat real swings. Ball rule matched 33 of 33 clear cases. |
| 14 | How do you know a player is on the near side? | Feet mapped by the homography to court metres; y > 10 m (`is_near_side`). |
| 15 | How do you track without IDs? | Hip centres matched to 4 tracks by the Hungarian algorithm, gate 120 px + 30 px per missed frame. |
| 16 | Walk me through DTW. | Cost matrix; D[i,j] = cost + min of three neighbours; band 12; backtrack from the end along the cheapest neighbour. |
| 17 | Why the band, and what if you remove it? | Stops absurd warps and saves work (about 60×25 cells instead of 60×60). With `band=None` the code allows any warp (line 56). |
| 18 | Why a medoid, not the mean, as DTW target? | The unaligned mean is blurred; the medoid is a real stroke with sharp timing. |
| 19 | Why scale features before DTW? | Angles (tens of degrees) would otherwise dominate wrist height (fractions). |
| 20 | Why the std floor 0.25? | Where pros agree by chance, std near 0 would make tiny differences huge. |
| 21 | Why mix in the two worst features? | One clearly wrong feature would be hidden by eight normal ones. |
| 22 | How were softness 2 and mix 0.5 chosen? | Grid search on a validation split of training strokes only (`tune_scoring.py`); 1.5 and 2 tied, 2 gives clean pros about 84 instead of 72. |
| 23 | Explain the Viterbi left/right fix. | Two states per frame (normal/swapped); cost = joint jump from last valid frame plus weak prior that shoulders point image-right; cheapest path by DP and backtracking; second pass on hips and legs. Hip spread ±75 → ±17 degrees. |
| 24 | Why does it barely catch faults? | AUC 0.49 to 0.67; even an oracle reaches 0.47 to 0.78; pros' elbow std at contact (about 39 to 46 degrees) is bigger than the 20-degree fault. The reference is the limit. |
| 25 | The course requires MATLAB and a camera connected to MATLAB. Why is this Python? | Honest answer from docs/project-plan.md: the PDF requires MATLAB; the team reports the instructor approved Python and AI use verbally (2026-11-08), written confirmation still pending; whether the phone app counts as the camera connection is still an open question. The from-scratch step (DTW) is in place, and a small MATLAB track (DTW from scratch, compared with the Python result) is the planned fallback if MATLAB is required. |

### (b) Live code changes (all tried on a scratch copy, 2026-12-02)

| Change | File and exact edit | Test to run | Outcome when tried |
|---|---|---|---|
| Near side needs feet 1 m past the net | `padel/court.py` line 45: `> NET_Y)` → `> NET_Y + 1.0)`. Add to `tests/test_court.py`: `def test_near_side_needs_one_metre_past_net(): assert to_court(H, feet_point(_person(545, 450)))[1] > 10.0; assert not is_near_side(H, _person(545, 450))` (feet at about 10.5 m) | `py -m pytest -q tests/test_court.py` | New test fails before the change, passes after; all 87 others pass. Rerun `finalize_index.py` onward to change the data. |
| Confidence threshold 0.5 | `padel/pose.py` line 29: `min_conf: float = 0.3` → `0.5` | `tests/test_pose.py` | 87 pass. Note: the zoomed pro poses were cleaned like phone keypoints, so rebuild them for a fair comparison. |
| New feature `wrist_lateral` | `padel/features.py` line 16: append `"wrist_lateral",` after `"wrist_speed",` at the end of `FEATURES`; in `cols` after line 174 add `"wrist_lateral": (p[:, R_WR, 0] - p[:, R_SH, 0]) / torso,` | `tests/test_features.py`, then all | 87 pass (tests use `len(FEATURES)`). To use it in the score: rebuild features and references (pipeline steps 6c and 7), then add it to `DEFAULT_FEATURES` in `scoring.py`; adding it there before the rebuild breaks `names.index` on the old reference files. |
| DTW band as 20% of length | `padel/reference.py` line 56: `else max(n, m)` → `else round(0.2 * max(n, m))`, and line 6 `BAND = 12` → `None` so callers use it | `tests/test_reference.py` | 87 pass. For 60-step strokes 20% is 12, so results do not change. Side effect: `band=None` no longer means "no band". |
| Four tips instead of three | `padel/scoring.py` line 128: `[:3]` → `[:4]` | `tests/test_scoring.py`, `tests/test_analyze.py` | Breaks `tests/test_analyze.py` line 37 (`len(s["feedback"]) == 3`): change it to 4. Also update the comment on line 47 and `shown=3` in `scripts/eval_own_clips.py` `chance_named`. |
| Contact weight 3 | `padel/scoring.py` line 61: `= 2.0` → `= 3.0` | `tests/test_scoring.py` | Breaks `test_weights_and_phases` (line 24 asserts `w[30] == 2 and w[50] == 2`): change to 3. Softness and mix were tuned with weight 2. |
| Swing threshold 2.5x median | `padel/swings.py` line 24: `peak_factor: float = 3.0` → `2.5`; also `DEFAULT_SWING` in `scripts/eval_own_clips.py` line 48 | `tests/test_swings.py`, `tests/test_analyze.py` | 87 pass. Earlier, smoothing 3 plus factor 2.5 found 6 of 8 broadcast test clips (vs 3), but that is too few clips to retune on; `eval_own_clips.py` sweeps 2.0, 2.5, 3.0. |

**On screen:** each row as a split screen, code before and after with the line highlighted, then the pytest output.

---

## Rapid-fire numbers (recap slide)

575 windows (293 FH, 282 BH) · 259 near-side strokes (131 FH, 128 BH) · reference 125 FH / 128 BH · 13 suspect forehands excluded · 8 players, 1 left-hander · hitter old rule 23 right / 10 wrong / 7 unclear of 40; ball rule 33 of 33 clear · hitter changed in 191 of 575 · 60 steps, contact at step 40 · DTW band 12 · std floor 0.25 · softness 2 · worst mix 0.5 (two worst) · contact steps 30 to 50 double · confidence 0.3 · gap fill 3 frames · Savitzky-Golay 7 / 2 · IoU 0.1, reset after 15 frames · hip mask 0.15 torso · Viterbi prior weight 0.5 · tracking gate 120 px + 30 px per missed frame · swing 3x median, 2 torso lengths/s, 0.8 s apart, 1.5x median, 0.7 s each side, 5-frame smoothing · arm seen 50% (warn under 80%) · clip max 20 s · YOLO11m 2.02 people/frame vs MediaPipe 0.30 · CPU 0.224 s/frame (67 s per 10 s clip) · hold-out about 96% FH / 89% BH · fault AUC 0.49 to 0.67, oracle 0.47 to 0.78 · swings found 44 to 61% · hip spread ±75 → ±17 degrees · 87 tests.

---

## Gaps: what the sources do not answer

1. Why the specific values 0.3 (confidence), 3 frames (gap), window 7 / order 2, 120 px / 30 px (tracking gate), IoU 0.1, 15 frames, 60 steps, contact step 40, prior weight 0.5, std floor 0.25, and the arm-seen 50% / 80% were chosen. The code calls several of them proposals; no tuning is recorded. Not in the source.
2. Arithmetic: 131 near-side forehands minus 13 suspects is 118, but the shipped forehand reference has 125. Probably not all 13 suspects are in the new ball-rule set, but the source does not say how many were dropped. Not in the source.
3. Elbow spread at contact: oral-exam.md says about 39 to 46 degrees, results.md 6b says about 35 to 43 (older build). Which build each comes from is not stated.
4. Clean pro score: "about 85" (oral-exam.md), "about 84" (tuning), 87.3 / 84.6 (results.md 6e, seed 0). Not reconciled in the source.
5. GPU timing: GTX 1650 Ti 9 to 11 s per 10 s clip vs RTX 4060 about 10 s per 3 s 1080p clip (pipeline.md). Which laptop runs the demo, and its timing on a real phone clip, is not in the source.
6. No results on the team's own phone clips: `eval_own_clips.py` exists, but no own-clip numbers are recorded. Final swing thresholds depend on them.
7. No accuracy check of YOLO keypoints against hand-marked or dataset keypoints on padel footage (plan day 9). The ViTPose vs YOLO mismatch is not measured.
8. True contact error: contact is the wrist speed peak; only its distance to the ball turn is known (median 4 frames, 90th percentile 10). Error against real contact is not measured.
9. Written instructor approval for Python and AI use, and whether the phone app satisfies "camera connected to MATLAB": both still open (project-plan.md). The course PDF was not re-read for this script.
10. `wrist_lateral`: oral-exam.md says "shoulder x" without saying which shoulder; this script assumes the racket shoulder (`R_SH` after mirroring).
11. Exact ffmpeg install steps on Windows: not in the source.
12. A backup demo video is listed as to do in results.md section 9; it does not exist yet.
13. Leave-players-out evaluation: not done (needs a player map).
14. Rights to the professional match video: open.
15. Backhand labels are unchecked (the forehand wrist-side test does not work for backhands).
