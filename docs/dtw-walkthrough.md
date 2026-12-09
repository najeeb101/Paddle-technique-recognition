# Understanding DTW, from the idea to our implementation

This lesson explains Dynamic Time Warping (DTW) in the current Padel Technique Analysis system. The small movement examples are invented to make the method visible. Their knee angles are not recommended padel postures or measurements from our professional footage.

The main idea is: **compare corresponding parts of a movement even when people reach those parts at different times.**

## 1 A movement becomes a sequence of measurements

A video contains images over time. YOLO estimates body points in those images. Our geometric equations then calculate measurements such as knee angle.

For one selected knee, we obtain a sequence:

```text
Time progresses →
160°, 120°, 80°, 80°, 120°, 160°, 160°
```

In this imaginary example, the knee starts fairly straight, bends, remains bent briefly, then straightens. A lower projected knee angle means more bend. These numbers describe the movement, not its quality score.

The ordering matters. The same set of values rearranged into a different order would describe a different action. A simple average would lose that temporal structure.

Our real system has several measurements at each time, rather than only a knee angle. We start with one so the correspondence is easier to see.

## 2 Why matching the same frame can be misleading

Suppose another player performs the same pattern but waits a little longer before bending:

```text
Reference R: 160, 120,  80,  80, 120, 160, 160
Player U:    160, 160, 120,  80,  80, 120, 160
```

Both have seven samples. Equal sequence length has not made their internal timing equal.

At the second sample, the reference is already at 120°, while the player is still at 160°. Comparing those positions directly gives a 40° difference. Yet the player reaches 120° at the next sample. Part of the apparent discrepancy comes from comparing different moments of the movement.

![Same-index matching joins some different knee positions](images/dtw-before.svg)

Here R and U labels are one-based teaching labels, R1–R7 and U1–U7. Our implementation's arrays instead use zero-based indices.

This is why comparing frame 20 with frame 20, or comparing equal percentages of two clips, is not necessarily a fair comparison of corresponding movement.

## 3 What DTW changes

DTW finds an ordered correspondence between the two sequences. It can match one sample to several samples in the other sequence, allowing one movement portion to take longer.

For this example, the zero-cost correspondence is:

```text
R1 ↔ U1 and U2       160° ↔ 160°
R2 ↔ U3             120° ↔ 120°
R3 ↔ U4              80° ↔  80°
R4 ↔ U5              80° ↔  80°
R5 ↔ U6             120° ↔ 120°
R6 and R7 ↔ U7      160° ↔ 160°
```

![DTW correspondence joins equal positions reached at different sample times](images/dtw-after.svg)

One reference starting position corresponds to two player samples because the player stayed there longer. At the end, the opposite happens. This is temporal stretching/compression in the correspondence, not an edit to the original video.

The name has three parts:

- **Time:** we are matching positions along sequences.
- **Warping:** different portions can be stretched or compressed by different amounts.
- **Dynamic:** the implementation uses dynamic programming to efficiently solve the matching problem.

DTW is an algorithm. It does not train a neural network, know what a padel forehand should look like, or understand that a particular sample is physical ball contact. It receives numerical sequences and finds a low-cost ordered path through their comparisons.

## 4 Why this is more than moving one curve left or right

A fixed shift could compensate for a whole movement starting later. It cannot fully handle a player who takes longer in preparation but moves faster during another portion.

Similarly, uniformly stretching an entire sequence gives every portion the same time-scale change. DTW can allocate different correspondences to different portions. It can spend more matched samples on one part and fewer on another while preserving order.

DTW therefore addresses local timing variation after a basic duration normalization. The seven-versus-seven example already demonstrates why equal length alone is insufficient.

## 5 Turn possible matches into a comparison grid

Imagine a grid with reference samples as rows and player samples as columns. Each cell asks: how different would these two samples be if we matched them?

For the single-angle teaching example:

```text
pair difference = absolute value(reference angle − player angle)
```

Examples:

```text
R2 = 120°, U2 = 160° → difference 40°
R2 = 120°, U3 = 120° → difference  0°
```

![Pair differences and an optimal DTW path](images/dtw-local-cost.svg)

The highlighted cells form a matching path. The toy cost is a sum of absolute angle differences. Its units and magnitudes do not make it the app's 0–100 similarity score.

## 6 What makes a path valid

In our implementation, a path begins with the first reference/player samples and finishes with the last. From one cell, it can move:

1. Right: advance the player sample while reusing the reference sample.
2. Down: advance the reference sample while reusing the player sample.
3. Diagonally down-right: advance both.

It cannot move backward or jump over intermediate rows/columns. Every sample is represented at least once along the full path.

These rules matter because many angles repeat. A knee can be 160° at both the beginning and end. DTW cannot simply pair every early 160° with any late 160° it finds while ignoring the movement order.

The algorithm seeks a minimum-total-cost valid path. It does not independently choose the closest angle for each reference sample. Such independent choices could produce an inconsistent order.

## 7 Dynamic programming, without assuming prior knowledge

Searching every possible complete path separately would repeat a huge amount of work. Dynamic programming stores the best answer to each smaller problem.

At a cell, ask: what is the cheapest valid way to get here? The path must arrive from one of three previous cells: above, left or diagonal. We already know the best totals at those earlier cells.

So:

```text
best total here = this pair's difference
                  + the smallest previous total
                    from above, left or diagonal
```

At the starting cell, the total is simply that first pair's difference. Cells outside an allowed route/band are treated as unreachable.

For the example:

- R2/U2 has a local difference of 40°. Its cheapest predecessor has cost 0, so its best accumulated total is 40.
- R2/U3 has a local difference of 0°. It can be reached from R1/U2, also with accumulated cost 0, so its best total is 0.

The algorithm has therefore found that allowing the player's initial straight position to last longer avoids an artificial posture difference.

![Best accumulated costs at each matrix cell](images/dtw-accumulated-cost.svg)

After filling the grid, the code starts at the ending cell and traces backward through the best predecessor choices. Reversing that list gives the forward matching path. Ties can produce more than one equally cheap valid path; the code's tie handling chooses one of them.

The direct same-index sum in our example is 160. The optimal DTW sum is 0 because every chosen pair has equal angles. That does not mean a real clip should receive 100: this is one deliberately exact invented feature, without the other real measurements and imperfections.

## 8 A real posture difference does not disappear merely because timing is flexible

Now suppose the player's knee remains at 160° throughout the imaginary movement. The reference still bends to 80°.

Whenever the reference is at 80°, every available player sample is 160°. There is no 80° player posture for DTW to find. A valid path must still include those reference samples, so a difference remains.

![A real knee-angle difference remains when the player never reaches the reference bend](images/dtw-posture-difference.svg)

However, DTW can reduce some differences through flexible matching, and the later averaging can smooth them. It is not guaranteed to preserve every technique problem at its original apparent magnitude. This is one reason to constrain the path and interpret the score as similarity under the selected alignment.

## 9 Where DTW enters our actual pipeline

The main uploaded-clip order is:

```text
Video
  → estimated body points
  → prepared poses and selected movement window
  → calculated feature curves
  → 60-sample resampling
  → DTW correspondence with the chosen reference
  → aligned feature comparisons
  → similarity scores and findings
```

The estimated hitting-action anchor is selected before DTW. The basic selector uses sustained wrist/elbow movement, with the optional ball-trajectory hint for backhands. DTW does not independently detect the hit or search for whichever anchor produces the best technique score.

### 9.1 First create the common 60-sample layout

Different source windows contain different numbers of frames. We resample their feature measurements to 60 positions, indexed 0–59. The estimated action anchor is initially placed at index 40, the forty-first sample.

Two imaginary examples:

- A: 40 source frames, indexed 0–39, with the anchor at source index 18.
- B: 80 source frames, indexed 0–79, with the anchor at source index 48.

Both are mapped to the same normalized layout:

```text
Normalized sample 0 → beginning
Normalized sample 40 → estimated anchor
Normalized sample 59 → end
```

![Two different source windows mapped to sixty samples with the same initial anchor index](images/dtw-resampling.svg)

The code samples before and after the anchor separately. Indices 0–39 are before it; indices 40–59 include the anchor and remaining portion. Measurements at fractional source positions are obtained by interpolation.

For example, normalized index 39 represents source position 17.55 in A and 46.8 in B. Index 40 represents 18 and 48 respectively. Index 59 represents each original sequence's final position.

This creates 60 measurement samples. It does not create 60 newly observed camera frames, change the video FPS, or declare that original frame 40 contained the hit.

### 9.2 Then handle the remaining local timing differences

The initial layout gives equal length and a common estimated anchor location. It does not guarantee that every intermediate event occurs at the same index. DTW handles that remaining local timing variation.

Our search is constrained by a band of 12 normalized indices around the diagonal:

```text
absolute value(reference index − player index) ≤ 12
```

For example, reference index 30 can only consider player indices 18–42, subject to the other path rules. This is a constraint in normalized sample indices, not a fixed allowance of twelve original camera frames or twelve seconds.

The existing DTW does not force the two index-40 samples to match each other. They begin aligned through resampling, but the later path can move source correspondences within its constraints. Consequently, the chart's reference marker at 40 is not proof of a verified impact sample from the original player video.

## 10 We compare several measurements together

The one-knee example made the method visible. In the app, a sample contains the available default scored features:

- Elbow angle.
- Racket arm/shoulder angle.
- Racket-side knee angle.
- Other knee angle.
- Projected shoulder direction.
- Projected hip direction.
- Shoulder–hip separation.
- Torso lean.
- Hand height.

That is up to nine values per sample. The stored tenth feature, wrist speed, is excluded from the default score.

Before finding the path, the code divides each feature by its stored global reference scale. This balances numerical units: an angle measured in degrees should not dominate hand height merely because its numerical values are much larger.

For finite scaled feature vectors, the local distance is Euclidean: square each corresponding difference, sum the squares, then take the square root. In a two-feature toy case, differences of 3 and 4 produce distance `sqrt(3² + 4²) = 5`.

One path is chosen using the available features together. We do not independently optimize a different timeline for each knee, elbow and torso feature. They share the movement's correspondence.

## 11 How the correspondence becomes an aligned curve

DTW returns pairs of reference and player indices. If several player samples map to one reference position, our `align_to` function averages their feature vectors.

For a small imaginary example, if one reference position receives player knee values 130° and 150°, its aligned knee value becomes 140°. The same contributing sample positions apply to the other features in that vector.

This gives one aligned player value for every reference position, producing equal-shaped arrays for comparison. It also explains why “DTW changes only the labels and never affects values” would be an incomplete description of our pipeline: the correspondence is followed by path averaging.

The video and underlying accepted pose observations are not rewritten. The resulting aligned numerical curve is a constructed representation and can be smoother than the original samples.

Feature gaps may already have been filled before this stage. A smooth, complete aligned line is not evidence that the body point was directly visible everywhere.

## 12 The website score is calculated after alignment

Our final score is not the accumulated DTW distance converted by `100 − distance`. DTW chooses a correspondence. The scorer then compares aligned player values with the stored professional mean and per-position standard deviation.

For each feature and position:

```text
z = (aligned player value − reference mean) / reference spread
similarity = exp(−0.5 × (z / 1.75)²)
```

For an imaginary reference mean of 140°, spread 20°, and aligned player value of 160°, z is 1. The single-position similarity is about 84.94%. A feature subscore averages its position similarities, emphasizing normalized positions 30–50. The overall score then uses our mean-plus-weakest-two combination.

The local spread in this score is different from the global feature scale used for the DTW matching distance. The former describes variation around the mean at a position; the latter balances features while selecting the path.

Neither a toy DTW cost of zero nor one high knee similarity determines the full multi-feature website result by itself.

## 13 DTW also helped build the professional references

The professional preparation uses DTW before the runtime user comparison:

1. Collect selected near-side strokes of one type.
2. Resample and scale their sequences.
3. Calculate pairwise DTW distances.
4. Choose the medoid: an actual stroke with the smallest total distance to the others.
5. Align the strokes to that representative sequence.
6. Calculate and save the per-position feature means and spreads.

At runtime, the new player is aligned to the saved reference mean. The app does not rebuild the professional collection on each upload or independently compare the user with every named athlete.

The reference-building sequence includes ten stored features; the default runtime scorer uses the nine described above. Both use DTW, but their selected feature sets are not identical.

## 14 Why our advice-phase correction was necessary

A sample observed during the player's preparation can be matched to a later reference position. If advice wording used only that destination index, it could call the observation “around contact.”

Our corrected scorer retains the DTW path and the source positions represented by resampled samples. When it identifies a maximum difference, it traces the contributing samples back to the unwarped player timeline. If several samples contribute, it uses their mean source-frame position.

The preparation/action/follow-through boundaries are mapped onto that source timeline too. This corrects a destination-based wording error without changing the underlying alignment or scoring formula.

These are still coarse phase regions relative to the estimated anchor. An incorrect original anchor can shift them relative to physical contact. DTW source tracing does not independently fix that detector error.

## 15 Distinctions worth remembering

- **Pose estimation** finds body locations in images.
- **Hit estimation** chooses an approximate action anchor.
- **Resampling** creates a common initial measurement layout.
- **DTW** finds an ordered, constrained time correspondence.
- **Path averaging** constructs the aligned player curve.
- **Statistical scoring** evaluates that curve against professional mean/spread.

DTW accommodates some timing differences. It does not reconstruct hidden anatomy, remove camera perspective, classify stroke quality, guarantee exact contact or prove that every matched pair is biomechanically equivalent.

A useful discussion answer is: “We use DTW to align corresponding parts of the player's and reference movement despite differences in local execution timing. We then calculate statistical similarity from the aligned geometric features. The alignment itself is not a trained model or the final technique score.”

Implementation: [reference.py](../padel/reference.py), especially `dtw`, `align_to` and `resample_positions`; and [scoring.py](../padel/scoring.py), especially `score_stroke`.
