"""Phone clip -> one player's keypoints: run the pose model, keep one person, drop unsure points, fill short gaps, smooth.

Missing keypoints are stored as x = y = NaN and conf = 0 (design.md sections 3.1, 6.2 and 6.3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

MISSING = np.array([np.nan, np.nan, 0.0])


def _runs(mask: np.ndarray):
    """Yield (start, end) of each run of True values in a 1-D mask, end exclusive."""
    f, T = 0, len(mask)
    while f < T:
        if not mask[f]:
            f += 1
            continue
        g = f
        while g < T and mask[g]:
            g += 1
        yield f, g
        f = g


def clean_keypoints(kp: np.ndarray, min_conf: float = 0.3, max_gap: int = 3) -> np.ndarray:
    """Mark points with conf below `min_conf` as missing, then fill gaps of up to `max_gap` frames linearly.

    Longer gaps, and gaps touching the start or end of the clip, stay missing (no guessing past the data).
    """
    out = np.array(kp, dtype=float)
    bad = ~(out[:, :, 2] >= min_conf)  # also catches NaN conf
    out[bad] = MISSING
    T = len(out)
    for j in range(out.shape[1]):
        for f, g in _runs(bad[:, j]):
            if f == 0 or g == T or g - f > max_gap:
                continue
            a, b = out[f - 1, j], out[g, j]
            w = (np.arange(f, g) - (f - 1)) / (g - (f - 1))
            out[f:g, j] = a + w[:, None] * (b - a)
    return out


def smooth_keypoints(kp: np.ndarray, window: int = 7, order: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing of x, y on each unbroken run of valid frames; runs shorter than `window` are kept as is."""
    out = np.array(kp, dtype=float)
    ok = np.isfinite(out[:, :, 0])
    for j in range(out.shape[1]):
        for f, g in _runs(ok[:, j]):
            if g - f >= window:
                out[f:g, j, :2] = savgol_filter(out[f:g, j, :2], window, order, axis=0)
    return out


def prepare_keypoints(raw: np.ndarray, fps: float, min_conf: float = 0.3, max_gap_s: float = 0.1) -> dict:
    """Clean a clip while retaining which points were observed versus interpolated.

    The time-based gap limit matches three frames at 30 fps. Smoothing never joins the remaining
    missing runs. Observation masks are kept separately: interpolation is not another observation.
    """
    work = np.array(raw, dtype=float, copy=True)
    observed = np.isfinite(work[..., :2]).all(axis=-1) & (work[..., 2] >= min_conf)
    # Reject an isolated coordinate that jumps far out and immediately back. Do this before
    # Savitzky-Golay smoothing can spread a one-frame detector error into a plausible motion.
    if len(work) >= 3:
        torso = np.linalg.norm(work[:, [5, 6], :2].mean(axis=1) - work[:, [11, 12], :2].mean(axis=1), axis=1)
        scale = float(np.nanmedian(torso))
        if np.isfinite(scale) and scale > 0:
            before = np.linalg.norm(work[1:-1, :, :2] - work[:-2, :, :2], axis=2) / scale
            after = np.linalg.norm(work[2:, :, :2] - work[1:-1, :, :2], axis=2) / scale
            across = np.linalg.norm(work[2:, :, :2] - work[:-2, :, :2], axis=2) / scale
            spike = (observed[:-2] & observed[1:-1] & observed[2:] &
                     (np.minimum(before, after) > 22.5 / fps) &
                     (across < 0.25 * np.minimum(before, after)))
            observed[1:-1] &= ~spike
    work[~observed, 2] = 0
    clean = clean_keypoints(work, min_conf=min_conf, max_gap=max(0, round(max_gap_s * fps)))
    interpolated = ~observed & np.isfinite(clean[..., :2]).all(axis=-1) & (clean[..., 2] > 0)
    return dict(keypoints=smooth_keypoints(clean).astype(np.float32), observed=observed,
                interpolated=interpolated)


def largest_person(boxes: np.ndarray) -> int | None:
    """Index of the box (x1, y1, x2, y2) with the largest area, or None when there are no boxes."""
    if len(boxes) == 0:
        return None
    b = np.asarray(boxes, dtype=float)
    return int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))


def box_iou(a: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection over union of box `a` with each of `boxes` (all x1, y1, x2, y2)."""
    b = np.asarray(boxes, dtype=float)
    w = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = w * h
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])  # noqa: E731
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def extract_keypoints(frames, detect, min_iou: float = 0.1, reset_after: int = 15):
    """Run `detect(frame) -> (boxes (n,4), keypoints (n,17,3))` on every frame and follow one person.

    The player is the largest person when first seen; after that, the box that overlaps the player's last box
    most (IoU at least `min_iou`), so the analysis does not jump to a partner or passer-by who looks bigger in
    some frames. If the player is not found for `reset_after` frames, the largest person is taken again.
    Returns ((T,17,3) float32 keypoints, list of warnings). Frames without the player are all missing.
    """
    rows, n_none, n_many, n_lost = [], 0, 0, 0
    last, missed = None, 0
    for frame in frames:
        boxes, kps = detect(frame)
        i = None
        if len(boxes):
            n_many += len(boxes) > 1
            if last is None or missed >= reset_after:
                i = largest_person(boxes)
            else:
                iou = box_iou(last, boxes)
                i = int(np.argmax(iou)) if iou.max() >= min_iou else None
                n_lost += i is None
        if i is None:
            n_none += not len(boxes)
            missed += 1
            rows.append(np.tile(MISSING, (17, 1)))
        else:
            last, missed = np.asarray(boxes[i], dtype=float), 0
            rows.append(kps[i])
    warnings = []
    if n_many:
        warnings.append(f"more than one person in {n_many} frames; followed the player first seen as the largest")
    if n_lost:
        warnings.append(f"player not found among the people detected in {n_lost} frames")
    if n_none:
        warnings.append(f"no person in {n_none} frames")
    return np.array(rows, dtype=np.float32).reshape(-1, 17, 3), warnings


def yolo_detector(weights: str | Path, device: str | None = None):
    """Wrap an Ultralytics YOLO pose model as a `detect` function for `extract_keypoints`.

    `device` is "cpu", "0" (first GPU) or None to let Ultralytics pick (a CUDA GPU if PyTorch can see one).
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(frame):
        r = model(frame, verbose=False, device=device)[0]
        if r.keypoints is None or r.keypoints.conf is None:
            return np.zeros((0, 4)), np.zeros((0, 17, 3))
        xy, conf = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()
        return r.boxes.xyxy.cpu().numpy(), np.concatenate([xy, conf[..., None]], axis=2)

    return detect


def video_frames(path: str | Path):
    """Return (fps, generator of BGR frames) for a video file."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")

    def gen():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()

    return cap.get(cv2.CAP_PROP_FPS), gen()


def clip_keypoints(video: str | Path, weights: str | Path):
    """Full day-11 pipeline for one clip. Returns dict(raw, keypoints, fps, warnings)."""
    fps, frames = video_frames(video)
    raw, warnings = extract_keypoints(frames, yolo_detector(weights))
    return dict(raw=raw, fps=fps, warnings=warnings, **prepare_keypoints(raw, fps))
