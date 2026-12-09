"""Optional backhand contact evidence from a visible yellow-green ball.

Pose speed can peak during recovery when crossed arms are mislocalised. A short, consistent
ball track with a sharp velocity change near the racket hand supplies independent timing.
This colour/trajectory cue is deliberately conservative, not a general ball detector. No
usable or unambiguous track means no hint; motion selection and its quality gates still run.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .pose import video_frames


def ball_candidates(frame: np.ndarray, scale: float) -> np.ndarray:
    """Small compact yellow-green regions; coordinates are local to the supplied image."""
    import cv2

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([22, 90, 110]), np.array([48, 255, 255]))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    rows = []
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if (max(3, (scale * .025) ** 2) < area < (scale * .13) ** 2
                and .25 < w / h < 4 and area / (w * h) >= .35):
            rows.append([*centres[i], float(area)])
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def ball_tracks(candidates: list[np.ndarray], scale: float, fps: float) -> list[np.ndarray]:
    """Associate regions using short-term motion and stable area; allow brief occlusion."""
    tracks = []
    for t, points in enumerate(candidates):
        active = [tr for tr in tracks if t - tr[-1][0] <= max(1, round(.17 * fps))]
        used = set()
        if len(points) and active:
            costs = np.zeros((len(active), len(points)))
            for i, tr in enumerate(active):
                dt = t - tr[-1][0]
                last = np.asarray(tr[-1][1:3])
                predicted = last
                if len(tr) > 1:
                    velocity = (last - tr[-2][1:3]) / (tr[-1][0] - tr[-2][0])
                    predicted = last + velocity * dt
                ratio = points[:, 2] / np.median(np.asarray(tr)[-5:, 3])
                costs[i] = np.linalg.norm(points[:, :2] - predicted, axis=1) / scale + .5 * np.abs(np.log(ratio))
                costs[i, (ratio < .45) | (ratio > 2.2)] = 100
            ii, jj = linear_sum_assignment(costs)
            for i, j in zip(ii, jj):
                tr = active[i]
                step = np.linalg.norm(points[j, :2] - tr[-1][1:3]) / scale
                if costs[i, j] < .7 and step < 27 * (t - tr[-1][0]) / fps:
                    tr.append([t, *points[j]])
                    used.add(j)
        tracks.extend([[t, *point]] for j, point in enumerate(points) if j not in used)
    return [np.asarray(tr, dtype=float) for tr in tracks if len(tr) >= 8]


def contact_from_tracks(tracks: list[np.ndarray], kp: np.ndarray, scale: float,
                        fps: float, hand: str) -> dict | None:
    """Fit smooth flight plus one velocity change. A toss/apex alone is smooth flight.

    Fit x/y = position + velocity*t + acceleration*t² + impulse*max(t-contact, 0).
    Require three actual observations on each side, low fitting error, a substantial velocity
    change and a much better fit than smooth flight. Distinct plausible impacts are ambiguous.
    All lengths are relative to torso size and all time windows use seconds.
    """
    wrist = 10 if hand == "right" else 9
    radius = max(3, round(.23 * fps))
    findings = []
    for track in tracks:
        a = np.asarray(track, dtype=float).copy()
        a[:, 1:3] /= scale
        if np.linalg.norm(np.ptp(a[:, 1:3], axis=0)) < .7:
            continue
        # Impact can fall between decoded frames, particularly at 25 fps. Fit half-frame
        # positions, then return the nearest available frame for the existing scorer.
        for fitted in np.arange(a[2, 0], min(len(kp) - .5, a[-3, 0] + .5), .5):
            c = int(np.floor(fitted + .5))
            v = a[np.abs(a[:, 0] - fitted) <= radius]
            ts = (v[:, 0] - fitted) / fps
            if np.count_nonzero(ts < 0) < 3 or np.count_nonzero(ts > 0) < 3:
                continue
            xy = v[:, 1:3]
            x = np.column_stack([np.ones(len(ts)), ts, ts ** 2, np.maximum(ts, 0)])
            beta = np.linalg.lstsq(x, xy, rcond=None)[0]
            residual = float(np.mean(np.sum((x @ beta - xy) ** 2, axis=1)))
            smooth = x[:, :3]
            fit = smooth @ np.linalg.lstsq(smooth, xy, rcond=None)[0]
            smooth_error = float(np.mean(np.sum((fit - xy) ** 2, axis=1)))
            improvement = smooth_error / (residual + 1e-8)
            jump = float(np.linalg.norm(beta[3]))
            point = kp[c, wrist]
            distance = float(np.linalg.norm(point[:2] / scale - beta[0]))
            if (point[2] > 0 and np.isfinite(distance) and distance < 1.5
                    and jump > 3 and improvement > 8 and residual < .025 ** 2):
                findings.append(dict(frame=c, fit_error=round(residual ** .5, 4),
                                     improvement=round(improvement, 2), velocity_change=round(jump, 2),
                                     observed_points=len(v), _strength=improvement))
    if not findings:
        return None
    best = max(findings, key=lambda f: f["_strength"])
    # Neighbouring fits describe the same impact. Separate strong impacts do not pick one.
    if any(abs(f["frame"] - best["frame"]) > round(.2 * fps) for f in findings):
        return None
    return {k: v for k, v in best.items() if not k.startswith("_")}


def ball_contact(video, kp: np.ndarray, fps: float, hand: str) -> dict | None:
    """Read a bounded area around the tracked player's upper body; never load the video at once."""
    if len(kp) < 8 or not np.isfinite(fps) or fps <= 0:
        return None
    xy = np.asarray(kp[..., :2], dtype=float).copy()
    xy[kp[..., 2] <= 0] = np.nan
    torso = np.linalg.norm(xy[:, [5, 6]].mean(axis=1) - xy[:, [11, 12]].mean(axis=1), axis=1)
    valid = torso[np.isfinite(torso) & (torso > 0)]
    if not len(valid):
        return None
    scale = float(np.median(valid))
    upper = xy[:, 5:13]
    upper = upper[np.isfinite(upper).all(axis=-1)]
    if not len(upper):
        return None
    bounds = np.quantile(upper, [.01, .99], axis=0)
    lo = np.maximum(0, np.floor(bounds[0] - 1.2 * scale)).astype(int)
    hi = np.ceil(bounds[1] + 1.2 * scale).astype(int)
    _, frames = video_frames(video)
    candidates = []
    for frame in frames:
        crop = frame[lo[1]:hi[1], lo[0]:hi[0]]
        points = ball_candidates(crop, scale) if crop.size else np.empty((0, 3))
        points[:, :2] += lo
        candidates.append(points)
    return contact_from_tracks(ball_tracks(candidates, scale, fps), kp, scale, fps, hand)
