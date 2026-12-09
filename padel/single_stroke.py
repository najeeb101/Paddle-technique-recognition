"""Select one motion episode, then independently check whether it can be scored.

Selection uses motion, never the professional reference or a technique score. Preparation and
follow-through are optional context. Ambiguous separated episodes and unobserved main action
are refused rather than replaced with a better-tracked preparatory movement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import as_right_handed
from .pose import _runs
from .swings import smooth_speed, swing_speed


@dataclass
class Selection:
    window: tuple[int, int, int] | None = None
    failure: str | None = None
    diagnostics: dict = field(default_factory=dict)


def _point_speed(p: np.ndarray, joint: int, fps: float) -> np.ndarray:
    centre = p[:, [5, 6, 11, 12]].mean(axis=1)
    torso = np.linalg.norm(p[:, [5, 6]].mean(axis=1) - p[:, [11, 12]].mean(axis=1), axis=1)
    speed = np.full(len(p), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        speed[1:] = np.linalg.norm(np.diff(p[:, joint] - centre, axis=0), axis=1) / torso[1:] * fps
    speed[~np.isfinite(speed)] = np.nan
    return speed


def _bridge_quiet(active: np.ndarray, known: np.ndarray, frames: int) -> np.ndarray:
    """Group brief quiet pauses, but never bridge a gap with no measured arm motion."""
    out = active.copy()
    for a, b in _runs(~active):
        if a and b < len(out) and b - a <= frames and known[a:b].all():
            out[a:b] = True
    return out


def _contact_peak(kp: np.ndarray, observed: np.ndarray, wrist: np.ndarray, elbow: np.ndarray,
                  a: int, b: int, fps: float, hand: str, high: float) -> tuple[int | None, dict]:
    """Compare supported peaks without letting an unsure reacquisition dominate.

    Ordinary peaks keep their existing motion support. Only a joint recently returning from
    a long missing run with local observed confidence below .5 has its contribution reduced.
    Confidence here measures motion evidence, never the player's technique. A reliable elbow
    can still support a hit when the wrist is uncertain; complete swing phases are not needed.
    """
    n = min(b - a, max(3, round(0.1 * fps)))
    values = np.fmax(wrist[a:b], 1.5 * elbow[a:b])
    support = np.convolve(values, np.ones(n) / n, mode="same")
    original = int(np.argmax(support))
    peaks = set(np.flatnonzero((support >= np.r_[-np.inf, support[:-1]]) &
                              (support > np.r_[support[1:], -np.inf]) & (support > high)).tolist())
    peaks.add(original)
    radius = max(1, round(.1 * fps))
    recent = max(1, round(.15 * fps))
    joints = [10, 8] if hand == "right" else [9, 7]
    reacquired = {}
    for j in joints:
        usable = np.isfinite(kp[:, j, :2]).all(axis=1) & (kp[:, j, 2] > 0)
        mask = np.zeros(len(kp), dtype=bool)
        for start, end in _runs(~usable):
            if start > 0 and end < len(kp) and end - start > round(.1 * fps):
                mask[end:min(len(kp), end + recent + 1)] = True
        reacquired[j] = mask
    rows = []
    for offset in sorted(peaks):
        c = a + offset
        lo, hi = max(0, c - radius), min(len(kp), c + radius + 1)
        factors, reduced = [], []
        for j in joints:
            seen = observed[lo:hi, j]
            conf = float(np.median(kp[lo:hi, j, 2][seen])) if seen.any() else 0.
            # The speed peak uses neighbouring samples too; inspect the whole local
            # neighbourhood rather than a single frame at the reacquisition boundary.
            weak_return = bool(reacquired[j][lo:hi].any() and conf < .5)
            factors.append(float(np.clip(conf, 0, 1)) if weak_return else 1.)
            if weak_return:
                reduced.append(j)
        evidence = np.fmax(wrist[a:b] * factors[0], 1.5 * elbow[a:b] * factors[1])
        supported = float(np.convolve(evidence, np.ones(n) / n, mode="same")[offset])
        rows.append(dict(frame=c, motion_support=round(float(support[offset]), 4),
                         selection_support=round(supported, 4), reduced_joints=reduced,
                         _support=supported))
    initial = next(row for row in rows if row["frame"] == a + original)
    # Do not globally prefer confidence or the first peak: that can select preparation.
    best = initial if not initial["reduced_joints"] else max(rows, key=lambda r: (r["_support"], r["motion_support"]))
    contact = best["frame"] if best["_support"] > high else None
    for row in rows:
        row.pop("_support")
    return contact, dict(initial_contact_frame=a + original, contact_candidates=rows,
                         contact_refined=contact is not None and contact != a + original)


def select_stroke(kp: np.ndarray, fps: float, hand: str, *, observed: np.ndarray | None = None,
                  contact_hint: dict | None = None) -> Selection:
    """Find a dominant sustained arm-motion episode; return zero or one window.

    Wrist motion is primary, elbow motion supplies independent support during occlusion. Both
    use body-relative distances. Integrated motion, not the largest instantaneous sample, ranks
    episodes. Shoulder-line motion is a small optional supporting cue, never a required phase.
    """
    if len(kp) < 3:
        return Selection(failure="no_swing")
    if observed is None:
        observed = np.isfinite(kp[..., :2]).all(axis=-1) & (kp[..., 2] >= .3)
    p = as_right_handed(kp, hand)
    raw_wrist = swing_speed(kp, hand, fps)
    raw_elbow = _point_speed(p, 8, fps)
    raw_activity = np.fmax(raw_wrist, 1.5 * raw_elbow)
    wrist = smooth_speed(raw_wrist, fps)
    elbow = smooth_speed(raw_elbow, fps)
    activity = np.fmax(wrist, 1.5 * elbow)
    known = np.isfinite(activity)
    if known.sum() < 3:
        return Selection(failure="low_pose_quality")
    # A tightly trimmed/compact stroke need not contain a long idle period. The quiet tail of
    # the distribution estimates background motion without treating the whole action as noise.
    baseline = float(np.nanpercentile(activity, 10))
    high = max(2.0, 2.0 * baseline)
    low = max(0.4, min(1.5 * baseline, 0.5 * high))
    active = _bridge_quiet(known & (activity > low), known, round(0.12 * fps))
    candidates = []
    for a, b in _runs(active):
        # A single bad coordinate causes at most two speed samples; require movement across
        # several samples, without requiring preparation or a long follow-through.
        if b - a < max(3, round(0.08 * fps)):
            continue
        if np.count_nonzero(raw_activity[a:b] > low) < max(3, round(0.08 * fps)):
            continue
        values = activity[a:b]
        if not np.any(values > high):
            continue
        # A moving-average neighbourhood makes an isolated one-frame speed spike insufficient.
        n = min(len(values), max(3, round(0.1 * fps)))
        support = np.convolve(values, np.ones(n) / n, mode="same")
        if support.max() <= high:
            continue
        contact = a + int(np.nanargmax(support))
        strength = float(np.maximum(values - low, 0).sum() / fps)
        # Projected shoulder turn is optional supporting evidence, not a technique judgement.
        line = p[a:b, 6] - p[a:b, 5]
        valid = np.isfinite(line).all(axis=1) & (np.linalg.norm(line, axis=1) > 1e-6)
        if valid.sum() >= 3:
            angle = np.unwrap(np.arctan2(line[valid, 1], line[valid, 0]))
            strength *= 1 + min(0.15, float(np.abs(np.diff(angle)).sum()) / np.pi * 0.15)
        candidates.append(dict(start=a, end=b - 1, contact=contact, strength=strength))
    details = dict(candidate_episodes=len(candidates), threshold=round(high, 3),
                   episodes=[{k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()} for c in candidates])
    if not candidates:
        return Selection(failure="no_swing", diagnostics=details)
    ranked = sorted(candidates, key=lambda c: c["strength"], reverse=True)
    best = ranked[0]
    # Two similarly strong separated actions are not resolved by choosing the higher score.
    if len(ranked) > 1 and ranked[1]["strength"] >= 0.75 * best["strength"]:
        return Selection(failure="unclear_swing", diagnostics=details)
    c, contact_details = _contact_peak(kp, observed, wrist, elbow, best["start"], best["end"] + 1,
                                       fps, hand, high)
    details.update(contact_details)
    ball_supported = False
    if contact_hint is not None:
        h = contact_hint["frame"]
        # Refine an existing episode, including its short quiet pauses. The wrist need not
        # be fastest at impact. No ball hint can create an episode or select outside it.
        ball_supported = (best["start"] <= h <= best["end"] and known[h])
        details["ball_contact"] = dict(contact_hint, used=bool(ball_supported))
        if ball_supported:
            c = h
            details["contact_refined"] = c != details["initial_contact_frame"]
    if c is None:
        return Selection(failure="unclear_swing", diagnostics=details)
    a = max(0, best["start"] - round(0.1 * fps), c - round(0.7 * fps))
    b = min(len(kp) - 1, best["end"] + round(0.1 * fps), c + round(0.7 * fps))
    details["selected_contact_frame"] = c
    details["anchor_source"] = "wrist" if np.isfinite(wrist[c]) and wrist[c] >= 1.5 * np.nan_to_num(elbow[c]) else "elbow"
    if ball_supported:
        details["anchor_source"] = "ball_trajectory"
    return Selection((a, c, b), diagnostics=details)


def scoring_quality(kp: np.ndarray, observed: np.ndarray, interpolated: np.ndarray,
                    window: tuple[int, int, int], fps: float, hand: str) -> tuple[bool, dict]:
    """Require usable racket-arm evidence near the action, not all 17 joints in every frame.

    Short interpolations are usable but reported separately. Eligibility uses coverage inside
    the action interval: a wrist disappearing later in the follow-through must not veto a
    sufficiently observed action. Face/non-racket arm points are irrelevant to this gate;
    overall feature availability is checked by the caller.
    """
    a, c, b = window
    arm = [6, 8, 10] if hand == "right" else [5, 7, 9]
    usable = np.isfinite(kp[:, arm, :2]).all(axis=2) & (kp[:, arm, 2] > 0)
    measured = observed[:, arm].all(axis=1)
    arm_seen = usable.all(axis=1)
    lo, hi = max(0, c - round(0.15 * fps)), min(len(kp), c + round(0.15 * fps) + 1)
    critical = usable[lo:hi]
    measured_critical = observed[lo:hi, arm]
    # Keep the full overlapping gap length for diagnostics, but do not use it as a veto:
    # most of that gap may lie after the action interval. Coverage below measures what is
    # actually missing near the selected action, independently of later follow-through.
    gaps = [max((end - start for start, end in _runs(~usable[:, j]) if start < hi and end > lo), default=0)
            for j in range(3)]
    window_fraction = float(arm_seen[a:b + 1].mean())
    quality = dict(frames=b - a + 1, confident_fraction=round(window_fraction, 2),
                   observed_fraction=round(float(measured[a:b + 1].mean()), 2),
                   interpolated_fraction=round(float(interpolated[a:b + 1, arm].any(axis=1).mean()), 2),
                   critical_observed_fraction=round(float(measured_critical.mean()), 2),
                   critical_usable_fraction=round(float(critical.mean()), 2),
                   critical_longest_gap_frames=max(gaps, default=0))
    usable_fraction = float(critical.mean()) if critical.size else 0.0
    enough = (hi - lo >= 3 and window_fraction >= 0.5 and usable_fraction >= 0.8
              and float(measured_critical.mean()) >= 0.6)
    return bool(enough), quality
