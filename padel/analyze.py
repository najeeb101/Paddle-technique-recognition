"""analyze_clip: one intended stroke -> a reliable result or a readable failure.

If a required check fails, `failure` holds a code and a message and `strokes` is empty, so the app never
shows a misleading score. `confidence` is pose-based only for now (share of measured values and of frames
with the racket arm seen); distance from the reliable reference range is not part of it yet.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .features import FEATURES, fix_lr_all, stroke_features
from .advice import coaching_advice, relevant_deviations
from .presentation import aspect_scores, comparison_curves
from .scoring import DEFAULT_FEATURES, Deviation, load_reference, score_stroke
from .single_stroke import scoring_quality, select_stroke

MAX_CLIP_S = 20.0
WARN_ARM_FRACTION = 0.8  # below this the result carries a warning (proposal)

FAILURES = {
    "clip_too_long": "Clip is over 20 seconds. Trim it and try again.",
    "no_person": "No player detected. Step back so your whole body is visible.",
    "no_swing": "No stroke found. Make sure the swing is inside the clip.",
    "low_pose_quality": "We couldn't track your racket arm clearly through the stroke. Try another clip.",
    "unclear_swing": "We couldn't identify the main stroke clearly. Try another clip.",
}
PHASE = {"before": "before contact", "at": "at contact", "after": "after contact"}
JOINTS = {"elbow_angle": "Elbow", "knee_angle_dom": "Racket-side knee", "knee_angle_off": "Other knee"}
LABELS = {"shoulder_rotation": "Shoulder turn angle", "hip_rotation": "Hip turn angle",
          "separation": "Shoulder-hip separation", "torso_lean": "Torso lean angle"}


def feedback_text(d: Deviation) -> str:
    """One plain sentence for a deviation, e.g. 'Elbow is about 18 degrees more bent than the professionals at contact.'"""
    when = PHASE[d.phase]
    if d.feature == "timing":
        return f"Your trunk turn peaks about {d.size:.2f} s {d.direction} than the professionals', relative to contact."
    if d.feature == "wrist_height":
        return f"Racket wrist is about {d.size:.1f} torso lengths {d.direction} than the professionals {when}."
    n = round(d.size)
    if d.feature in JOINTS:
        how = "more bent" if d.direction == "lower" else "straighter"
        return f"{JOINTS[d.feature]} is about {n} degrees {how} than the professionals {when}."
    if d.feature == "shoulder_angle":
        how = "closer to the body" if d.direction == "lower" else "further from the body"
        return f"Racket arm is about {n} degrees {how} than the professionals {when}."
    return f"{LABELS.get(d.feature, d.feature)} is about {n} degrees {d.direction} than the professionals {when}."


def empty_result(clip: str, hand: str, stroke_type: str, fps: float, warnings=()) -> dict:
    # Multiple people are routine on a court; retain genuine lost-player/poor-tracking notices.
    warnings = [w for w in warnings if not w.startswith("more than one person in ")]
    return dict(clip=clip, hand=hand, stroke_type=stroke_type, fps=float(fps), n_swings_found=0,
                strokes=[], warnings=list(warnings), failure=None)


def failed(out: dict, code: str) -> dict:
    out["failure"] = {"code": code, "message": FAILURES[code]}
    out["strokes"] = []
    return out


def analyze_keypoints(kp: np.ndarray, fps: float, hand: str, stroke_type: str, ref: dict, clip: str = "",
                      warnings=(), observed: np.ndarray | None = None,
                      interpolated: np.ndarray | None = None, contact_hint: dict | None = None) -> dict:
    """One intended stroke -> zero or one scored result, never a score for each speed peak.

    Production callers pass the masks from prepare_keypoints. Direct callers without masks
    provide already-cleaned measurements; their finite confident points are treated as observed.
    """
    out = empty_result(clip, hand, stroke_type, fps, warnings)

    def fail(code):
        return failed(out, code)

    if len(kp) / fps > MAX_CLIP_S:
        return fail("clip_too_long")
    if not np.isfinite(kp[:, :, 0]).any():
        return fail("no_person")
    if observed is None:
        observed = np.isfinite(kp[..., :2]).all(axis=-1) & (kp[..., 2] >= 0.3)
    if interpolated is None:
        interpolated = np.zeros(kp.shape[:2], dtype=bool)
    # Apply precisely the same left/right corrections to the observation masks as to the joints.
    packed = fix_lr_all(np.concatenate([kp, observed[..., None], interpolated[..., None]], axis=-1))
    kp, observed, interpolated = packed[..., :3], packed[..., 3].astype(bool), packed[..., 4].astype(bool)
    selection = select_stroke(kp, fps, hand, observed=observed,
                              contact_hint=contact_hint if stroke_type == "backhand" else None)
    out["selection"] = selection.diagnostics
    if selection.failure:
        return fail(selection.failure)
    out["n_swings_found"] = 1
    start, contact, end = selection.window
    out["selection"]["window"] = dict(start_frame=start, contact_frame=contact, end_frame=end)
    enough, quality = scoring_quality(kp, observed, interpolated, selection.window, fps, hand)
    out["selection"]["pose_quality"] = quality
    if not enough:
        return fail("low_pose_quality")
    feat = stroke_features(kp, hand, fps)
    cols = [FEATURES.index(name) for name in DEFAULT_FEATURES]
    if np.isfinite(feat[start:end + 1, cols]).mean() < 0.6:
        return fail("low_pose_quality")
    r = score_stroke(feat[start:end + 1], contact - start, ref, max_deviations=None)
    if not np.isfinite(r.score):
        return fail("low_pose_quality")
    if quality["observed_fraction"] < WARN_ARM_FRACTION:
        out["warnings"].append("Some arm tracking was unclear. Treat this result with caution.")
    reported_scores = {k: round(v, 2) for k, v in r.feature_scores.items()}
    findings = relevant_deviations(r.deviations, r.feature_scores)
    out["strokes"].append(dict(
        start_frame=int(start), contact_frame=int(contact), end_frame=int(end),
        score=round(r.score, 1),
        confidence=round(min(r.coverage, quality["observed_fraction"]), 2),
        feature_scores=reported_scores,
        aspect_scores=aspect_scores(reported_scores),
        comparison=comparison_curves(feat[start:end + 1], contact - start, ref, reported_scores),
        feedback=[dict(feature=d.feature, phase=d.phase, direction=d.direction, size=round(d.size, 2),
                       unit={"wrist_height": "torso lengths", "timing": "seconds"}.get(d.feature, "degrees"),
                       text=feedback_text(d), **coaching_advice(d, stroke_type)) for d in findings],
        pose_quality=quality,
    ))
    return out


def clip_seconds(video: str | Path) -> float:
    """Length of a video in seconds from its header (0 if unknown)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n / fps if fps > 0 else 0.0


def analyze_clip(video: str | Path, hand: str, stroke_type: str, weights: str | Path,
                 ref_dir: str | Path = Path(__file__).resolve().parents[1] / "reference", progress=print, pose=None):
    """Full phone-clip analysis. Returns (result dict, cleaned keypoints or None).

    `progress` gets stage names; `pose(video, weights)` defaults to `padel.pose.clip_keypoints` (tests pass a fake).
    The result's `timings_s` holds seconds per stage, for the latency measurement.
    """
    use_ball_cue = pose is None and stroke_type == "backhand"
    if pose is None:
        from .pose import clip_keypoints as pose

    ref = load_reference(Path(ref_dir) / f"{stroke_type}.npz")
    if clip_seconds(video) > MAX_CLIP_S:
        return failed(empty_result(Path(video).name, hand, stroke_type, 0.0), "clip_too_long"), None
    progress("pose")
    t0 = time.perf_counter()
    p = pose(video, weights)
    t1 = time.perf_counter()
    progress("analysis")
    contact_hint = None
    if use_ball_cue:
        from .contact import ball_contact
        contact_hint = ball_contact(video, p["keypoints"], p["fps"], hand)
    result = analyze_keypoints(p["keypoints"], p["fps"], hand, stroke_type, ref, clip=Path(video).name,
                               warnings=p["warnings"], observed=p.get("observed"), interpolated=p.get("interpolated"),
                               contact_hint=contact_hint)
    result["timings_s"] = {"pose": round(t1 - t0, 2), "analysis": round(time.perf_counter() - t1, 2)}
    return result, p["keypoints"]
