"""Additional views of existing scores; no changes to scoring, findings or contact detection."""
from __future__ import annotations

import math
import numpy as np

from .advice import FEATURE_LABELS
from .reference import CONTACT_STEP, align_to, resample

ASPECTS = (
    ("arm", "Arm position", ("elbow_angle", "shoulder_angle")),
    ("knees", "Knee bend", ("knee_angle_dom", "knee_angle_off")),
    ("body", "Body posture", ("shoulder_rotation", "hip_rotation", "separation", "torso_lean")),
    ("hand", "Wrist height", ("wrist_height",)),
)


def display_score(value: float | None) -> str:
    """Same rounding as the web page's Math.round, including x.5 ties."""
    return str(math.floor(float(value) + 0.5)) if value is not None and math.isfinite(value) else "-"


def aspect_scores(feature_scores: dict[str, float]) -> list[dict]:
    """Group already reported 0..1 feature scores; do not silently grade a missing component."""
    out = []
    for key, label, features in ASPECTS:
        values = [feature_scores.get(f) for f in features]
        complete = all(v is not None and math.isfinite(v) for v in values)
        score = round(float(np.mean(values)) * 100, 1) if complete else None
        out.append(dict(key=key, label=label, score=score, features=list(features)))
    return out


def _numbers(x: np.ndarray) -> list[float | None]:
    return [round(float(v), 3) if np.isfinite(v) else None for v in x]


def comparison_curves(feat: np.ndarray, contact: int, ref: dict, scores: dict[str, float]) -> dict:
    """Reproduce the scorer's exact alignment for display, using only the features it scored.

    Kept separate so the scorer's decisions, calculations and return values are unchanged. The band is
    the reference mean +/- its stored standard deviation, not a confidence interval or min/max envelope.
    """
    seq = resample(feat, contact)
    names, scale = ref["names"], ref["scale"]
    use = [i for i, name in enumerate(names) if name in scores and np.isfinite(seq[:, i]).all()]
    if not use:
        return dict(progress=[], contact_index=CONTACT_STEP, curves=[])
    aligned = align_to(seq[:, use] / scale[use], ref["mean"][:, use] / scale[use]) * scale[use]
    curves = []
    for k, j in enumerate(use):
        name = names[j]
        curves.append(dict(
            feature=name, label=FEATURE_LABELS.get(name, name),
            unit="torso lengths" if name == "wrist_height" else "degrees",
            score=round(scores[name] * 100, 1),
            player=_numbers(aligned[:, k]), professionals=_numbers(ref["mean"][:, j]),
            low=_numbers(ref["mean"][:, j] - ref["std"][:, j]),
            high=_numbers(ref["mean"][:, j] + ref["std"][:, j]),
        ))
    return dict(progress=_numbers(np.linspace(0, 100, len(seq))), contact_index=CONTACT_STEP, curves=curves)
