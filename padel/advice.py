"""Select relevant measured differences and explain them to the player.

The display threshold does not alter scores or define coach-validated faults. Coaching cues are
adapted from the primary sources recorded in docs/advice-sources.md. Image-plane shoulder/hip
directions are deliberately not presented as measurements of 3D rotation or rotation timing.
"""
from __future__ import annotations

import math

from .scoring import Deviation

# Initial display threshold, not a coach-validated boundary between correct and incorrect.
ADVICE_SCORE_LIMIT = 0.90


def relevant_deviations(candidates: list[Deviation], feature_scores: dict[str, float]) -> list[Deviation]:
    """Keep every below-threshold measurement, ordered from weakest to strongest.

    Do not force advice for near-matching measurements or infer a quota from the overall score.
    Missing/non-finite scores cannot support a recommendation.
    """
    supported = [d for d in candidates if (value := feature_scores.get(d.feature)) is not None
                 and math.isfinite(value) and value < ADVICE_SCORE_LIMIT]
    return sorted(supported, key=lambda d: feature_scores[d.feature])

PHASES = {"before": "during preparation", "at": "around contact", "after": "during the follow-through"}

# Kept in the implementation and project notes, not added to the player's results screen.
SOURCES = {
    "lta_groundstrokes": "https://www.ltapadel.org.uk/play/padel-tips-and-techniques/forehands-and-backhands",
    "tps_forehand": "https://thepadelschool.com/resources/blog/tips-for-a-better-forehand",
    "tps_forehand_steps": "https://thepadelschool.com/resources/padel-tips/the-padel-forehand",
    "knltb": "https://www.knltb.nl/media/rulnkr5n/kijkwijzer-padel.pdf",
}

FEATURE_LABELS = {
    "elbow_angle": "Racket elbow", "shoulder_angle": "Racket arm position",
    "knee_angle_dom": "Racket-side knee", "knee_angle_off": "Other knee",
    "shoulder_rotation": "Shoulder position", "hip_rotation": "Hip position",
    "separation": "Shoulders and hips", "torso_lean": "Body lean",
    "wrist_height": "Racket hand height", "timing": "Body turn timing",
}


def coaching_advice(d: Deviation, stroke_type: str) -> dict[str, str]:
    """Explain any supported feature/direction/phase, without changing the underlying finding."""
    when = PHASES[d.phase]
    stroke = stroke_type.lower()
    label = FEATURE_LABELS.get(d.feature, "Movement")
    lower = d.direction == "lower"
    if d.size == 0:
        return dict(title=label, observation=f"Your {label.lower()} matches the professionals {when}.",
                    suggestion="Keep this part of your movement comfortable and repeatable.",
                    practice=f"Repeat five easy {stroke}s, keeping the same relaxed movement.")

    if d.feature == "elbow_angle":
        observation = f"Your racket elbow is {'more bent' if lower else 'straighter'} than the professionals {when}."
        if lower:
            title = "Give your swing some room"
            suggestion = {
                "before": "Leave a little space between your racket elbow and your body as you prepare; keep the take-back compact.",
                "at": "Create a comfortable hitting distance so your arm can extend naturally without becoming cramped.",
                "after": "Let your racket arm continue forward before it folds back toward your body.",
            }[d.phase]
        else:
            title = "Keep your racket arm relaxed"
            suggestion = {
                "before": "Prepare with a comfortable elbow bend rather than holding the arm rigidly outstretched.",
                "at": "Let the arm extend smoothly through the shot without forcing the elbow straight.",
                "after": "Allow the elbow to soften as you finish instead of holding a rigid arm.",
            }[d.phase]
        practice = f"Make five slow {stroke}s with a relaxed arm, then repeat at normal speed without adding force."

    elif d.feature == "shoulder_angle":
        observation = f"Your racket arm is {'closer to' if lower else 'further from'} your body than the professionals {when}."
        title = "Create room for your swing" if lower else "Avoid stretching for the shot"
        suggestion = (
            "Use small adjustment steps to leave room beside your body; let the elbow move freely instead of squeezing it against your ribs."
            if lower else
            "Move into a comfortable hitting position so your arm does not have to reach far away from your body."
        )
        if d.phase == "after":
            suggestion = ("Let the arm finish freely before returning it to the ready position." if lower else
                          "Finish the swing naturally, then bring the racket back into a comfortable ready position.")
        practice = f"Rehearse five {stroke}s with one small positioning step before each swing; look for comfortable space around the elbow."

    elif d.feature in ("knee_angle_dom", "knee_angle_off"):
        side = "racket-side" if d.feature == "knee_angle_dom" else "other"
        observation = f"Your {side} knee is {'more bent' if lower else 'straighter'} than the professionals {when}."
        title = "Keep a comfortable knee bend" if not lower else "Avoid crouching too deeply"
        if lower:
            suggestion = "Try a slightly taller stance while keeping the knee soft; use the bend needed for the ball's height."
            if d.phase == "after":
                suggestion = "Let your legs rise naturally as the stroke finishes, then return to a comfortable ready stance."
        else:
            suggestion = "Start with a little more knee bend and let your legs help you reach the ball's height."
            if d.phase == "at":
                suggestion = "Keep the knee soft through the shot rather than straightening it abruptly as you swing."
            elif d.phase == "after":
                suggestion = "Allow a smooth leg extension through the finish, then recover with soft knees."
        practice = (f"Make five easy {stroke}s and pause briefly {when}; compare your {side} knee position with the movement chart.")

    elif d.feature == "wrist_height":
        observation = f"Your racket hand is {'lower' if lower else 'higher'} than the professionals {when}."
        title = "Match your hand height to the shot"
        if d.phase == "before":
            suggestion = ("Prepare your hand a little higher for a standard groundstroke; use your legs to adjust to a low ball."
                          if lower else "Try a lower, compact preparation for a standard groundstroke rather than lifting your hand high.")
        elif d.phase == "at":
            suggestion = ("For a standard groundstroke, adjust your position so the hand can travel comfortably near waist height; let your legs handle a lower ball."
                          if lower else "For a standard groundstroke, practise a comfortable waist-level hand path instead of lifting through the shot.")
        else:
            suggestion = ("Let the hand continue forward into a relaxed finish instead of dropping it immediately."
                          if lower else "Keep the finish controlled and bring the hand back to ready without lifting it unnecessarily.")
        practice = f"Rehearse five gentle, waist-level {stroke}s; keep the hand path compact and let the finish happen naturally."

    elif d.feature == "torso_lean":
        side = "away from" if lower else "toward"
        observation = f"Your upper body leans more {side} your racket side than the professionals {when}."
        title = "Keep your upper body centred"
        suggestion = "Use small positioning steps and a comfortable knee bend so you can swing without reaching sideways with your upper body."
        if d.phase == "after":
            suggestion = "Finish with your weight comfortably supported, then recover to ready rather than continuing to fall sideways."
        practice = f"Make five slow {stroke}s and hold the finish for a moment; check that you can return to ready without an extra recovery lunge."

    elif d.feature in ("shoulder_rotation", "hip_rotation", "separation"):
        body = {"shoulder_rotation": "shoulder position", "hip_rotation": "hip position",
                "separation": "shoulder-to-hip alignment"}[d.feature]
        observation = f"Your {body} differs from the professionals {when}."
        title = {"shoulder_rotation": "Include your body in the swing", "hip_rotation": "Let your hips move comfortably",
                 "separation": "Coordinate your shoulders and hips"}[d.feature]
        # A signed image-line angle cannot say whether the player needs more/less 3D turn.
        suggestion = {
            "before": "Rehearse a comfortable body turn as you prepare, with your shoulders and hips participating instead of taking the racket back with the arm alone.",
            "at": "Let a comfortable body turn support the compact arm swing; avoid forcing extra twist to chase a number.",
            "after": "Let your shoulders and hips complete the movement comfortably, then recover together to the ready position.",
        }[d.phase]
        if d.feature == "hip_rotation":
            suggestion = {
                "before": "Set your feet comfortably and allow your hips to turn with your preparation rather than keeping the lower body fixed.",
                "at": "Let your feet and hips accommodate the swing naturally; use small steps to find a comfortable position.",
                "after": "Let the hips settle with the finish and reset your feet for the next shot.",
            }[d.phase]
        practice = f"Make five slow {stroke}s with a small, coordinated body turn; compare this part of the movement in the chart before adding speed."

    elif d.feature == "timing":
        observation = f"Your body turn peaks {d.direction} than the professionals relative to contact."
        title = "Connect your preparation and swing"
        suggestion = ("Begin the comfortable body turn sooner so the arm does not have to rush the shot." if d.direction == "later"
                      else "Connect the preparation to the forward swing smoothly rather than finishing the turn and waiting.")
        practice = f"Repeat five relaxed {stroke}s with one continuous preparation-to-finish rhythm."
    else:
        observation = f"Your movement differs from the professionals {when}."
        title, suggestion = label, "Compare this movement in your video and repeat it slowly with a comfortable swing."
        practice = f"Make five easy {stroke}s, focusing on one adjustment at a time."

    return dict(title=title, observation=observation, suggestion=suggestion, practice=practice)
