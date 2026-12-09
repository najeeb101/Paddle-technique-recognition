"""Movement/quality regressions, including the real preparation-plus-occlusion failure."""
from pathlib import Path

import numpy as np
import pytest

from padel.analyze import analyze_keypoints
from padel.features import fix_lr_all, swap_lr
from padel.pose import prepare_keypoints
from padel.scoring import load_reference
from padel.single_stroke import scoring_quality, select_stroke
from padel.swings import detect_swings, smooth_speed
from test_analyze import player

ROOT = Path(__file__).resolve().parents[1]
REF = load_reference(ROOT / "reference/forehand.npz")


def analyse(raw, hand="right", fps=30):
    p = prepare_keypoints(raw, fps)
    return analyze_keypoints(p["keypoints"], fps, hand, "forehand", REF,
                             observed=p["observed"], interpolated=p["interpolated"])


def test_long_speed_gap_stays_unknown_and_cannot_supply_a_contact_peak():
    s = np.zeros(120)
    s[25:30] = np.arange(1, 6)
    s[30:48] = np.nan
    s[48:53] = np.arange(5, 0, -1)
    smoothed = smooth_speed(s, 30)
    assert np.isnan(smoothed[30:48]).all()
    assert all(not 30 <= c < 48 for _, c, _ in detect_swings(s, 30))


def test_short_interpolations_are_marked_separately_from_observations():
    raw = player(150, swing_at=75)
    raw[74:77, 10, 2] = .1
    p = prepare_keypoints(raw, 30)
    assert not p["observed"][74:77, 10].any()
    assert p["interpolated"][74:77, 10].all()
    assert np.isfinite(p["keypoints"][74:77, 10, :2]).all()


@pytest.mark.parametrize("fps,missing,filled", [(30, 3, True), (30, 4, False), (60, 6, True), (60, 7, False)])
def test_gap_limit_uses_time_not_a_fixed_frame_count(fps, missing, filled):
    raw = player(150)
    raw[50:50 + missing, 10, 2] = .1
    p = prepare_keypoints(raw, fps)
    assert bool(np.isfinite(p["keypoints"][50:50 + missing, 10, 0]).all()) == filled


@pytest.mark.parametrize("hand", ["right", "left"])
def test_actual_forehand_scores_main_motion_despite_later_wrist_occlusion(hand):
    with np.load(Path(__file__).parent / "fixtures/forehand_preparation_occlusion.npz") as f:
        raw, fps = f["raw"], float(f["fps"])
    if hand == "left":
        raw = swap_lr(raw)
        raw[..., 0] = 3840 - raw[..., 0]
    r = analyse(raw, hand, fps)
    assert r["n_swings_found"] == 1
    assert 39 <= r["selection"]["window"]["contact_frame"] <= 48  # main action, not preparation at frame 17
    assert r["selection"]["candidate_episodes"] >= 1
    assert r["selection"]["pose_quality"]["critical_longest_gap_frames"] == 15
    assert r["failure"] is None and len(r["strokes"]) == 1
    assert r["strokes"][0]["pose_quality"]["critical_usable_fraction"] == .89
    assert r["strokes"][0]["confidence"] < .8
    assert r["warnings"] == ["Some arm tracking was unclear. Treat this result with caution."]


def test_preparation_is_not_scored_as_an_additional_stroke():
    raw = player(150, swing_at=75)
    raw[14:27, 10, 0] += 70 * np.sin(np.linspace(0, np.pi, 13))
    r = analyse(raw)
    assert r["failure"] is None and len(r["strokes"]) == 1
    assert abs(r["strokes"][0]["contact_frame"] - 75) <= 2


def test_compact_stroke_does_not_require_distinct_preparation_and_followthrough():
    r = analyse(player(150, swing_at=75)[70:83])
    assert r["failure"] is None and len(r["strokes"]) == 1


def test_missing_face_and_non_racket_arm_do_not_reject_a_clear_stroke():
    raw = player(150, swing_at=75)
    raw[:, [0, 1, 2, 3, 4, 7, 9]] = (np.nan, np.nan, 0)
    r = analyse(raw)
    assert r["failure"] is None and len(r["strokes"]) == 1


def test_brief_wrist_occlusion_can_still_be_scored():
    raw = player(150, swing_at=75)
    raw[74:77, 10, 2] = .1
    r = analyse(raw)
    assert r["failure"] is None and len(r["strokes"]) == 1
    q = r["strokes"][0]["pose_quality"]
    assert 0 < q["interpolated_fraction"] < 1
    assert q["observed_fraction"] < q["confident_fraction"]


def test_one_bad_coordinate_does_not_become_a_stroke():
    raw = player(150)
    raw[75, 10, 0] += 1600
    r = analyse(raw)
    assert r["failure"]["code"] == "no_swing" and r["strokes"] == []


def test_two_equally_plausible_actions_are_refused_without_forcing_one():
    raw = player(210)
    t = np.arange(210)
    raw[:, 10, 0] += 130 * (np.exp(-.5 * ((t - 50) / 5) ** 2) + np.exp(-.5 * ((t - 160) / 5) ** 2))
    r = analyse(raw)
    assert r["failure"]["code"] == "unclear_swing" and r["strokes"] == []


def test_quality_failure_is_not_fed_to_the_scorer(monkeypatch):
    def do_not_score(*args, **kwargs):
        raise AssertionError("Unreliable main action must not reach scoring")
    monkeypatch.setattr("padel.analyze.score_stroke", do_not_score)
    with np.load(Path(__file__).parent / "fixtures/forehand_preparation_occlusion.npz") as f:
        raw = f["raw"].copy()
    # Preserve the real preparation and the wrist motion that selects the actual stroke,
    # but remove its elbow evidence through that action.
    # This must neither force a score nor fall back to the better-tracked preparation.
    raw[37:60, 8, 2] = .1
    r = analyse(raw)
    assert r["failure"]["code"] == "low_pose_quality"
    assert 39 <= r["selection"]["window"]["contact_frame"] <= 48


@pytest.mark.parametrize("fps", [30, 60])
def test_missing_wrist_through_main_action_still_fails_quality(fps):
    raw = player(3 * fps)
    contact = fps
    raw[contact - round(.2 * fps):contact + round(.2 * fps) + 1, 10, 2] = .1
    p = prepare_keypoints(raw, fps)
    enough, q = scoring_quality(p["keypoints"], p["observed"], p["interpolated"],
                                (contact - round(.7 * fps), contact, contact + round(.7 * fps)), fps, "right")
    assert q["critical_usable_fraction"] == .67
    assert not enough


def test_display_rounding_cannot_turn_subthreshold_tracking_into_eligibility():
    raw = player(101)
    raw[:51, 10] = (np.nan, np.nan, 0)
    p = prepare_keypoints(raw, 30)
    accepted, quality = scoring_quality(p["keypoints"], p["observed"], p["interpolated"], (0, 80, 100), 30, "right")
    assert quality["confident_fraction"] == .5  # 50/101 rounds up for display only
    assert not accepted


def return_motion(fps=30, confidence=.35, gap=True, elbow_hit=False, first_size=200, return_size=400):
    """Two forward/return movements; the later wrist track can be unreliable after occlusion.

    Purely synthetic coordinates: no new personal recording or pose cache is checked in.
    A gently moving elbow keeps this one movement episode across the wrist's missing run.
    """
    raw = player(4 * fps)
    t = np.arange(len(raw)) / fps
    eased = lambda start, duration: (1 - np.cos(np.pi * np.clip((t - start) / duration, 0, 1))) / 2
    raw[:, 10, 0] += first_size * eased(.8, .4) - return_size * eased(1.55, .3)
    raw[:, 8, 0] += 75 * np.clip(t - .6, 0, 1.4)
    raw[t >= 1.55, 10, 2] = confidence
    if gap:
        raw[(t >= 1.35) & (t < 1.55), 10, 2] = .1
    if elbow_hit:
        raw[:, 8, 0] -= 280 * eased(1.55, .3)
    return raw


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("hand", ["right", "left"])
def test_uncertain_reacquired_return_does_not_displace_observed_main_action(fps, hand):
    raw = return_motion(fps)
    if hand == "left":
        raw = swap_lr(raw)
        raw[..., 0] = 1200 - raw[..., 0]
    result = analyse(raw, hand, fps)
    assert result["failure"] is None
    assert abs(result["strokes"][0]["contact_frame"] / fps - 1.) < .1
    assert result["selection"]["initial_contact_frame"] / fps > 1.5
    assert result["selection"]["contact_refined"]


@pytest.mark.parametrize("confidence,gap,elbow_hit", [(.9, True, False), (.35, False, False), (.35, True, True)])
@pytest.mark.parametrize("fps", [30, 60])
def test_later_action_kept_when_reacquisition_is_not_weak_or_elbow_supports_it(confidence, gap, elbow_hit, fps):
    result = analyse(return_motion(fps, confidence=confidence, gap=gap, elbow_hit=elbow_hit), fps=fps)
    assert result["failure"] is None
    assert result["strokes"][0]["contact_frame"] / fps > 1.5
    assert not result["selection"]["contact_refined"]


@pytest.mark.parametrize("fps", [30, 60])
def test_unreliable_reacquisition_does_not_force_a_hit_when_no_supported_peak_remains(fps):
    raw = return_motion(fps, first_size=20, return_size=110)
    prep = prepare_keypoints(raw, fps)
    selected = select_stroke(prep["keypoints"], fps, "right", observed=prep["observed"])
    assert selected.failure == "unclear_swing" and selected.window is None
