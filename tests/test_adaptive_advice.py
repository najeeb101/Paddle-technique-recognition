"""Advice eligibility must not change scoring or invent a fixed quota of issues."""
import numpy as np
import pytest

from padel.advice import relevant_deviations
from padel.analyze import analyze_keypoints
from padel.features import FEATURES
from padel.scoring import DEFAULT_FEATURES, Deviation, score_stroke
from test_analyze import player, REF
from test_scoring import make_ref


@pytest.mark.parametrize("low_count", [0, 1, 2, 5, 9])
def test_advice_count_follows_qualifying_measurements(low_count):
    scores = {f: .75 if i < low_count else .98 for i, f in enumerate(DEFAULT_FEATURES)}
    candidates = [Deviation(f, "at", "higher", 12, 1.2) for f in reversed(DEFAULT_FEATURES)]
    selected = relevant_deviations(candidates, scores)
    assert len(selected) == low_count
    assert {d.feature for d in selected} == set(DEFAULT_FEATURES[:low_count])


def test_advice_is_ranked_and_uses_unrounded_scores():
    scores = dict(elbow_angle=.899, knee_angle_dom=.70, wrist_height=.90)
    candidates = [Deviation(f, "at", "higher", 12, 1.2) for f in scores]
    assert [d.feature for d in relevant_deviations(candidates, scores)] == ["knee_angle_dom", "elbow_angle"]


def test_missing_or_nonfinite_measurements_do_not_get_advice():
    candidates = [Deviation(f, "at", "higher", 12, 1.2) for f in DEFAULT_FEATURES]
    assert relevant_deviations(candidates, {"elbow_angle": np.nan, "wrist_height": np.inf}) == []


def test_requesting_all_candidates_preserves_scores_and_old_top_three():
    ref = make_ref()
    feat = ref["mean"].copy()
    feat[:, FEATURES.index("elbow_angle")] += 8
    limited = score_stroke(feat, 40, ref)
    complete = score_stroke(feat, 40, ref, max_deviations=None)
    assert len(limited.deviations) == 3
    assert len(complete.deviations) == len(DEFAULT_FEATURES)
    assert complete.deviations[:3] == limited.deviations
    assert complete.score == limited.score
    assert complete.feature_scores == limited.feature_scores
    assert complete.coverage == limited.coverage


def test_exact_reference_does_not_manufacture_coaching_issues():
    ref = make_ref()
    result = score_stroke(ref["mean"], 40, ref, max_deviations=None)
    assert result.score == pytest.approx(100)
    assert relevant_deviations(result.deviations, result.feature_scores) == []


def test_routine_person_notice_is_hidden_but_tracking_warning_is_retained():
    routine = "more than one person in 13 frames; followed the player first seen as the largest"
    lost = "player not found among the people detected in 2 frames"
    result = analyze_keypoints(player(150, swing_at=75), 30, "right", "forehand", REF,
                               warnings=[routine, lost])
    assert routine not in result["warnings"]
    assert lost in result["warnings"]
    assert result["failure"] is None


@pytest.mark.parametrize("low_count", [0, 1, 5])
def test_analysis_does_not_reintroduce_a_three_item_limit(monkeypatch, low_count):
    from padel.scoring import Result
    scores = {f: .75 if i < low_count else .98 for i, f in enumerate(DEFAULT_FEATURES)}
    candidates = [Deviation(f, "at", "higher", 12, 1.2) for f in DEFAULT_FEATURES]

    def score(*args, **kwargs):
        assert kwargs["max_deviations"] is None
        return Result(96 if low_count == 0 else 70, scores, candidates, 1.0)

    monkeypatch.setattr("padel.analyze.score_stroke", score)
    result = analyze_keypoints(player(150, swing_at=75), 30, "right", "forehand", REF)
    assert len(result["strokes"][0]["feedback"]) == low_count
