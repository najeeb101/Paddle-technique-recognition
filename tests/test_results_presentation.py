"""Regression and cross-output checks for the results additions, not coaching-accuracy claims."""
import json
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from padel.advice import coaching_advice
from padel.analyze import analyze_keypoints
from padel.features import fix_lr_all, stroke_features, swap_lr
from padel.presentation import aspect_scores, comparison_curves, display_score
from padel.scoring import DEFAULT_FEATURES, SOFTNESS, Deviation, load_reference, score_stroke, step_weights
from padel.server.app import create_app
from test_analyze import player
from test_server import upload, wait_until_finished

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "analysis_core.json").read_text())


def analysed(hand="right", stroke="forehand"):
    kp = player(150, swing_at=75)
    if hand == "left":
        kp = swap_lr(kp)
        kp[..., 0] = 1000 - kp[..., 0]
    ref = load_reference(ROOT / "reference" / f"{stroke}.npz")
    return analyze_keypoints(kp, 30.0, hand, stroke, ref, clip="sample.mp4")


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("stroke", ["forehand", "backhand"])
def test_legacy_softness_reproduces_the_previous_scores(hand, stroke):
    # Keep the original fixed-window snapshot and explicitly use its original softness.
    # Changing the trial default must not hide changes to the reference or other score maths.
    kp = player(150, swing_at=75)
    if hand == "left":
        kp = swap_lr(kp)
        kp[..., 0] = 1000 - kp[..., 0]
    feat = stroke_features(fix_lr_all(kp), hand, 30)
    ref = load_reference(ROOT / "reference" / f"{stroke}.npz")
    expected = GOLDEN[f"{hand}-{stroke}"]
    for old in expected["strokes"]:
        a, c, b = (old[k] for k in ("start_frame", "contact_frame", "end_frame"))
        result = score_stroke(feat[a:b + 1], c - a, ref, softness=2.0)
        assert round(result.score, 1) == old["score"]
        assert {k: round(v, 2) for k, v in result.feature_scores.items()} == old["feature_scores"]
        assert [(d.feature, d.phase, d.direction, round(d.size, 2)) for d in result.deviations] == [
            (d["feature"], d["phase"], d["direction"], d["size"]) for d in old["feedback"]]
    json.dumps(analysed(hand, stroke), allow_nan=False)


def test_aspect_scores_explain_existing_features_and_leave_missing_aspect_ungraded():
    features = dict(zip(DEFAULT_FEATURES, [.95, .69, .94, .95, .97, .99, .95, .99, .64]))
    values = {a["key"]: a["score"] for a in aspect_scores(features)}
    assert values == {"arm": 82.0, "knees": 94.5, "body": 97.5, "hand": 64.0}
    del features["knee_angle_off"]
    assert {a["key"]: a["score"] for a in aspect_scores(features)}["knees"] is None
    assert display_score(94.5) == "95" and display_score(None) == "-"


def test_display_curves_reproduce_feature_scores_after_alignment():
    result = analysed()
    ref = load_reference(ROOT / "reference" / "forehand.npz")
    stroke = result["strokes"][0]
    comparison = stroke["comparison"]
    assert len(comparison["progress"]) == 60
    assert comparison["contact_index"] == 40
    assert comparison["progress"][0] == 0 and comparison["progress"][-1] == 100
    for curve in comparison["curves"]:
        j = ref["names"].index(curve["feature"])
        player_values = np.array(curve["player"])
        # Reference values before display rounding retain the original score's denominator.
        z = (player_values - ref["mean"][:, j]) / ref["std"][:, j]
        similarity = np.exp(-.5 * (z / SOFTNESS) ** 2)
        reproduced = np.average(similarity, weights=step_weights()) * 100
        assert reproduced == pytest.approx(curve["score"], abs=.65)
        assert curve["score"] == pytest.approx(stroke["feature_scores"][curve["feature"]] * 100)
    assert {c["feature"] for c in comparison["curves"]} == set(DEFAULT_FEATURES)


def test_missing_comparison_data_does_not_turn_into_zero_or_nan_json():
    ref = load_reference(ROOT / "reference" / "forehand.npz")
    features = ref["mean"].copy()
    j = ref["names"].index("elbow_angle")
    features[:, j] = np.nan
    scores = {f: .8 for f in DEFAULT_FEATURES if f != "elbow_angle"}
    data = comparison_curves(features, 40, ref, scores)
    assert "elbow_angle" not in {c["feature"] for c in data["curves"]}
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize("feature", DEFAULT_FEATURES)
@pytest.mark.parametrize("direction", ["higher", "lower"])
@pytest.mark.parametrize("phase", ["before", "at", "after"])
@pytest.mark.parametrize("stroke", ["forehand", "backhand"])
def test_advice_covers_each_existing_finding_without_unfilled_templates(feature, direction, phase, stroke):
    result = coaching_advice(Deviation(feature, phase, direction, 12, 2), stroke)
    assert set(result) == {"title", "observation", "suggestion", "practice"}
    assert all(result.values()) and "professionals" in result["observation"]
    assert stroke in result["practice"]
    assert not any("{" in text or "}" in text for text in result.values())
    assert "reference examples" not in " ".join(result.values()).lower()


def test_advice_preserves_direction_and_does_not_invent_3d_turn_diagnosis():
    bent = coaching_advice(Deviation("elbow_angle", "at", "lower", 12, -2), "forehand")
    straight = coaching_advice(Deviation("elbow_angle", "at", "higher", 12, 2), "forehand")
    assert "more bent" in bent["observation"] and "straighter" in straight["observation"]
    for f in ("shoulder_rotation", "hip_rotation", "separation"):
        text = coaching_advice(Deviation(f, "before", "higher", 20, 2), "backhand")["observation"]
        assert "differs" in text and "too little rotation" not in text and "too much rotation" not in text


def test_report_and_video_download_use_the_same_result_without_reanalysis(tmp_path):
    calls = []

    def analyzer(video, hand, stroke_type, job_dir, progress, skeleton_only=False):
        calls.append(skeleton_only)
        result = analysed(hand, stroke_type)
        path = job_dir / "overlay.mp4"
        path.write_bytes(b"existing skeleton-only video" if skeleton_only else b"existing overlay video")
        return result, path

    with TestClient(create_app(analyzer=analyzer, workdir=tmp_path)) as c:
        job = c.post("/analyze", data={"hand": "right", "stroke_type": "forehand", "skeleton_only": "true"},
                     files={"video": ("My session.mov", b"video", "video/quicktime")}).json()["job_id"]
        assert wait_until_finished(c, job)["state"] == "done"
        before = c.get(f"/result/{job}").json()
        report = c.get(f"/report/{job}")
        assert report.status_code == 200 and report.content.startswith(b"%PDF-")
        assert report.headers["content-type"] == "application/pdf"
        assert "attachment" in report.headers["content-disposition"]
        assert c.get(f"/report/{job}").content == report.content
        video = c.get(f"/download/video/{job}")
        assert video.content == c.get(f"/video/{job}").content == b"existing skeleton-only video"
        assert "attachment" in video.headers["content-disposition"]
        assert c.get(f"/result/{job}").json() == before
        assert before["recording_name"] == "My session.mov"
        assert calls == [True]
        assert not list(tmp_path.rglob("upload*")) and not list(tmp_path.rglob("*.tmp"))


def test_report_does_not_export_a_failure_as_a_score(tmp_path):
    def analyzer(*args, **kwargs):
        return dict(failure={"code": "no_swing"}, strokes=[]), None

    with TestClient(create_app(analyzer=analyzer, workdir=tmp_path)) as c:
        job = upload(c).json()["job_id"]
        wait_until_finished(c, job)
        assert c.get(f"/report/{job}").status_code == 404
        assert c.get(f"/download/video/{job}").status_code == 404
        assert c.get("/report/missing").status_code == 404


def test_report_waits_until_the_job_is_finished(tmp_path):
    release = threading.Event()

    def analyzer(*args, **kwargs):
        release.wait(3)
        return analysed(), None

    with TestClient(create_app(analyzer=analyzer, workdir=tmp_path)) as c:
        try:
            job = upload(c).json()["job_id"]
            assert c.get(f"/report/{job}").status_code == 409
        finally:
            release.set()
        assert wait_until_finished(c, job)["state"] == "done"
