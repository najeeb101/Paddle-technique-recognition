"""Independent timing evidence must not mistake tosses or clothing for contact."""
from pathlib import Path
import cv2
import numpy as np
import pytest
from padel.contact import ball_candidates, ball_contact, ball_tracks, contact_from_tracks
from padel.analyze import analyze_keypoints
from padel.features import swap_lr
from padel.scoring import load_reference
from padel.single_stroke import select_stroke
from test_analyze import player, REF


def flight(fps=30, hit=True, offset=0):
    frames = np.arange(round(.4 * fps), round(2.6 * fps))
    t = frames / fps - 1.5
    x = 600 + offset + 600 * t - (1600 * np.maximum(t, 0) if hit else 0)
    y = 400 + 300 * t ** 2
    return np.column_stack([frames, x, y, np.full(len(t), 150.)])


@pytest.mark.parametrize("fps", [25, 30, 60])
@pytest.mark.parametrize("hand", ["right", "left"])
def test_observed_velocity_change_localises_contact_in_seconds(fps, hand):
    track = flight(fps)
    kp = player(3 * fps)
    if hand == "left":
        kp = swap_lr(kp)
        kp[..., 0] = 1000 - kp[..., 0]
        track[:, 1] = 1000 - track[:, 1]
    hint = contact_from_tracks([track], kp, 200, fps, hand)
    assert abs(hint["frame"] / fps - 1.5) <= 1 / fps


@pytest.mark.parametrize("kind", ["smooth_toss", "static_ball", "far_from_player", "short_track"])
def test_uninformative_tracks_supply_no_contact_hint(kind):
    track = flight(hit=kind != "smooth_toss", offset=1200 if kind == "far_from_player" else 0)
    if kind == "static_ball":
        track[:, 1:3] = (600, 400)
    if kind == "short_track":
        track = track[:5]
    assert contact_from_tracks([track], player(90), 200, 30, "right") is None


def test_two_separate_impacts_are_ambiguous():
    first, second = flight(), flight()
    first[:, 0] -= 15
    second[:, 0] += 15
    assert contact_from_tracks([first, second], player(120), 200, 30, "right") is None


def test_detector_ignores_large_matching_shirt_and_accepts_small_ball():
    frame = np.zeros((800, 1000, 3), np.uint8)
    cv2.rectangle(frame, (300, 100), (500, 500), (0, 255, 255), -1)
    cv2.circle(frame, (650, 400), 7, (0, 255, 255), -1)
    points = ball_candidates(frame, 200)
    assert points.shape == (1, 3)
    np.testing.assert_allclose(points[0, :2], [650, 400], atol=1)


def test_short_occlusion_can_be_tracked_but_long_gap_is_not_joined():
    track = flight()
    def candidates(missing):
        return [track[track[:, 0] == t, 1:] if t not in missing else np.empty((0, 3)) for t in range(90)]
    short = ball_tracks(candidates({44, 45}), 200, 30)
    assert contact_from_tracks(short, player(90), 200, 30, "right") is not None
    long = ball_tracks(candidates(set(range(40, 51))), 200, 30)
    assert contact_from_tracks(long, player(90), 200, 30, "right") is None


def test_video_cue_handles_clothing_static_balls_and_a_moving_ball(monkeypatch):
    track = flight()
    by_frame = {int(row[0]): row[1:3] for row in track}
    def frames():
        for t in range(90):
            image = np.zeros((800, 1000, 3), np.uint8)
            cv2.rectangle(image, (340, 220), (450, 450), (0, 255, 255), -1)
            cv2.circle(image, (780, 550), 7, (0, 255, 255), -1)
            if t in by_frame:
                cv2.circle(image, tuple(np.round(by_frame[t]).astype(int)), 7, (0, 255, 255), -1)
            yield image
    monkeypatch.setattr("padel.contact.video_frames", lambda _: (30, frames()))
    hint = ball_contact("synthetic", player(90), 30, "right")
    assert hint is not None and abs(hint["frame"] - 45) <= 1


def test_ball_hint_can_refine_an_existing_action_but_cannot_invent_one():
    hint = dict(frame=73)
    moving = select_stroke(player(150, swing_at=75), 30, "right", contact_hint=hint)
    assert moving.window[1] == 73 and moving.diagnostics["anchor_source"] == "ball_trajectory"
    idle = select_stroke(player(150), 30, "right", contact_hint=hint)
    assert idle.failure == "no_swing" and idle.window is None
    outside = select_stroke(player(150, swing_at=75), 30, "right", contact_hint=dict(frame=15))
    ordinary = select_stroke(player(150, swing_at=75), 30, "right")
    assert outside.window == ordinary.window and not outside.diagnostics["ball_contact"]["used"]


def test_backhand_cue_keeps_quality_checks_and_cannot_change_forehand_results():
    kp = player(150, swing_at=75)
    args = (kp, 30, "right", "forehand", REF)
    assert analyze_keypoints(*args, contact_hint=dict(frame=73)) == analyze_keypoints(*args)
    kp[:, 8] = (np.nan, np.nan, 0)
    backhand = load_reference(Path(__file__).resolve().parents[1] / "reference/backhand.npz")
    result = analyze_keypoints(kp, 30, "right", "backhand", backhand, contact_hint=dict(frame=73))
    assert result["failure"]["code"] == "low_pose_quality" and result["strokes"] == []


def test_default_clip_pipeline_uses_ball_cue_only_for_backhand(monkeypatch):
    from padel.analyze import analyze_clip
    monkeypatch.setattr("padel.analyze.clip_seconds", lambda _: 5)
    monkeypatch.setattr("padel.pose.clip_keypoints", lambda *_: dict(keypoints=player(150, 75), fps=30, warnings=[]))
    calls = []
    def cue(*args):
        calls.append(args)
        return dict(frame=73)
    monkeypatch.setattr("padel.contact.ball_contact", cue)
    backhand, _ = analyze_clip("unused", "right", "backhand", "unused", progress=lambda _: None)
    assert len(calls) == 1 and backhand["strokes"][0]["contact_frame"] == 73
    forehand, _ = analyze_clip("unused", "right", "forehand", "unused", progress=lambda _: None)
    assert len(calls) == 1 and forehand["strokes"][0]["contact_frame"] != 73
