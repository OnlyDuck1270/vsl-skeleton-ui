import numpy as np
import pytest
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

from vsl_skeleton.config import RenderOptions
from vsl_skeleton.holistic_extractor import FrameLandmarks
from vsl_skeleton.renderer import COLORS, MISSING_COLOR, render_frame

ALL_OFF = dict(show_pose=False, show_hands=False, show_face=False, show_overlay=False)


def _pts(n, x0, y0, step=0.01):
    return [NormalizedLandmark(x=x0 + step * (i % 7), y=y0 + step * (i // 7), z=0.0) for i in range(n)]


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return rng.integers(0, 60, (240, 320, 3), dtype=np.uint8)  # dark noise, never equals palette


@pytest.fixture
def landmarks():
    return FrameLandmarks(
        pose=_pts(33, 0.4, 0.2), face=_pts(478, 0.45, 0.05, 0.003),
        left_hand=_pts(21, 0.1, 0.6), right_hand=_pts(21, 0.7, 0.6),
    )


def _has_colour(img, colour):
    return bool(np.any(np.all(img == np.array(colour, np.uint8), axis=-1)))


def test_input_not_mutated(frame, landmarks):
    before = frame.copy()
    render_frame(frame, landmarks, RenderOptions(), 0)
    assert np.array_equal(frame, before)


def test_black_background_all_off_no_overlay(frame, landmarks):
    out = render_frame(frame, landmarks, RenderOptions(background="black", **ALL_OFF), 0)
    assert out.shape == frame.shape and not out.any()


def test_original_background_all_off_no_overlay(frame, landmarks):
    out = render_frame(frame, landmarks, RenderOptions(**ALL_OFF), 0)
    assert np.array_equal(out, frame)


def test_left_hand_colour_present(frame, landmarks):
    opts = RenderOptions(show_pose=False, show_face=False, show_overlay=False)
    only_left = FrameLandmarks(left_hand=landmarks.left_hand)
    out = render_frame(frame, only_left, opts, 0)
    assert _has_colour(out, COLORS["left_hand"])
    assert not _has_colour(out, COLORS["pose"])
    assert not _has_colour(out, COLORS["right_hand"])


def test_each_layer_has_its_own_colour(frame, landmarks):
    out = render_frame(frame, landmarks, RenderOptions(show_overlay=False), 0)
    for key in ("pose", "face", "left_hand", "right_hand"):
        assert _has_colour(out, COLORS[key]), key


def test_mesh_draws_more_than_contours(frame, landmarks):
    only_face = FrameLandmarks(face=landmarks.face)
    base = dict(show_pose=False, show_hands=False, show_overlay=False, background="black")
    contours = render_frame(frame, only_face, RenderOptions(face_style="contours", **base), 0)
    mesh = render_frame(frame, only_face, RenderOptions(face_style="mesh", **base), 0)
    assert np.count_nonzero(mesh) > np.count_nonzero(contours) > 0


def test_missing_hand_overlay_draws_red(frame):
    opts = RenderOptions(show_pose=False, show_face=False, show_overlay=True)
    out = render_frame(frame, FrameLandmarks(), opts, 7)
    # OpenCV 5 anti-aliases text, so look for strongly red pixels rather than an exact match.
    b, g, r = out[..., 0].astype(int), out[..., 1].astype(int), out[..., 2].astype(int)
    assert MISSING_COLOR[2] > 200
    assert np.count_nonzero((r > 180) & (g < 80) & (b < 80)) > 20
    no_overlay = render_frame(frame, FrameLandmarks(), RenderOptions(**ALL_OFF), 7)
    nb, ng, nr = (no_overlay[..., i].astype(int) for i in range(3))
    assert np.count_nonzero((nr > 180) & (ng < 80) & (nb < 80)) == 0
