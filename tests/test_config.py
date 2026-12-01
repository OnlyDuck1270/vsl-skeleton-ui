from vsl_skeleton.config import ProcessingConfig, RenderOptions, Thresholds
from vsl_skeleton.model_assets import ensure_model


def test_from_simple_maps_values():
    t = Thresholds.from_simple(0.7, 0.4)
    assert (t.face_detection, t.pose_detection) == (0.7, 0.7)
    assert (t.face_presence, t.pose_presence, t.hand_landmarks) == (0.4, 0.4, 0.4)
    assert (t.face_suppression, t.pose_suppression) == (0.3, 0.3)


def test_defaults():
    c = ProcessingConfig()
    assert c.thresholds == Thresholds()
    assert c.render == RenderOptions()
    assert c.render.face_style == "contours" and c.render.background == "original"


def test_ensure_model_skips_existing(tmp_path):
    p = tmp_path / "m.task"
    p.write_bytes(b"x")
    assert ensure_model(p, url="http://invalid.invalid/none") == p
