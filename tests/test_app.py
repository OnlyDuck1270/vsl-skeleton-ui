import gradio as gr
import pytest

import app
from vsl_skeleton.config import Thresholds
from vsl_skeleton.pipeline import ProcessingStats


def test_validate_upload_accepts_upper(tmp_path):
    p = tmp_path / "x.MOV"
    p.write_bytes(b"0")
    assert app.validate_upload(str(p)) == p


@pytest.mark.parametrize("name", ["x.mkv", None])
def test_validate_upload_rejects(tmp_path, name):
    path = None
    if name:
        path = tmp_path / name
        path.write_bytes(b"0")
    with pytest.raises(gr.Error):
        app.validate_upload(None if path is None else str(path))


def test_build_config_simple_vs_advanced():
    adv = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    simple = app.build_config(True, False, True, "Mesh", "Black", False, 0.8, 0.6, False, *adv)
    assert simple.thresholds == Thresholds.from_simple(0.8, 0.6)
    assert simple.render.show_hands is False and simple.render.face_style == "mesh"
    assert simple.render.background == "black" and simple.render.show_overlay is False
    advanced = app.build_config(True, True, True, "Contours", "Original", True, 0.8, 0.6, True, *adv)
    assert advanced.thresholds == Thresholds(*adv)


def test_format_stats_contains_rates():
    s = ProcessingStats(62, 25.0, True, 225, 224, 226, 224, 62, 15, 46, 20, 1, 3.2)
    md = app.format_stats(s)
    for text in ("62", "100.0%", "24.2%", "74.2%", "32.3%", "225×224", "226×224", "assumed 30"):
        assert text in md, text


def test_safe_stem():
    assert app.safe_stem("ký hiệu 01!") == "ky_hieu_01"
    assert app.safe_stem("***") == "video"


def test_build_ui_constructs():
    assert isinstance(app.build_ui(), gr.Blocks)


def test_prepare_upload_returns_playable_preview(make_video):
    from pathlib import Path

    from vsl_skeleton.video_io import read_video_info

    src = make_video(name="clip.mp4", n_frames=6)
    preview = app.prepare_upload(str(src))
    assert Path(preview) != src and read_video_info(Path(preview)).frame_count == 6


def test_prepare_upload_none():
    assert app.prepare_upload(None) is None


def test_prepare_upload_rejects_bad_extension(tmp_path):
    p = tmp_path / "x.mkv"
    p.write_bytes(b"0")
    with pytest.raises(gr.Error):
        app.prepare_upload(str(p))
