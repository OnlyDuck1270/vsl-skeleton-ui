import math

import cv2
import numpy as np
import pytest

from vsl_skeleton.video_io import (
    VideoReadError,
    VideoWriter,
    _sanitize_fps,
    even_size,
    iter_frames,
    read_video_info,
)


def _codec(path):
    cap = cv2.VideoCapture(str(path))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    return "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).lower()


def test_sanitize_fps():
    assert _sanitize_fps(0) == (30.0, True)
    assert _sanitize_fps(math.nan) == (30.0, True)
    assert _sanitize_fps(1000) == (30.0, True)
    assert _sanitize_fps(25) == (25.0, False)


def test_even_size():
    assert even_size(225, 224) == (226, 224)
    assert even_size(160, 120) == (160, 120)


def test_read_info(make_video):
    info = read_video_info(make_video(width=160, height=120, fps=25, n_frames=20))
    assert (info.width, info.height, info.fps, info.frame_count) == (160, 120, 25.0, 20)
    assert info.fps_was_invalid is False


def test_read_info_bad_file(tmp_path):
    p = tmp_path / "fake.mp4"
    p.write_text("not a video")
    with pytest.raises(VideoReadError):
        read_video_info(p)


def test_iter_frames_resizes_to_declared_size(make_video):
    path = make_video(width=160, height=120, n_frames=5)
    frames = list(iter_frames(path, 80, 60))
    assert len(frames) == 5
    assert all(f.shape == (60, 80, 3) and replaced is False for f, replaced in frames)


def test_roundtrip_keeps_fps_size_count(make_video, tmp_path):
    src = make_video(width=160, height=120, fps=25, n_frames=20)
    out = tmp_path / "out.mp4"
    with VideoWriter(out, 25.0, 160, 120) as w:
        for frame, _ in iter_frames(src, 160, 120):
            w.write(frame)
    info = read_video_info(out)
    assert (info.width, info.height, info.fps, info.frame_count) == (160, 120, 25.0, 20)
    assert _codec(out) in {"h264", "avc1"}


def test_odd_size_padded(tmp_path):
    out = tmp_path / "odd.mp4"
    with VideoWriter(out, 30.0, 225, 225) as w:
        assert w.output_size == (226, 226)
        for _ in range(10):
            w.write(np.full((225, 225, 3), 128, np.uint8))
    info = read_video_info(out)
    assert (info.width, info.height, info.frame_count) == (226, 226, 10)


def test_browser_preview_is_h264_and_keeps_frames(make_video, tmp_path):
    from vsl_skeleton.video_io import make_browser_preview

    src = make_video(name="src.mp4", width=160, height=120, fps=25, n_frames=12)  # mp4v, like VSL datasets
    assert _codec(src) not in {"h264", "avc1"}
    src_info = read_video_info(src)
    dst = make_browser_preview(src, tmp_path / "prev iew ký.mp4")
    info = read_video_info(dst)
    assert _codec(dst) in {"h264", "avc1"}
    assert (info.width, info.height) == even_size(src_info.width, src_info.height)
    assert (info.frame_count, info.fps) == (12, 25.0)


def test_browser_preview_bad_input(tmp_path):
    from vsl_skeleton.video_io import make_browser_preview

    bad = tmp_path / "bad.mp4"
    bad.write_text("nope")
    with pytest.raises(VideoReadError):
        make_browser_preview(bad, tmp_path / "o.mp4")
