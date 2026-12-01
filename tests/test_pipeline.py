import shutil

import pytest

from vsl_skeleton.config import ProcessingConfig
from vsl_skeleton.pipeline import ProcessingStats, process_video
from vsl_skeleton.video_io import VideoReadError, read_video_info


def test_real_video_stats(sample_video, model_path, tmp_path):
    out = tmp_path / "out.mp4"
    stats = process_video(sample_video, out, ProcessingConfig(), model_path=model_path)
    assert (stats.total_frames, stats.fps, stats.width, stats.height) == (62, 25.0, 224, 224)
    assert (stats.output_width, stats.output_height) == (224, 224)
    info = read_video_info(out)
    assert (info.fps, info.width, info.height, info.frame_count) == (25.0, 224, 224, 62)
    assert stats.detection_rates()["pose"] >= 90
    assert stats.frames_replaced == 0 and stats.fps_was_invalid is False


def test_unicode_filename(sample_video, model_path, tmp_path):
    src = tmp_path / "ký hiệu 01.MP4"
    shutil.copy(sample_video, src)
    out = tmp_path / "kết quả.mp4"
    stats = process_video(src, out, model_path=model_path)
    assert stats.total_frames == 62 and out.stat().st_size > 0


def test_progress_called(make_video, model_path, tmp_path):
    calls = []
    process_video(make_video(n_frames=8), tmp_path / "o.mp4", model_path=model_path,
                  progress_cb=lambda d, t: calls.append((d, t)))
    assert calls[-1] == (8, 8)
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)
    assert all(d <= t for d, t in calls)


def test_bad_input_raises(tmp_path, model_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00garbage")
    with pytest.raises(VideoReadError):
        process_video(bad, tmp_path / "o.mp4", model_path=model_path)
    assert not (tmp_path / "o.mp4").exists()


def test_detection_rates_empty():
    s = ProcessingStats(0, 30.0, False, 1, 1, 2, 2, 0, 0, 0, 0, 0, 0.0)
    assert s.detection_rates() == {"pose": 0.0, "face": 0.0, "left_hand": 0.0, "right_hand": 0.0}
