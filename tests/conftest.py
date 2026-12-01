from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VIDEO = ROOT / "022379.mp4"
MODEL_PATH = ROOT / "models" / "holistic_landmarker.task"


@pytest.fixture
def make_video(tmp_path):
    def _make(name="clip.mp4", width=160, height=120, fps=25.0, n_frames=20) -> Path:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        for i in range(n_frames):
            frame = np.zeros((height, width, 3), np.uint8)
            frame[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
            frame[:, :, 1] = (i * 10) % 256
            writer.write(frame)
        writer.release()
        return path

    return _make


@pytest.fixture
def sample_video():
    if not SAMPLE_VIDEO.exists():
        pytest.skip("sample VSL video 022379.mp4 not present")
    return SAMPLE_VIDEO


@pytest.fixture(scope="session")
def model_path():
    from vsl_skeleton.model_assets import ensure_model

    return ensure_model(MODEL_PATH)
