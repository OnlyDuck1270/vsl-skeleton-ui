"""Offline pipeline: input video -> HolisticLandmarker -> skeleton video + stats."""
from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import ProcessingConfig
from .holistic_extractor import HolisticExtractor
from .model_assets import ensure_model
from .renderer import render_frame
from .video_io import VideoReadError, VideoWriter, iter_frames, read_video_info

ProgressCallback = Callable[[int, int], None]  # (frames_done, total_estimate)


@dataclass
class ProcessingStats:
    total_frames: int
    fps: float
    fps_was_invalid: bool
    width: int
    height: int
    output_width: int
    output_height: int
    frames_with_pose: int
    frames_with_face: int
    frames_with_left_hand: int
    frames_with_right_hand: int
    frames_replaced: int
    elapsed_seconds: float

    def detection_rates(self) -> dict[str, float]:
        n = self.total_frames
        counts = {
            "pose": self.frames_with_pose,
            "face": self.frames_with_face,
            "left_hand": self.frames_with_left_hand,
            "right_hand": self.frames_with_right_hand,
        }
        return {k: (100.0 * v / n if n else 0.0) for k, v in counts.items()}


def process_video(
    input_path: Path,
    output_path: Path,
    config: ProcessingConfig = ProcessingConfig(),
    model_path: Path | None = None,
    progress_cb: ProgressCallback | None = None,
) -> ProcessingStats:
    started = time.perf_counter()
    input_path, output_path = Path(input_path), Path(output_path)
    model = Path(model_path) if model_path is not None else ensure_model()

    with tempfile.TemporaryDirectory(prefix="vsl_", ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        # OpenCV cannot open non-ASCII paths on Windows: work on an ASCII-named copy.
        src = tmp_dir / f"input{input_path.suffix.lower()}"
        shutil.copyfile(input_path, src)
        info = read_video_info(src)
        tmp_out = tmp_dir / "output.mp4"

        n = pose = face = left = right = replaced = 0
        writer = VideoWriter(tmp_out, info.fps, info.width, info.height)
        try:
            with HolisticExtractor(model, config.thresholds) as extractor:
                for frame, was_replaced in iter_frames(src, info.width, info.height):
                    lm = extractor.process(frame, round(n * 1000 / info.fps))
                    writer.write(render_frame(frame, lm, config.render, n))
                    n += 1
                    replaced += was_replaced
                    pose += bool(lm.pose)
                    face += bool(lm.face)
                    left += bool(lm.left_hand)
                    right += bool(lm.right_hand)
                    if progress_cb is not None:
                        progress_cb(n, max(info.frame_count, n))
        finally:
            writer.close()

        if n == 0:
            raise VideoReadError(f"no decodable frames in {input_path.name}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_out), output_path)

    out_w, out_h = writer.output_size
    return ProcessingStats(
        total_frames=n, fps=info.fps, fps_was_invalid=info.fps_was_invalid,
        width=info.width, height=info.height, output_width=out_w, output_height=out_h,
        frames_with_pose=pose, frames_with_face=face, frames_with_left_hand=left,
        frames_with_right_hand=right, frames_replaced=replaced,
        elapsed_seconds=time.perf_counter() - started,
    )
