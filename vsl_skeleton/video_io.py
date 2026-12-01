"""Safe video reading (OpenCV) and browser-friendly H.264 writing (imageio-ffmpeg)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import imageio_ffmpeg
import numpy as np

FALLBACK_FPS = 30.0
MAX_REASONABLE_FPS = 240.0
MAX_CONSECUTIVE_READ_FAILURES = 5


class VideoReadError(Exception):
    """The input cannot be opened or decoded as a video."""


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int  # from container metadata; may be 0 or inaccurate
    fps_was_invalid: bool


def _sanitize_fps(raw: float) -> tuple[float, bool]:
    try:
        fps = float(raw)
    except (TypeError, ValueError):
        return FALLBACK_FPS, True
    if math.isnan(fps) or fps <= 0 or fps > MAX_REASONABLE_FPS:
        return FALLBACK_FPS, True
    return fps, False


def read_video_info(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoReadError(f"cannot open {Path(path).name}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise VideoReadError(f"{Path(path).name} has no readable video stream")
        fps, invalid = _sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
        count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        return VideoInfo(fps, width, height, count, invalid)
    finally:
        cap.release()


def iter_frames(path: Path, width: int, height: int) -> Iterator[tuple[np.ndarray, bool]]:
    """Yield ``(frame_bgr, was_replaced)`` at exactly ``width``x``height``.

    A frame that fails to decode mid-stream is replaced with the previous good
    frame (keeps the timeline in sync); trailing failures simply end the stream.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoReadError(f"cannot open {Path(path).name}")
    previous: np.ndarray | None = None
    pending_failures = 0
    try:
        while pending_failures < MAX_CONSECUTIVE_READ_FAILURES:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                pending_failures += 1
                continue
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            for _ in range(pending_failures):
                filler = previous if previous is not None else np.zeros_like(frame)
                yield filler.copy(), True
            pending_failures = 0
            previous = frame
            yield frame, False
    finally:
        cap.release()


def even_size(width: int, height: int) -> tuple[int, int]:
    return width + (width % 2), height + (height % 2)


class VideoWriter:
    """H.264 / yuv420p MP4 writer that plays in browsers. Pads odd sizes by 1px."""

    def __init__(self, path: Path, fps: float, width: int, height: int):
        self.width, self.height = width, height
        self.output_size = even_size(width, height)
        self._gen = imageio_ffmpeg.write_frames(
            str(path),
            self.output_size,
            fps=fps,
            codec="libx264",
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            quality=7,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart"],
        )
        self._gen.send(None)

    def write(self, frame_bgr: np.ndarray) -> None:
        pad_w = self.output_size[0] - frame_bgr.shape[1]
        pad_h = self.output_size[1] - frame_bgr.shape[0]
        if pad_w or pad_h:
            frame_bgr = cv2.copyMakeBorder(
                frame_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
        self._gen.send(np.ascontiguousarray(frame_bgr))

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def make_browser_preview(src: Path, dst: Path) -> Path:
    """Transcode ``src`` to a browser-playable H.264 MP4 (preview only, never used for analysis)."""
    import subprocess

    dst = Path(dst)
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        raise VideoReadError(f"cannot decode {Path(src).name}: {proc.stderr.strip()[-300:]}")
    return dst
