"""Thin wrapper over MediaPipe Tasks HolisticLandmarker in VIDEO mode."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .config import Thresholds


@dataclass
class FrameLandmarks:
    """Normalised landmarks for one frame; an empty list means "not detected"."""

    pose: list = field(default_factory=list)
    face: list = field(default_factory=list)
    left_hand: list = field(default_factory=list)
    right_hand: list = field(default_factory=list)


class HolisticExtractor:
    def __init__(self, model_path: Path, thresholds: Thresholds):
        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=thresholds.face_detection,
            min_face_suppression_threshold=thresholds.face_suppression,
            min_face_presence_confidence=thresholds.face_presence,
            min_pose_detection_confidence=thresholds.pose_detection,
            min_pose_suppression_threshold=thresholds.pose_suppression,
            min_pose_presence_confidence=thresholds.pose_presence,
            min_hand_landmarks_confidence=thresholds.hand_landmarks,
        )
        self._landmarker = vision.HolisticLandmarker.create_from_options(options)
        self._last_ts: int | None = None

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FrameLandmarks:
        # VIDEO mode requires strictly increasing timestamps.
        ts = int(timestamp_ms)
        if self._last_ts is not None and ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        return FrameLandmarks(
            pose=list(result.pose_landmarks or []),
            face=list(result.face_landmarks or []),
            left_hand=list(result.left_hand_landmarks or []),
            right_hand=list(result.right_hand_landmarks or []),
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HolisticExtractor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
