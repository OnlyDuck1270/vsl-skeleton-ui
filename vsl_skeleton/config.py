"""Processing configuration shared by the pipeline and the UI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

DEFAULT_CONFIDENCE = 0.5
DEFAULT_SUPPRESSION = 0.3


@dataclass(frozen=True)
class Thresholds:
    """Confidence thresholds forwarded to HolisticLandmarkerOptions."""

    face_detection: float = DEFAULT_CONFIDENCE
    face_suppression: float = DEFAULT_SUPPRESSION
    face_presence: float = DEFAULT_CONFIDENCE
    pose_detection: float = DEFAULT_CONFIDENCE
    pose_suppression: float = DEFAULT_SUPPRESSION
    pose_presence: float = DEFAULT_CONFIDENCE
    hand_landmarks: float = DEFAULT_CONFIDENCE

    @classmethod
    def from_simple(cls, detection: float, presence: float) -> "Thresholds":
        """Map the two main UI sliders onto the seven Tasks-API thresholds."""
        return cls(
            face_detection=detection,
            pose_detection=detection,
            face_presence=presence,
            pose_presence=presence,
            hand_landmarks=presence,
        )


@dataclass(frozen=True)
class RenderOptions:
    show_pose: bool = True
    show_hands: bool = True
    show_face: bool = True
    face_style: Literal["contours", "mesh"] = "contours"
    background: Literal["original", "black"] = "original"
    show_overlay: bool = True


@dataclass(frozen=True)
class ProcessingConfig:
    thresholds: Thresholds = field(default_factory=Thresholds)
    render: RenderOptions = field(default_factory=RenderOptions)
