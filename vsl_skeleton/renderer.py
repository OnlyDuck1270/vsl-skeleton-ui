"""Colour-coded skeleton rendering for QA of landmark detection quality."""
from __future__ import annotations

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from .config import RenderOptions
from .holistic_extractor import FrameLandmarks

# BGR. One distinct colour per landmark group so dropouts are easy to spot.
COLORS: dict[str, tuple[int, int, int]] = {
    "pose": (0, 200, 255),        # amber
    "face": (230, 230, 230),      # light grey
    "left_hand": (80, 220, 80),   # green
    "right_hand": (255, 120, 60), # blue
}
MISSING_COLOR = (40, 40, 255)  # red
TEXT_COLOR = (255, 255, 255)

_POSE = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]
_HAND = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
_FACE_CONTOURS = [(c.start, c.end) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS]
_FACE_MESH = [(c.start, c.end) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION]
# Pose landmarks 0-10 are face points; the face layer already covers them.
_POSE_BODY_POINTS = range(11, 33)


def _to_pixels(landmarks: list, w: int, h: int) -> list[tuple[int, int] | None]:
    pts: list[tuple[int, int] | None] = []
    for lm in landmarks:
        if lm.x is None or lm.y is None:
            pts.append(None)
            continue
        pts.append((int(round(lm.x * (w - 1))), int(round(lm.y * (h - 1)))))
    return pts


def _draw_group(img, landmarks, connections, colour, thickness, radius, point_ids=None) -> None:
    h, w = img.shape[:2]
    pts = _to_pixels(landmarks, w, h)
    for a, b in connections:
        if a < len(pts) and b < len(pts) and pts[a] and pts[b]:
            cv2.line(img, pts[a], pts[b], colour, thickness, cv2.LINE_AA)
    if radius <= 0:
        return
    ids = point_ids if point_ids is not None else range(len(pts))
    for i in ids:
        if i < len(pts) and pts[i]:
            cv2.circle(img, pts[i], radius, colour, -1, cv2.LINE_8)


def _put_label(img, text, org, colour, scale, thickness) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_8)


def render_frame(
    frame_bgr: np.ndarray, landmarks: FrameLandmarks, options: RenderOptions, frame_index: int
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    img = np.zeros_like(frame_bgr) if options.background == "black" else frame_bgr.copy()
    t = max(1, round(min(h, w) / 320))
    r = t + 1

    if options.show_face and landmarks.face:
        mesh = options.face_style == "mesh"
        _draw_group(img, landmarks.face, _FACE_MESH if mesh else _FACE_CONTOURS,
                    COLORS["face"], 1, 0)
    if options.show_pose and landmarks.pose:
        _draw_group(img, landmarks.pose, _POSE, COLORS["pose"], t, r, _POSE_BODY_POINTS)
    if options.show_hands:
        if landmarks.left_hand:
            _draw_group(img, landmarks.left_hand, _HAND, COLORS["left_hand"], t, r)
        if landmarks.right_hand:
            _draw_group(img, landmarks.right_hand, _HAND, COLORS["right_hand"], t, r)

    if options.show_overlay:
        scale = max(0.35, min(h, w) / 900)
        th = max(1, t)
        step = int(28 * scale / 0.8) + 4
        y = step
        _put_label(img, f"#{frame_index}", (6, y), TEXT_COLOR, scale, th)
        if options.show_hands:
            for name, pts in (("L-hand missing", landmarks.left_hand), ("R-hand missing", landmarks.right_hand)):
                if not pts:
                    y += step
                    _put_label(img, name, (6, y), MISSING_COLOR, scale, th)
    return img
