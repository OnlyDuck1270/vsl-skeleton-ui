import cv2
import numpy as np

from vsl_skeleton.config import Thresholds
from vsl_skeleton.holistic_extractor import HolisticExtractor


def test_extractor_real_video(sample_video, model_path):
    cap = cv2.VideoCapture(str(sample_video))
    frames, with_pose, n_pose_pts = 0, 0, set()
    with HolisticExtractor(model_path, Thresholds()) as ex:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lm = ex.process(frame, round(frames * 1000 / 25))
            frames += 1
            if lm.pose:
                with_pose += 1
                n_pose_pts.add(len(lm.pose))
    cap.release()
    assert frames == 62
    assert with_pose / frames >= 0.9
    assert n_pose_pts == {33}


def test_extractor_blank_frame(model_path):
    with HolisticExtractor(model_path, Thresholds()) as ex:
        lm = ex.process(np.zeros((64, 64, 3), np.uint8), 0)
    assert lm.pose == [] and lm.face == [] and lm.left_hand == [] and lm.right_hand == []


def test_extractor_non_monotonic_timestamp(model_path):
    frame = np.zeros((64, 64, 3), np.uint8)
    with HolisticExtractor(model_path, Thresholds()) as ex:
        ex.process(frame, 0)
        ex.process(frame, 0)
        ex.process(frame, -5)
