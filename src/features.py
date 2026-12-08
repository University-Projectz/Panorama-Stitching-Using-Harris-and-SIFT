"""Harris corner detection and SIFT description."""
import cv2
import numpy as np

from . import config


def extract_features(image):
    """Return the Harris corner positions (N, 2) and their SIFT descriptors (N, 128)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(
        gray, maxCorners=config.MAX_CORNERS, qualityLevel=config.QUALITY_LEVEL,
        minDistance=config.MIN_DISTANCE, useHarrisDetector=True, k=config.HARRIS_K)
    if corners is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    keypoints = [cv2.KeyPoint(float(x), float(y), config.KEYPOINT_SIZE) for x, y in corners.reshape(-1, 2)]
    keypoints, descriptors = cv2.SIFT_create().compute(image, keypoints)
    return np.float32([kp.pt for kp in keypoints]), descriptors
