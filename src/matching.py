"""Descriptor matching and homography estimation."""
import cv2
import numpy as np

from . import config

NO_OVERLAP = ("These photos could not be aligned. Use two photos of the same scene, "
              "taken from the same position, that share about a third of their content or more.")


def match_descriptors(des_src, des_dst):
    """Match descriptors and keep the unambiguous ones (Lowe's ratio test)."""
    if len(des_src) == 0 or len(des_dst) < 2:
        return []
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_src, des_dst, k=2)
    return [best for best, second in matches if best.distance < config.RATIO * second.distance]


def estimate_homography(pts_src, pts_dst, matches, shape):
    """Estimate the homography source -> destination with RANSAC.

    shape is the shape of the source image. Raises ValueError if the result is not reliable.
    """
    if len(matches) < 4:
        raise ValueError(NO_OVERLAP)
    src = np.float32([pts_src[m.queryIdx] for m in matches])
    dst = np.float32([pts_dst[m.trainIdx] for m in matches])
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, config.RANSAC_THRESHOLD)
    # Brown and Lowe's test: unrelated photos also give a few inliers by chance.
    if H is None or inliers.sum() < 8 + 0.3 * len(matches) or not is_plausible(H, shape):
        raise ValueError(NO_OVERLAP)
    return H, inliers.ravel()


def is_plausible(H, shape):
    """Check that H does not fold, flip or extremely stretch the image."""
    h, w = shape[:2]
    corners = np.float64([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]]) @ H.T
    if np.any(corners[:, 2] <= 0):
        return False
    box = np.float32(corners[:, :2] / corners[:, 2:])
    area = cv2.contourArea(box, oriented=True) / (w * h)
    return cv2.isContourConvex(box) and 0.1 < area < 10
