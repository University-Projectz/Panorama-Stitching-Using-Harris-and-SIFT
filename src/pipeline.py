"""The complete two-image pipeline in one call. Used by app.py."""
import numpy as np

from .blending import average_blend, crop_to_valid
from .features import extract_features
from .matching import estimate_homography, match_descriptors
from .preprocessing import resize_image
from .visualization import draw_inliers, draw_points


def stitch_pair(img1, img2):
    """Stitch two overlapping BGR images, in any order.

    Returns a dictionary with the results and the figures of each step.
    Raises ValueError if the images cannot be aligned.
    """
    img1, img2 = resize_image(img1), resize_image(img2)
    pts1, des1 = extract_features(img1)
    pts2, des2 = extract_features(img2)
    matches = match_descriptors(des2, des1)
    H, inliers = estimate_homography(pts2, pts1, matches, img2.shape)      # Image 2 -> Image 1
    panorama, count = average_blend([img1, img2], [np.eye(3), H])
    return {
        "panorama": panorama,
        "cropped": crop_to_valid(panorama, count),
        "corners1": draw_points(img1, pts1),
        "corners2": draw_points(img2, pts2),
        "matches": draw_inliers(img1, pts1, img2, pts2, matches, inliers),
        "corner_counts": (len(pts1), len(pts2)),
        "match_count": len(matches),
        "inlier_count": int(inliers.sum()),
    }
