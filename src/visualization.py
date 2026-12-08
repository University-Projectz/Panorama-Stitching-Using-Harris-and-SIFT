"""Drawings that explain the pipeline steps."""
import cv2
import numpy as np

CYAN, GREEN, BLACK = (255, 255, 0), (0, 255, 0), (0, 0, 0)      # BGR


def draw_dot(image, point, color):
    cv2.circle(image, point, 6, BLACK, -1, cv2.LINE_AA)
    cv2.circle(image, point, 4, color, -1, cv2.LINE_AA)


def draw_points(image, points):
    """Mark the Harris corners."""
    output = image.copy()
    for x, y in points:
        draw_dot(output, (int(x), int(y)), CYAN)
    return output


def draw_inliers(img1, pts1, img2, pts2, matches, inliers, limit=60):
    """Show both images side by side and join up to about `limit` inlier matches."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    output = np.zeros((max(h1, h2), w1 + w2, 3), np.uint8)
    output[:h1, :w1] = img1
    output[:h2, w1:] = img2
    kept = [m for m, inlier in zip(matches, inliers) if inlier]
    for m in kept[::max(1, len(kept) // limit)]:
        x2, y2 = pts2[m.queryIdx]                # Image 2 is the source
        x1, y1 = pts1[m.trainIdx]                # Image 1 is the destination
        start, end = (int(x1), int(y1)), (int(x2) + w1, int(y2))
        cv2.line(output, start, end, GREEN, 2, cv2.LINE_AA)
        draw_dot(output, start, GREEN)
        draw_dot(output, end, GREEN)
    return output
