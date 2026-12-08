"""Warping onto a shared canvas, average blending and cropping."""
import cv2
import numpy as np


def average_blend(images, transforms):
    """Warp the images and average them. Returns the panorama and the images per pixel."""
    boxes = []
    for image, H in zip(images, transforms):
        h, w = image.shape[:2]
        box = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        boxes.append(cv2.perspectiveTransform(box, H))
    x, y, w, h = cv2.boundingRect(np.vstack(boxes))
    T = np.float64([[1, 0, -x], [0, 1, -y], [0, 0, 1]])

    total = np.zeros((h, w, 3), np.float32)
    count = np.zeros((h, w), np.uint8)
    for image, H in zip(images, transforms):
        mask = np.full(image.shape[:2], 255, np.uint8)
        valid = cv2.warpPerspective(mask, T @ H, (w, h)) == 255
        total += cv2.warpPerspective(image, T @ H, (w, h)) * valid[..., None]
        count += valid
    return np.rint(total / np.maximum(count, 1)[..., None]).astype(np.uint8), count


def crop_to_valid(panorama, count):
    """Crop to the largest rectangle that contains no empty pixels."""
    heights = np.zeros(count.shape[1], int)
    best_area, best = 0, (0, 0, *count.shape)
    for row, covered in enumerate(count > 0):
        heights = np.where(covered, heights + 1, 0)
        stack = []                                  # (start column, height), heights increasing
        for col, height in enumerate([*heights.tolist(), 0]):
            start = col
            while stack and stack[-1][1] >= height:
                start, tall = stack.pop()
                if tall * (col - start) > best_area:
                    best_area = tall * (col - start)
                    best = (row - tall + 1, start, row + 1, col)
            stack.append((start, height))
    top, left, bottom, right = best
    return panorama[top:bottom, left:right]
