"""Read and resize the uploaded images."""
import cv2
import numpy as np

from . import config


def decode_image(data):
    """Convert the bytes of an image file to a BGR image."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("One of the files is not a readable image.")
    return image


def resize_image(image):
    """Shrink an image so that its longest side is at most MAX_SIZE."""
    scale = min(1, config.MAX_SIZE / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
