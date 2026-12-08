"""Pipeline parameters, with the same values as the notebooks."""

MAX_SIZE = 1000          # longest image side after resizing, in pixels

MAX_CORNERS = 800        # strongest Harris corners kept per image
QUALITY_LEVEL = 0.01     # minimum corner strength relative to the best corner
MIN_DISTANCE = 5         # minimum distance between corners, in pixels
HARRIS_K = 0.04
KEYPOINT_SIZE = 16       # keypoint size given to SIFT, in pixels

RATIO = 0.75             # Lowe's ratio test
RANSAC_THRESHOLD = 5.0   # maximum reprojection error, in pixels
