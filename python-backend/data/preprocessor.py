"""Image preprocessing for League of Legends minimap"""

import cv2
import numpy as np
from typing import Tuple, Optional


class MinimapPreprocessor:
    """
    Preprocessor for extracting and processing League of Legends minimap
    from 1080p game footage.
    """

    # Default minimap coordinates for 1080p (1920x1080)
    DEFAULT_MINIMAP_COORDS = {
        "x": 0,
        "y": 780,
        "width": 300,
        "height": 300,
    }

    def __init__(
        self,
        minimap_coords: Optional[dict] = None,
        target_size: Optional[Tuple[int, int]] = None,
    ):
        """
        Initialize preprocessor.

        Args:
            minimap_coords: Dictionary with x, y, width, height for minimap crop
            target_size: Target size to resize minimap to (width, height)
        """
        self.minimap_coords = minimap_coords or self.DEFAULT_MINIMAP_COORDS
        self.target_size = target_size

    def extract_minimap(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract minimap region from frame.

        Args:
            frame: Full game frame (BGR format from cv2)

        Returns:
            Cropped minimap region
        """
        x = self.minimap_coords["x"]
        y = self.minimap_coords["y"]
        w = self.minimap_coords["width"]
        h = self.minimap_coords["height"]

        minimap = frame[y : y + h, x : x + w]

        if self.target_size:
            minimap = cv2.resize(minimap, self.target_size)

        return minimap

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline.

        Args:
            frame: Full game frame

        Returns:
            Preprocessed minimap
        """
        # Extract minimap
        minimap = self.extract_minimap(frame)

        # Convert to RGB
        if len(minimap.shape) == 3 and minimap.shape[2] == 3:
            minimap = cv2.cvtColor(minimap, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        minimap = minimap.astype(np.float32) / 255.0

        return minimap

    def detect_minimap_region(self, frame: np.ndarray) -> Optional[dict]:
        """
        Auto-detect minimap region in frame (basic implementation).
        Looks for the dark square region in bottom-left corner.

        Args:
            frame: Full game frame

        Returns:
            Dictionary with minimap coordinates or None if not found
        """
        height, width = frame.shape[:2]

        # For League, minimap is typically in bottom-left
        # Search in bottom-left quadrant
        search_region = frame[height // 2 :, : width // 2]

        # Convert to grayscale
        gray = cv2.cvtColor(search_region, cv2.COLOR_BGR2GRAY)

        # Find dark regions (minimap background is typically dark)
        _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Find largest square-ish contour
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            x, y, w, h = cv2.boundingRect(contour)

            # Check if roughly square
            aspect_ratio = w / h if h > 0 else 0
            if 0.8 < aspect_ratio < 1.2 and w > 200:  # Minimap should be > 200px
                return {
                    "x": x,
                    "y": y + height // 2,  # Offset by search region start
                    "width": w,
                    "height": h,
                }

        return None

    @staticmethod
    def denormalize_boxes(boxes: np.ndarray, img_width: int, img_height: int) -> np.ndarray:
        """
        Convert normalized YOLO boxes to pixel coordinates.

        Args:
            boxes: Boxes in YOLO format [x_center, y_center, w, h] normalized
            img_width: Image width
            img_height: Image height

        Returns:
            Boxes in [x1, y1, x2, y2] pixel coordinates
        """
        boxes_pixel = boxes.copy()
        boxes_pixel[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * img_width  # x1
        boxes_pixel[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * img_height  # y1
        boxes_pixel[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2) * img_width  # x2
        boxes_pixel[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2) * img_height  # y2
        return boxes_pixel

    @staticmethod
    def normalize_boxes(boxes: np.ndarray, img_width: int, img_height: int) -> np.ndarray:
        """
        Convert pixel coordinate boxes to normalized YOLO format.

        Args:
            boxes: Boxes in [x1, y1, x2, y2] pixel coordinates
            img_width: Image width
            img_height: Image height

        Returns:
            Boxes in YOLO format [x_center, y_center, w, h] normalized
        """
        boxes_norm = np.zeros_like(boxes, dtype=np.float32)
        boxes_norm[:, 0] = ((boxes[:, 0] + boxes[:, 2]) / 2) / img_width  # x_center
        boxes_norm[:, 1] = ((boxes[:, 1] + boxes[:, 3]) / 2) / img_height  # y_center
        boxes_norm[:, 2] = (boxes[:, 2] - boxes[:, 0]) / img_width  # width
        boxes_norm[:, 3] = (boxes[:, 3] - boxes[:, 1]) / img_height  # height
        return boxes_norm
