"""Screen capture utilities for real-time overlay"""

import numpy as np
from typing import Optional, Tuple
import mss
import cv2


class ScreenCapture:
    """
    Screen capture utility for capturing game footage in real-time.
    """

    def __init__(
        self,
        monitor: int = 1,
        region: Optional[Tuple[int, int, int, int]] = None,
    ):
        """
        Initialize screen capture.

        Args:
            monitor: Monitor number to capture (1 = primary)
            region: Optional region to capture (x, y, width, height)
        """
        self.sct = mss.mss()
        self.monitor_num = monitor
        self.region = region

        # Get monitor info
        self.monitor = self.sct.monitors[monitor]
        print(f"Monitor {monitor}: {self.monitor}")

    def capture_frame(self) -> np.ndarray:
        """
        Capture a single frame.

        Returns:
            Frame as numpy array (BGR format)
        """
        if self.region:
            x, y, w, h = self.region
            monitor = {
                "top": y,
                "left": x,
                "width": w,
                "height": h,
            }
        else:
            monitor = self.monitor

        # Capture screen
        screenshot = self.sct.grab(monitor)

        # Convert to numpy array
        frame = np.array(screenshot)

        # Convert BGRA to BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        return frame

    def capture_stream(self, fps: int = 30):
        """
        Continuous capture stream.

        Args:
            fps: Target frames per second

        Yields:
            Captured frames
        """
        import time

        frame_time = 1.0 / fps

        while True:
            start = time.time()

            frame = self.capture_frame()
            yield frame

            # Maintain target FPS
            elapsed = time.time() - start
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)

    def find_game_window(self) -> Optional[dict]:
        """
        Auto-detect League of Legends game window.

        Returns:
            Dictionary with window coordinates or None
        """
        # This would use platform-specific APIs to find the window
        # For now, return None (would need pygetwindow or similar)
        return None

    def close(self):
        """Close screen capture"""
        self.sct.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
