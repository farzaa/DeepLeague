"""Real-time inference engine for League of Legends detection"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Generator
import time
from dataclasses import dataclass
import json

from models.yolov11 import YOLOv11Model


@dataclass
class Detection:
    """Single detection result"""

    frame_id: int
    timestamp: float
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    track_id: Optional[int] = None


class LeagueDetector:
    """
    Real-time detector for League of Legends VODs and live games.
    Supports video files, image sequences, YouTube URLs, and screen capture.
    """

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        device: str = "cuda:0",
        use_tracking: bool = False,
    ):
        """
        Initialize detector.

        Args:
            model_path: Path to trained model weights
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on
            use_tracking: Enable object tracking
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.use_tracking = use_tracking

        # Load model
        print(f"Loading model from {model_path}...")
        self.model = YOLOv11Model(weights_path=model_path, device=device)
        print(f"✓ Model loaded on {device}")

        # Detection statistics
        self.total_frames = 0
        self.total_detections = 0
        self.processing_times = []

    def detect_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        save_frames: bool = False,
        save_json: bool = True,
        show_preview: bool = False,
        minimap_crop: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """
        Detect objects in a video file.

        Args:
            video_path: Path to video file
            output_path: Output directory for results
            save_frames: Save annotated frames
            save_json: Save detections as JSON
            show_preview: Show real-time preview
            minimap_crop: Crop coordinates for minimap {x, y, width, height}

        Returns:
            Dictionary with detection results and statistics
        """
        print(f"\nProcessing video: {video_path}")

        # Setup output directory
        if output_path:
            output_dir = Path(output_path)
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = Path("./output")
            output_dir.mkdir(exist_ok=True)

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total frames: {total_frames}")

        # Video writer for output
        output_video_path = None
        video_writer = None
        if save_frames or save_json:
            output_video_path = output_dir / f"{Path(video_path).stem}_detected.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_video_path), fourcc, fps, (width, height)
            )

        # Process frames
        all_detections = []
        frame_id = 0
        start_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Crop to minimap if specified
                if minimap_crop:
                    x, y, w, h = (
                        minimap_crop["x"],
                        minimap_crop["y"],
                        minimap_crop["width"],
                        minimap_crop["height"],
                    )
                    frame = frame[y : y + h, x : x + w]

                # Run detection
                frame_start = time.time()
                results = self.model.predict(
                    frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False,
                )
                frame_time = time.time() - frame_start
                self.processing_times.append(frame_time)

                # Process detections
                frame_detections = []
                if len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes
                    for i in range(len(boxes)):
                        detection = Detection(
                            frame_id=frame_id,
                            timestamp=frame_id / fps,
                            class_id=int(boxes.cls[i]),
                            class_name=results[0].names[int(boxes.cls[i])],
                            confidence=float(boxes.conf[i]),
                            bbox=boxes.xyxy[i].cpu().numpy().tolist(),
                        )
                        frame_detections.append(detection)
                        all_detections.append(detection)

                self.total_detections += len(frame_detections)

                # Draw detections on frame
                if video_writer or show_preview:
                    annotated_frame = self._draw_detections(frame.copy(), frame_detections)

                    if video_writer:
                        video_writer.write(annotated_frame)

                    if show_preview:
                        cv2.imshow("DeepLeague Detection", annotated_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                # Progress
                frame_id += 1
                if frame_id % 100 == 0:
                    progress = (frame_id / total_frames) * 100
                    avg_fps = frame_id / (time.time() - start_time)
                    print(
                        f"  Progress: {frame_id}/{total_frames} ({progress:.1f}%) "
                        f"- {avg_fps:.1f} FPS"
                    )

        finally:
            cap.release()
            if video_writer:
                video_writer.release()
            if show_preview:
                cv2.destroyAllWindows()

        # Calculate statistics
        total_time = time.time() - start_time
        avg_fps = frame_id / total_time if total_time > 0 else 0
        avg_processing_time = (
            np.mean(self.processing_times) if self.processing_times else 0
        )

        results_summary = {
            "video_path": video_path,
            "output_path": str(output_dir),
            "total_frames": frame_id,
            "processed_frames": frame_id,
            "total_detections": self.total_detections,
            "average_fps": avg_fps,
            "average_processing_time_ms": avg_processing_time * 1000,
            "total_time_seconds": total_time,
        }

        # Save JSON results
        if save_json:
            json_path = output_dir / f"{Path(video_path).stem}_detections.json"
            with open(json_path, "w") as f:
                json.dump(
                    {
                        "summary": results_summary,
                        "detections": [
                            {
                                "frame_id": d.frame_id,
                                "timestamp": d.timestamp,
                                "class_id": d.class_id,
                                "class_name": d.class_name,
                                "confidence": d.confidence,
                                "bbox": d.bbox,
                            }
                            for d in all_detections
                        ],
                    },
                    f,
                    indent=2,
                )
            print(f"\n✓ Detections saved to {json_path}")

        if output_video_path:
            print(f"✓ Annotated video saved to {output_video_path}")

        print(f"\n{'='*60}")
        print(f"Detection Complete!")
        print(f"  Total Frames: {frame_id}")
        print(f"  Total Detections: {self.total_detections}")
        print(f"  Average FPS: {avg_fps:.2f}")
        print(f"  Avg Processing Time: {avg_processing_time*1000:.2f}ms")
        print(f"{'='*60}\n")

        return results_summary

    def detect_image(
        self, image_path: str, output_path: Optional[str] = None
    ) -> List[Detection]:
        """
        Detect objects in a single image.

        Args:
            image_path: Path to image file
            output_path: Path to save annotated image

        Returns:
            List of detections
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        # Run detection
        results = self.model.predict(
            image, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False
        )

        # Process detections
        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                detection = Detection(
                    frame_id=0,
                    timestamp=0.0,
                    class_id=int(boxes.cls[i]),
                    class_name=results[0].names[int(boxes.cls[i])],
                    confidence=float(boxes.conf[i]),
                    bbox=boxes.xyxy[i].cpu().numpy().tolist(),
                )
                detections.append(detection)

        # Save annotated image
        if output_path:
            annotated_image = self._draw_detections(image, detections)
            cv2.imwrite(output_path, annotated_image)
            print(f"✓ Annotated image saved to {output_path}")

        return detections

    def _draw_detections(
        self, frame: np.ndarray, detections: List[Detection]
    ) -> np.ndarray:
        """Draw bounding boxes and labels on frame"""
        for det in detections:
            x1, y1, x2, y2 = map(int, det.bbox)

            # Choose color based on class
            color = self._get_class_color(det.class_id)

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"{det.class_name} {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                frame,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        return frame

    def _get_class_color(self, class_id: int) -> tuple:
        """Get color for class ID"""
        colors = [
            (255, 0, 0),  # Blue
            (0, 255, 0),  # Green
            (0, 0, 255),  # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
            (0, 128, 128),  # Teal
            (128, 128, 0),  # Olive
        ]
        return colors[class_id % len(colors)]

    def get_stats(self) -> Dict[str, Any]:
        """Get detection statistics"""
        return {
            "total_frames": self.total_frames,
            "total_detections": self.total_detections,
            "average_processing_time_ms": (
                np.mean(self.processing_times) * 1000 if self.processing_times else 0
            ),
        }
