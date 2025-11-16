#!/usr/bin/env python3
"""
Modern League of Legends minimap detection using YOLOv8/v11.
This script replaces the old YAD2K-based approach with state-of-the-art Ultralytics YOLO.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, List, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO
import yt_dlp

# Minimap coordinates for 1080p League of Legends (updated for current patch)
# These may need adjustment based on UI changes
MINIMAP_COORDS_1080P = {
    'x1': 1620,  # Left edge of minimap
    'y1': 780,   # Top edge of minimap
    'x2': 1920,  # Right edge (full width)
    'y2': 1080   # Bottom edge (full height)
}

class LeagueDetector:
    """Modern League of Legends minimap object detector using YOLOv8/v11."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        device: str = "cuda:0",
        champions_filter: Optional[List[str]] = None
    ):
        """
        Initialize the detector.

        Args:
            model_path: Path to YOLO model weights (.pt file)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IOU threshold for NMS
            device: Device to run inference on (cuda:0, cpu, etc.)
            champions_filter: Optional list of champion names to filter detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.champions_filter = set(champions_filter) if champions_filter else None

        # Move model to specified device
        self.model.to(device)

        print(f"✓ Loaded model from {model_path}")
        print(f"✓ Using device: {device}")
        print(f"✓ Confidence threshold: {conf_threshold}")
        print(f"✓ IOU threshold: {iou_threshold}")

    def detect_minimap(
        self,
        image: np.ndarray,
        save_visualization: bool = True
    ) -> Tuple[List[dict], Optional[np.ndarray]]:
        """
        Run detection on a minimap image.

        Args:
            image: Minimap image as numpy array (RGB)
            save_visualization: Whether to create annotated image

        Returns:
            Tuple of (detections_list, annotated_image)
        """
        # Run inference
        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )[0]

        detections = []

        # Extract detection information
        for box in results.boxes:
            class_id = int(box.cls[0])
            class_name = results.names[class_id]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Apply champion filter if specified
            if self.champions_filter and class_name not in self.champions_filter:
                continue

            detections.append({
                'champion': class_name,
                'confidence': confidence,
                'bbox': {
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2
                }
            })

        # Create visualization if requested
        annotated_img = None
        if save_visualization:
            annotated_img = results.plot()

        return detections, annotated_img

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        fps_sample: int = 1,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None
    ):
        """
        Process a video file and extract minimap detections.

        Args:
            video_path: Path to video file
            output_dir: Directory to save outputs
            fps_sample: Sample every Nth frame (1 = every frame)
            start_time: Optional start time in format HH:MM:SS
            end_time: Optional end time in format HH:MM:SS
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        print(f"\n📹 Video Information:")
        print(f"   FPS: {fps}")
        print(f"   Total Frames: {total_frames}")
        print(f"   Duration: {duration:.2f}s")
        print(f"   Sampling: Every {fps_sample} frame(s)")

        # Calculate frame range
        start_frame = self._time_to_frame(start_time, fps) if start_time else 0
        end_frame = self._time_to_frame(end_time, fps) if end_time else total_frames

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # Process frames
        all_detections = []
        frame_idx = start_frame
        saved_frame_count = 0

        pbar = tqdm(total=end_frame - start_frame, desc="Processing frames")

        while frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # Sample frames
            if (frame_idx - start_frame) % fps_sample == 0:
                # Extract minimap region
                minimap = self._extract_minimap(frame)

                # Convert BGR to RGB
                minimap_rgb = cv2.cvtColor(minimap, cv2.COLOR_BGR2RGB)

                # Run detection
                detections, annotated = self.detect_minimap(minimap_rgb, save_visualization=True)

                # Save annotated image
                if annotated is not None:
                    output_path = output_dir / f"frame_{saved_frame_count:06d}.jpg"
                    cv2.imwrite(str(output_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

                # Store detection data
                timestamp = frame_idx / fps
                all_detections.append({
                    'frame': frame_idx,
                    'timestamp': timestamp,
                    'detections': detections
                })

                saved_frame_count += 1

            frame_idx += 1
            pbar.update(1)

        pbar.close()
        cap.release()

        # Save detection data as JSON
        json_path = output_dir / "game_data.json"
        with open(json_path, 'w') as f:
            json.dump(all_detections, f, indent=2)

        print(f"\n✓ Processed {saved_frame_count} frames")
        print(f"✓ Saved visualizations to: {output_dir}")
        print(f"✓ Saved detection data to: {json_path}")

        return all_detections

    def _extract_minimap(self, frame: np.ndarray) -> np.ndarray:
        """Extract minimap region from full frame."""
        h, w = frame.shape[:2]

        # Verify frame is 1080p
        if h != 1080 or w != 1920:
            print(f"⚠️  Warning: Frame size is {w}x{h}, expected 1920x1080. "
                  "Minimap extraction may be incorrect.")

        coords = MINIMAP_COORDS_1080P
        minimap = frame[coords['y1']:coords['y2'], coords['x1']:coords['x2']]
        return minimap

    @staticmethod
    def _time_to_frame(time_str: str, fps: int) -> int:
        """Convert time string (HH:MM:SS) to frame number."""
        parts = time_str.split(':')
        if len(parts) == 3:
            h, m, s = map(int, parts)
            total_seconds = h * 3600 + m * 60 + s
        elif len(parts) == 2:
            m, s = map(int, parts)
            total_seconds = m * 60 + s
        else:
            total_seconds = int(parts[0])

        return int(total_seconds * fps)


def download_youtube_video(
    url: str,
    output_dir: str,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None
) -> str:
    """
    Download a YouTube video using yt-dlp.

    Args:
        url: YouTube video URL
        output_dir: Directory to save video
        start_time: Optional start time for trimming
        end_time: Optional end time for trimming

    Returns:
        Path to downloaded video file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📥 Downloading video from YouTube...")
    print(f"   URL: {url}")

    # yt-dlp options for 1080p video
    ydl_opts = {
        'format': 'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best',
        'outtmpl': str(output_dir / 'vod_full.%(ext)s'),
        'quiet': False,
        'no_warnings': False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)

    print(f"✓ Downloaded to: {filename}")

    # Trim video if time range specified
    if start_time or end_time:
        import ffmpeg

        trimmed_path = output_dir / "vod.mp4"
        print(f"\n✂️  Trimming video...")
        print(f"   Start: {start_time or '00:00:00'}")
        print(f"   End: {end_time or 'end'}")

        stream = ffmpeg.input(filename)

        if start_time:
            stream = stream.filter('trim', start=start_time)
        if end_time:
            stream = stream.filter('trim', end=end_time)

        stream = stream.output(str(trimmed_path), c='copy')
        ffmpeg.run(stream, overwrite_output=True, quiet=True)

        # Remove full video
        os.remove(filename)

        print(f"✓ Trimmed video saved to: {trimmed_path}")
        return str(trimmed_path)

    return filename


def main():
    parser = argparse.ArgumentParser(
        description='Modern League of Legends minimap detection using YOLOv8/v11',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process local video file
  python detect_league.py mp4 -i game.mp4 -o output/

  # Download and process YouTube video
  python detect_league.py youtube -yt https://youtube.com/watch?v=VIDEO_ID -o output/ -start 0:05:00 -end 0:35:00

  # Process with specific model and confidence threshold
  python detect_league.py mp4 -i game.mp4 -o output/ -m yolov8s.pt -conf 0.4

  # Filter specific champions
  python detect_league.py mp4 -i game.mp4 -o output/ -champs Ahri Yasuo Zed
        """
    )

    # Common arguments
    parser.add_argument('-o', '--output', required=True, help='Output directory for results')
    parser.add_argument('-m', '--model', default='yolov8n.pt', help='Path to YOLO model file')
    parser.add_argument('-conf', '--confidence', type=float, default=0.3, help='Confidence threshold (default: 0.3)')
    parser.add_argument('-iou', '--iou-threshold', type=float, default=0.5, help='IOU threshold for NMS (default: 0.5)')
    parser.add_argument('-d', '--device', default='cuda:0', help='Device to use (cuda:0, cpu, etc.)')
    parser.add_argument('-champs', '--champions', nargs='*', help='Filter specific champions')
    parser.add_argument('-fps', '--fps-sample', type=int, default=1, help='Sample every N frames (default: 1)')

    # Subcommands for different input sources
    subparsers = parser.add_subparsers(dest='source', help='Input source type', required=True)

    # MP4 video file
    mp4_parser = subparsers.add_parser('mp4', help='Process local MP4 video file')
    mp4_parser.add_argument('-i', '--input', required=True, help='Path to MP4 video file')
    mp4_parser.add_argument('-start', '--start-time', help='Start time (HH:MM:SS or MM:SS)')
    mp4_parser.add_argument('-end', '--end-time', help='End time (HH:MM:SS or MM:SS)')

    # YouTube video
    yt_parser = subparsers.add_parser('youtube', help='Download and process YouTube video')
    yt_parser.add_argument('-yt', '--youtube-url', required=True, help='YouTube video URL')
    yt_parser.add_argument('-start', '--start-time', help='Start time (HH:MM:SS or MM:SS)')
    yt_parser.add_argument('-end', '--end-time', help='End time (HH:MM:SS or MM:SS)')

    # Image directory
    img_parser = subparsers.add_parser('images', help='Process directory of images')
    img_parser.add_argument('-i', '--input', required=True, help='Path to directory of images')

    args = parser.parse_args()

    # Initialize detector
    detector = LeagueDetector(
        model_path=args.model,
        conf_threshold=args.confidence,
        iou_threshold=args.iou_threshold,
        device=args.device,
        champions_filter=args.champions
    )

    # Process based on source type
    if args.source == 'youtube':
        # Download video
        video_path = download_youtube_video(
            args.youtube_url,
            args.output,
            args.start_time if hasattr(args, 'start_time') else None,
            args.end_time if hasattr(args, 'end_time') else None
        )

        # Process video
        detector.process_video(
            video_path,
            args.output,
            fps_sample=args.fps_sample
        )

    elif args.source == 'mp4':
        # Process video directly
        detector.process_video(
            args.input,
            args.output,
            fps_sample=args.fps_sample,
            start_time=args.start_time if hasattr(args, 'start_time') else None,
            end_time=args.end_time if hasattr(args, 'end_time') else None
        )

    elif args.source == 'images':
        # Process images
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = list(Path(args.input).glob('*.jpg')) + \
                     list(Path(args.input).glob('*.png')) + \
                     list(Path(args.input).glob('*.jpeg'))

        print(f"\n🖼️  Processing {len(image_paths)} images...")

        all_detections = []
        for img_path in tqdm(image_paths, desc="Processing images"):
            # Load image
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Extract minimap if full resolution
            if img.shape[:2] == (1080, 1920):
                img_rgb = detector._extract_minimap(img)
                img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)

            # Run detection
            detections, annotated = detector.detect_minimap(img_rgb, save_visualization=True)

            # Save annotated image
            if annotated is not None:
                output_path = output_dir / img_path.name
                cv2.imwrite(str(output_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

            all_detections.append({
                'image': img_path.name,
                'detections': detections
            })

        # Save JSON
        json_path = output_dir / "detections.json"
        with open(json_path, 'w') as f:
            json.dump(all_detections, f, indent=2)

        print(f"\n✓ Processed {len(image_paths)} images")
        print(f"✓ Saved to: {output_dir}")

    print("\n✅ Done!")


if __name__ == '__main__':
    main()
