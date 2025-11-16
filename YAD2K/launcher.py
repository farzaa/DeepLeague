#!/usr/bin/env python
"""
DeepLeague Launcher - Easy interface to test and run DeepLeague bot
"""
import argparse
import os
import sys
import subprocess
from pathlib import Path

def print_banner():
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║         DeepLeague - LoL Computer Vision Bot             ║
    ║              Testing & Launch Interface                  ║
    ╚══════════════════════════════════════════════════════════╝
    """)

def check_model_files():
    """Check if required model files exist"""
    required_files = {
        'trained_stage_3_best.h5': 'Trained model weights',
        'model_data/yolo_anchors.txt': 'YOLO anchors',
        'model_data/league_classes.txt': 'League champion classes'
    }

    missing_files = []
    for file, description in required_files.items():
        if not os.path.exists(file):
            missing_files.append(f"  - {file} ({description})")

    if missing_files:
        print("⚠️  WARNING: Missing required files:")
        for file in missing_files:
            print(file)
        print("\nYou may need to download model weights from:")
        print("  wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/trained_stage_3_best.h5")
        print("")
        return False
    return True

def test_youtube_vod(youtube_url, start_time="0:00:00", end_time="0:01:00", output_dir="output"):
    """Test DeepLeague on a YouTube VOD"""
    print(f"\n🎥 Testing on YouTube VOD: {youtube_url}")
    print(f"   Time range: {start_time} to {end_time}")
    print(f"   Output directory: {output_dir}\n")

    # Validate time format
    import re
    time_pattern = re.compile(r'^\d{1,2}:\d{2}:\d{2}$')
    if not time_pattern.match(start_time) or not time_pattern.match(end_time):
        print("❌ Error: Time format must be HH:MM:SS (e.g., 0:00:30)")
        sys.exit(1)

    cmd = [
        sys.executable,
        "test_deep_league.py",
        "-out", output_dir,
        "youtube",
        "-yt", youtube_url,
        "-yt_path", output_dir,
        "-start", start_time,
        "-end", end_time
    ]

    try:
        result = subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error: Process failed with exit code {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(130)

def test_mp4_file(mp4_path, output_dir="output"):
    """Test DeepLeague on a local MP4 file"""
    if not os.path.exists(mp4_path):
        print(f"❌ Error: MP4 file not found: {mp4_path}")
        sys.exit(1)

    # Validate file is actually an MP4
    if not mp4_path.lower().endswith(('.mp4', '.MP4')):
        print(f"⚠️  Warning: File doesn't have .mp4 extension: {mp4_path}")

    print(f"\n🎬 Testing on MP4 file: {mp4_path}")
    print(f"   Output directory: {output_dir}\n")

    cmd = [
        sys.executable,
        "test_deep_league.py",
        "-out", output_dir,
        "mp4",
        "-mp4", os.path.abspath(mp4_path)
    ]

    try:
        result = subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error: Process failed with exit code {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(130)

def test_images_folder(images_path, output_dir="output"):
    """Test DeepLeague on a folder of images"""
    if not os.path.exists(images_path):
        print(f"❌ Error: Images folder not found: {images_path}")
        sys.exit(1)

    if not os.path.isdir(images_path):
        print(f"❌ Error: Path is not a directory: {images_path}")
        sys.exit(1)

    print(f"\n🖼️  Testing on images folder: {images_path}")
    print(f"   Output directory: {output_dir}\n")

    cmd = [
        sys.executable,
        "test_deep_league.py",
        "-out", output_dir,
        "images",
        "-images", os.path.abspath(images_path)
    ]

    try:
        result = subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error: Process failed with exit code {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(130)

def interactive_mode():
    """Interactive mode for easy testing"""
    print_banner()
    check_model_files()

    print("\n📋 Choose input source:")
    print("  1. YouTube VOD")
    print("  2. Local MP4 file")
    print("  3. Folder of images")
    print("  4. Exit")

    choice = input("\nEnter your choice (1-4): ").strip()

    if choice == "1":
        url = input("\nEnter YouTube URL: ").strip()
        start = input("Start time (HH:MM:SS) [default: 0:00:30]: ").strip() or "0:00:30"
        end = input("End time (HH:MM:SS) [default: 0:01:00]: ").strip() or "0:01:00"
        output = input("Output directory [default: output]: ").strip() or "output"
        test_youtube_vod(url, start, end, output)

    elif choice == "2":
        mp4_path = input("\nEnter path to MP4 file: ").strip()
        output = input("Output directory [default: output]: ").strip() or "output"
        test_mp4_file(mp4_path, output)

    elif choice == "3":
        images_path = input("\nEnter path to images folder: ").strip()
        output = input("Output directory [default: output]: ").strip() or "output"
        test_images_folder(images_path, output)

    elif choice == "4":
        print("\n👋 Goodbye!")
        sys.exit(0)

    else:
        print("\n❌ Invalid choice!")
        sys.exit(1)

    print("\n✅ Done! Check the output folder for results.")
    print(f"   Results saved to: {os.path.abspath(output)}/")

def main():
    parser = argparse.ArgumentParser(
        description='DeepLeague Launcher - Easy interface to test and run DeepLeague bot',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python launcher.py

  # Test with YouTube VOD
  python launcher.py youtube https://www.youtube.com/watch?v=VIDEO_ID

  # Test with local MP4
  python launcher.py mp4 /path/to/video.mp4

  # Test with images folder
  python launcher.py images /path/to/images/
        """
    )

    parser.add_argument(
        'mode',
        nargs='?',
        choices=['youtube', 'mp4', 'images', 'check'],
        help='Testing mode'
    )

    parser.add_argument(
        'input_path',
        nargs='?',
        help='YouTube URL, MP4 file path, or images folder path'
    )

    parser.add_argument(
        '-o', '--output',
        default='output',
        help='Output directory (default: output)'
    )

    parser.add_argument(
        '-s', '--start',
        default='0:00:30',
        help='Start time for YouTube VOD (default: 0:00:30)'
    )

    parser.add_argument(
        '-e', '--end',
        default='0:01:00',
        help='End time for YouTube VOD (default: 0:01:00)'
    )

    args = parser.parse_args()

    # If no mode specified, run interactive mode
    if not args.mode:
        interactive_mode()
        return

    # Check model files
    if args.mode == 'check':
        print_banner()
        if check_model_files():
            print("✅ All required files found!")
        else:
            sys.exit(1)
        return

    # Validate input path for non-interactive modes
    if not args.input_path:
        print(f"❌ Error: Input path required for {args.mode} mode")
        parser.print_help()
        sys.exit(1)

    # Run appropriate test
    if args.mode == 'youtube':
        test_youtube_vod(args.input_path, args.start, args.end, args.output)
    elif args.mode == 'mp4':
        test_mp4_file(args.input_path, args.output)
    elif args.mode == 'images':
        test_images_folder(args.input_path, args.output)

if __name__ == '__main__':
    main()
