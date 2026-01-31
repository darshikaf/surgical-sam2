#!/usr/bin/env python3
"""
Extract frames from a video file.

Usage:
    python split_frames.py                                    # Uses defaults (trim.mov -> frames/)
    python split_frames.py --input video.mov --output frames/
    python split_frames.py -i video.mov -o output_frames/
"""

import argparse
import cv2
import os


def extract_frames(video_path: str, output_folder: str) -> int:
    """
    Extract all frames from a video file.

    Args:
        video_path: Path to input video file
        output_folder: Directory to save extracted frames

    Returns:
        Number of frames extracted
    """
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_filename = os.path.join(output_folder, f'frame_{frame_count:04d}.jpg')
        cv2.imwrite(frame_filename, frame)
        frame_count += 1

    cap.release()
    return frame_count


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames from video file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        default="trim.mov",
        help="Input video path",
    )
    parser.add_argument(
        "--output", "-o",
        default="frames",
        help="Output directory for frames",
    )

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input video not found: {args.input}")
        return 1

    print(f"Extracting frames from: {args.input}")
    print(f"Output directory: {args.output}")

    frame_count = extract_frames(args.input, args.output)

    print(f"Extracted {frame_count} frames to {args.output}/")
    return 0


if __name__ == "__main__":
    exit(main())
