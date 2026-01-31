#!/usr/bin/env python3
"""
Video Segmentation Pipeline using SAM2

This script takes a video file as input, extracts frames, automatically detects
objects using SAM2, and tracks them throughout the video.

Usage:
    python segment_video.py input_video.mp4
    python segment_video.py input_video.mp4 --output output_dir --min-area 2000
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class Config:
    """Configuration for the segmentation pipeline."""
    # Model settings
    checkpoint: str = "sam2/checkpoints/sam2.1_hiera_large.pt"
    model_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"

    # Mask generation settings
    points_per_side: int = 16
    pred_iou_thresh: float = 0.7
    stability_score_thresh: float = 0.85
    min_mask_area: int = 1000

    # Output settings
    output_video: bool = True
    output_fps: int = 30
    overlay_alpha: float = 0.5


# -----------------------------------------------------------------------------
# Logging Setup
# -----------------------------------------------------------------------------

def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure logging for the pipeline."""
    level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    return logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Device Setup
# -----------------------------------------------------------------------------

def setup_device() -> torch.device:
    """Configure and return the compute device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    return device


# -----------------------------------------------------------------------------
# Frame Extraction
# -----------------------------------------------------------------------------

def extract_frames(
    video_path: Path,
    output_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """
    Extract frames from video using ffmpeg.

    Args:
        video_path: Path to input video file
        output_dir: Directory to save extracted frames
        logger: Logger instance

    Returns:
        Sorted list of frame filenames
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = output_dir / "%05d.jpg"

    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-q:v", "2",  # High quality JPEG
        "-start_number", "0",
        str(output_pattern),
        "-y",  # Overwrite existing
        "-loglevel", "error",
    ]

    logger.info(f"Extracting frames from: {video_path}")

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"ffmpeg failed: {e.stderr}")
        raise RuntimeError(f"Frame extraction failed: {e.stderr}")
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found. Please install ffmpeg.")

    frame_names = sorted([
        f for f in os.listdir(output_dir)
        if f.endswith((".jpg", ".jpeg", ".png"))
    ])

    logger.info(f"Extracted {len(frame_names)} frames")

    return frame_names


# -----------------------------------------------------------------------------
# Mask Generation
# -----------------------------------------------------------------------------

def generate_masks(
    frame_path: Path,
    config: Config,
    device: torch.device,
    logger: logging.Logger,
) -> list[dict]:
    """
    Generate masks for the first frame using SAM2 automatic mask generator.

    Args:
        frame_path: Path to the first frame
        config: Pipeline configuration
        device: Compute device
        logger: Logger instance

    Returns:
        List of filtered mask dictionaries
    """
    logger.info("Loading SAM2 model for mask generation...")

    model = build_sam2(config.model_config, config.checkpoint, device=device)
    mask_generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=config.points_per_side,
        pred_iou_thresh=config.pred_iou_thresh,
        stability_score_thresh=config.stability_score_thresh,
    )

    logger.info(f"Generating masks for: {frame_path}")

    image = cv2.imread(str(frame_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    masks = mask_generator.generate(image_rgb)
    logger.info(f"Generated {len(masks)} raw masks")

    # Filter by minimum area
    filtered = [m for m in masks if m["area"] >= config.min_mask_area]
    logger.info(f"Filtered to {len(filtered)} masks (min_area={config.min_mask_area})")

    # Log mask details
    for i, mask in enumerate(filtered[:10]):
        logger.debug(f"  Mask {i}: area={mask['area']}, score={mask['predicted_iou']:.3f}")

    if len(filtered) > 10:
        logger.debug(f"  ... and {len(filtered) - 10} more")

    # Cleanup
    del model, mask_generator
    torch.cuda.empty_cache()

    return filtered


# -----------------------------------------------------------------------------
# Video Tracking
# -----------------------------------------------------------------------------

def track_objects(
    frames_dir: Path,
    masks: list[dict],
    config: Config,
    device: torch.device,
    logger: logging.Logger,
) -> dict[int, dict[int, np.ndarray]]:
    """
    Track detected objects through all video frames.

    Args:
        frames_dir: Directory containing video frames
        masks: List of mask dictionaries from initial detection
        config: Pipeline configuration
        device: Compute device
        logger: Logger instance

    Returns:
        Dictionary mapping frame_idx -> {obj_id -> mask_array}
    """
    logger.info("Loading SAM2 video predictor...")

    predictor = build_sam2_video_predictor(
        config.model_config,
        config.checkpoint,
        device=device,
    )

    logger.info("Initializing inference state...")
    inference_state = predictor.init_state(video_path=str(frames_dir))

    # Add masks as tracking prompts
    logger.info(f"Adding {len(masks)} objects for tracking...")
    for obj_id, mask_data in enumerate(masks):
        predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=obj_id,
            mask=mask_data["segmentation"],
        )

    # Propagate through video
    logger.info("Propagating masks through video...")
    video_segments = {}

    for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(inference_state):
        video_segments[frame_idx] = {
            obj_id: (mask_logits[i] > 0.0).cpu().numpy()
            for i, obj_id in enumerate(obj_ids)
        }

    logger.info(f"Tracked objects across {len(video_segments)} frames")

    return video_segments


# -----------------------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------------------

def generate_colors(num_objects: int, seed: int = 42) -> dict[int, tuple[int, int, int]]:
    """Generate distinct colors for each object."""
    np.random.seed(seed)
    return {
        i: tuple(np.random.randint(50, 255, 3).tolist())
        for i in range(num_objects)
    }


def render_frame(
    frame: np.ndarray,
    masks: dict[int, np.ndarray],
    colors: dict[int, tuple[int, int, int]],
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Render segmentation masks on a frame.

    Args:
        frame: Original BGR frame
        masks: Dictionary of obj_id -> mask array
        colors: Dictionary of obj_id -> BGR color tuple
        alpha: Overlay transparency

    Returns:
        Frame with overlaid masks
    """
    output = frame.copy()

    for obj_id, mask in masks.items():
        mask_2d = mask.squeeze()
        color = np.array(colors.get(obj_id, (0, 255, 0)))
        output[mask_2d] = (color * alpha + output[mask_2d] * (1 - alpha)).astype(np.uint8)

    return output


def save_output(
    frames_dir: Path,
    frame_names: list[str],
    video_segments: dict[int, dict[int, np.ndarray]],
    output_dir: Path,
    config: Config,
    logger: logging.Logger,
) -> Path:
    """
    Save segmentation results as frames and optionally as video.

    Args:
        frames_dir: Directory containing original frames
        frame_names: List of frame filenames
        video_segments: Tracking results
        output_dir: Output directory
        config: Pipeline configuration
        logger: Logger instance

    Returns:
        Path to output video (if created) or output directory
    """
    output_frames_dir = output_dir / "frames"
    output_frames_dir.mkdir(parents=True, exist_ok=True)

    num_objects = max(
        max(segments.keys()) + 1
        for segments in video_segments.values()
        if segments
    )
    colors = generate_colors(num_objects)

    logger.info(f"Rendering {len(frame_names)} frames...")

    frame_paths = []
    for frame_idx in tqdm(range(len(frame_names)), desc="Rendering"):
        frame = cv2.imread(str(frames_dir / frame_names[frame_idx]))

        if frame_idx in video_segments:
            frame = render_frame(
                frame,
                video_segments[frame_idx],
                colors,
                config.overlay_alpha,
            )

        output_path = output_frames_dir / f"frame_{frame_idx:05d}.jpg"
        cv2.imwrite(str(output_path), frame)
        frame_paths.append(output_path)

    logger.info(f"Saved frames to: {output_frames_dir}")

    # Create output video
    if config.output_video:
        output_video_path = output_dir / "output.mp4"
        logger.info(f"Creating output video: {output_video_path}")

        cmd = [
            "ffmpeg",
            "-framerate", str(config.output_fps),
            "-i", str(output_frames_dir / "frame_%05d.jpg"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            str(output_video_path),
            "-y",
            "-loglevel", "error",
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            logger.info(f"Output video saved: {output_video_path}")
            return output_video_path
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to create video: {e.stderr}")

    return output_frames_dir


# -----------------------------------------------------------------------------
# Main Pipeline
# -----------------------------------------------------------------------------

def run_pipeline(
    video_path: Path,
    output_dir: Path,
    config: Config,
    logger: logging.Logger,
) -> None:
    """
    Run the complete video segmentation pipeline.

    Args:
        video_path: Path to input video
        output_dir: Output directory
        config: Pipeline configuration
        logger: Logger instance
    """
    device = setup_device()
    logger.info(f"Using device: {device}")

    # Create temporary directory for frames
    temp_dir = Path(tempfile.mkdtemp(prefix="sam2_pipeline_"))
    frames_dir = temp_dir / "frames"

    try:
        # Step 1: Extract frames
        logger.info("=" * 60)
        logger.info("STEP 1: Extracting frames")
        logger.info("=" * 60)

        frame_names = extract_frames(video_path, frames_dir, logger)

        if not frame_names:
            raise RuntimeError("No frames extracted from video")

        # Step 2: Generate masks on first frame
        logger.info("=" * 60)
        logger.info("STEP 2: Generating masks")
        logger.info("=" * 60)

        first_frame = frames_dir / frame_names[0]
        masks = generate_masks(first_frame, config, device, logger)

        if not masks:
            raise RuntimeError("No masks generated. Try lowering thresholds.")

        # Step 3: Track objects through video
        logger.info("=" * 60)
        logger.info("STEP 3: Tracking objects")
        logger.info("=" * 60)

        video_segments = track_objects(frames_dir, masks, config, device, logger)

        # Step 4: Save output
        logger.info("=" * 60)
        logger.info("STEP 4: Saving output")
        logger.info("=" * 60)

        output_path = save_output(
            frames_dir,
            frame_names,
            video_segments,
            output_dir,
            config,
            logger,
        )

        # Summary
        logger.info("=" * 60)
        logger.info("COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Input video:    {video_path}")
        logger.info(f"Frames:         {len(frame_names)}")
        logger.info(f"Objects:        {len(masks)}")
        logger.info(f"Output:         {output_path}")

    finally:
        # Cleanup
        logger.debug(f"Cleaning up temporary directory: {temp_dir}")
        shutil.rmtree(temp_dir, ignore_errors=True)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Segment and track objects in a video using SAM2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "video",
        type=Path,
        help="Path to input video file",
    )

    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("output"),
        help="Output directory",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="sam2/checkpoints/sam2.1_hiera_large.pt",
        help="Path to SAM2 checkpoint",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
        help="SAM2 model config",
    )

    parser.add_argument(
        "--min-area",
        type=int,
        default=1000,
        help="Minimum mask area to track",
    )

    parser.add_argument(
        "--points-per-side",
        type=int,
        default=16,
        help="Grid density for mask generation (higher = more masks)",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Output video FPS",
    )

    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip output video creation (save frames only)",
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()
    logger = setup_logging(args.verbose)

    # Validate input
    if not args.video.exists():
        logger.error(f"Video not found: {args.video}")
        return 1

    # Build config
    config = Config(
        checkpoint=args.checkpoint,
        model_config=args.config,
        min_mask_area=args.min_area,
        points_per_side=args.points_per_side,
        output_fps=args.fps,
        output_video=not args.no_video,
    )

    try:
        run_pipeline(args.video, args.output, config, logger)
        return 0
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        if args.verbose:
            logger.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    sys.exit(main())
