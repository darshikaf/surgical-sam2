#!/usr/bin/env python3
"""
Point-Prompted Segmentation with SAM2

Segment specific objects by clicking on them (providing point coordinates).

Usage:
    python prompted_gen.py image.jpg --point 350,200
    python prompted_gen.py image.jpg --point 350,200 --point 100,150 --labels 1,0
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def parse_points(point_strs: list[str]) -> np.ndarray:
    """Parse point strings like '350,200' into array."""
    points = []
    for p in point_strs:
        x, y = map(int, p.split(","))
        points.append([x, y])
    return np.array(points)


def parse_labels(labels_str: str, num_points: int) -> np.ndarray:
    """Parse labels string. Default all to foreground (1)."""
    if labels_str:
        return np.array([int(x) for x in labels_str.split(",")])
    return np.ones(num_points, dtype=int)


def main():
    parser = argparse.ArgumentParser(
        description="Point-prompted segmentation with SAM2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument(
        "--point", "-p",
        action="append",
        required=True,
        help="Point coordinate as 'x,y' (can specify multiple)",
    )
    parser.add_argument(
        "--labels", "-l",
        default=None,
        help="Point labels as '1,0,1' (1=foreground, 0=background). Default: all foreground",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output image path (default: input_prompted.jpg)",
    )
    parser.add_argument(
        "--checkpoint",
        default="sam2/checkpoints/sam2.1_hiera_large.pt",
        help="SAM2 checkpoint path",
    )
    parser.add_argument(
        "--config",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
        help="SAM2 config path",
    )
    parser.add_argument(
        "--multimask",
        action="store_true",
        help="Return multiple mask options (picks best by default)",
    )

    args = parser.parse_args()

    if not args.image.exists():
        print(f"Error: Image not found: {args.image}")
        return 1

    # Parse inputs
    point_coords = parse_points(args.point)
    point_labels = parse_labels(args.labels, len(point_coords))

    # Default output path
    if args.output is None:
        args.output = args.image.parent / f"{args.image.stem}_prompted.jpg"

    # Load model
    print("Loading SAM2 model...")
    sam2 = build_sam2(
        config_file=args.config,
        ckpt_path=args.checkpoint,
    )
    predictor = SAM2ImagePredictor(sam2)

    # Load and process image
    print(f"Processing: {args.image}")
    image = cv2.imread(str(args.image))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    # Run prediction
    print(f"Points: {point_coords.tolist()}")
    print(f"Labels: {point_labels.tolist()} (1=fg, 0=bg)")

    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True,
    )

    # Results
    print(f"\nGenerated {len(masks)} mask options:")
    for i, score in enumerate(scores):
        print(f"  Mask {i}: score={score:.3f}")

    # Pick best mask
    best_idx = scores.argmax()
    best_mask = masks[best_idx].astype(bool)
    print(f"\nBest mask: {best_idx} (score={scores[best_idx]:.3f})")

    # Visualize
    output = image.copy()
    output[best_mask] = (np.array([0, 255, 0]) * 0.5 + output[best_mask] * 0.5).astype(np.uint8)

    # Draw prompt points
    for (x, y), label in zip(point_coords, point_labels):
        color = (0, 255, 0) if label == 1 else (0, 0, 255)  # Green=fg, Red=bg
        cv2.circle(output, (x, y), 8, color, -1)
        cv2.circle(output, (x, y), 8, (255, 255, 255), 2)

    cv2.imwrite(str(args.output), output)
    print(f"Saved: {args.output}")

    return 0


if __name__ == "__main__":
    exit(main())
