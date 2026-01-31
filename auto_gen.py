#!/usr/bin/env python3
"""
Automatic Mask Generation with SAM2

Generates segmentation masks for all objects in an image using SAM2's
automatic mask generator.

Usage:
    python auto_gen.py image.jpg
    python auto_gen.py image.jpg --output masks.jpg --points-per-side 32
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


def show_masks_on_image(image: np.ndarray, masks: list[dict]) -> np.ndarray:
    """Overlay masks on image with random colors."""
    overlay = image.copy()
    np.random.seed(42)

    for mask in masks:
        color = np.random.randint(0, 255, 3, dtype=np.uint8)
        seg = mask["segmentation"]
        overlay[seg] = (overlay[seg] * 0.5 + color * 0.5).astype(np.uint8)

    return overlay


def main():
    parser = argparse.ArgumentParser(
        description="Generate automatic masks with SAM2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output image path (default: input_masks.jpg)",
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
        "--points-per-side",
        type=int,
        default=32,
        help="Grid density for mask generation",
    )
    parser.add_argument(
        "--pred-iou-thresh",
        type=float,
        default=0.7,
        help="IoU prediction threshold",
    )
    parser.add_argument(
        "--stability-thresh",
        type=float,
        default=0.85,
        help="Mask stability threshold",
    )

    args = parser.parse_args()

    if not args.image.exists():
        print(f"Error: Image not found: {args.image}")
        return 1

    # Default output path
    if args.output is None:
        args.output = args.image.parent / f"{args.image.stem}_masks.jpg"

    # Load model
    print(f"Loading SAM2 model...")
    sam2 = build_sam2(
        config_file=args.config,
        ckpt_path=args.checkpoint,
    )

    mask_generator = SAM2AutomaticMaskGenerator(
        sam2,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_thresh,
    )

    # Load and process image
    print(f"Processing: {args.image}")
    image = cv2.imread(str(args.image))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    masks = mask_generator.generate(image_rgb)

    # Print results
    print(f"Found {len(masks)} masks")
    for i, mask in enumerate(masks[:10]):
        print(f"  Mask {i}: area={mask['area']}, score={mask['predicted_iou']:.3f}")
    if len(masks) > 10:
        print(f"  ... and {len(masks) - 10} more")

    # Save visualization
    output = show_masks_on_image(image, masks)
    cv2.imwrite(str(args.output), output)
    print(f"Saved: {args.output}")

    return 0


if __name__ == "__main__":
    exit(main())
