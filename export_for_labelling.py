#!/usr/bin/env python3
"""
Export SAM2 Outputs for Manual Labelling
=========================================

Processes videos and exports SAM2 masks in a format optimized for
manual labelling with tools like CVAT, Label Studio, or Labelbox.

Usage:
    python export_for_labelling.py --videos video1.mov video2.mp4 --output labelling_export
    python export_for_labelling.py --frames-dir existing_frames --output labelling_export
    python export_for_labelling.py --videos video1.mov --sample 60 --output labelling_export
"""

import argparse
import csv
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass
class ExportConfig:
    """Configuration for export."""
    checkpoint: str = "sam2/checkpoints/sam2.1_hiera_large.pt"
    model_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    points_per_side: int = 32
    pred_iou_thresh: float = 0.7
    stability_score_thresh: float = 0.85
    min_mask_area: int = 500
    sample_frames: Optional[int] = None  # None = all frames


@dataclass
class COCODataset:
    """COCO format dataset builder."""
    images: list = field(default_factory=list)
    annotations: list = field(default_factory=list)
    categories: list = field(default_factory=lambda: [
        {"id": 1, "name": "liver", "supercategory": "anatomy"},
        {"id": 2, "name": "gallbladder", "supercategory": "anatomy"},
        {"id": 3, "name": "fat", "supercategory": "anatomy"},
        {"id": 4, "name": "vessel", "supercategory": "anatomy"},
        {"id": 5, "name": "instrument", "supercategory": "tool"},
        {"id": 6, "name": "blood", "supercategory": "anatomy"},
        {"id": 7, "name": "other_tissue", "supercategory": "anatomy"},
        {"id": 8, "name": "unknown", "supercategory": "unknown"},
    ])

    _image_id: int = 0
    _annotation_id: int = 0

    def add_image(self, filename: str, width: int, height: int) -> int:
        """Add image and return its ID."""
        self._image_id += 1
        self.images.append({
            "id": self._image_id,
            "file_name": filename,
            "width": width,
            "height": height,
        })
        return self._image_id

    def add_annotation(
        self,
        image_id: int,
        mask: np.ndarray,
        bbox: list,
        area: int,
        confidence: float,
        heuristic_label: str = "unknown",
    ) -> int:
        """Add annotation and return its ID."""
        self._annotation_id += 1

        # Convert mask to RLE
        rle = self._mask_to_rle(mask)

        # Map label to category ID
        category_map = {c["name"]: c["id"] for c in self.categories}
        category_id = category_map.get(heuristic_label, 8)  # 8 = unknown

        self.annotations.append({
            "id": self._annotation_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": rle,
            "bbox": [float(x) for x in bbox],  # [x, y, width, height]
            "area": int(area),
            "iscrowd": 0,
            "attributes": {
                "confidence": float(confidence),
                "heuristic_label": heuristic_label,
                "needs_review": confidence < 0.75,
            },
        })
        return self._annotation_id

    def _mask_to_rle(self, mask: np.ndarray) -> dict:
        """Convert binary mask to COCO RLE format."""
        from pycocotools import mask as mask_utils

        # Ensure mask is uint8 and Fortran contiguous
        mask = np.asfortranarray(mask.astype(np.uint8))
        rle = mask_utils.encode(mask)
        rle["counts"] = rle["counts"].decode("utf-8")
        return rle

    def to_dict(self) -> dict:
        """Export as COCO format dict."""
        return {
            "info": {
                "description": "SAM2 Auto-generated Masks for Labelling",
                "date_created": datetime.now().isoformat(),
                "version": "1.0",
            },
            "licenses": [],
            "images": self.images,
            "annotations": self.annotations,
            "categories": self.categories,
        }


def extract_frames(video_path: Path, output_dir: Path, sample: Optional[int] = None) -> list[Path]:
    """Extract frames from video."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Determine which frames to extract
    if sample and sample < total_frames:
        frame_indices = np.linspace(0, total_frames - 1, sample, dtype=int)
    else:
        frame_indices = range(total_frames)

    frame_paths = []
    frame_indices_set = set(frame_indices)

    for idx in tqdm(range(total_frames), desc=f"Extracting {video_path.name}"):
        ret, frame = cap.read()
        if not ret:
            break

        if idx in frame_indices_set:
            frame_path = output_dir / f"frame_{idx:05d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frame_paths.append(frame_path)

    cap.release()
    return frame_paths


def load_sam2(config: ExportConfig):
    """Load SAM2 model and mask generator."""
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading SAM2 on {device}")

    model = build_sam2(
        config_file=config.model_config,
        ckpt_path=config.checkpoint,
        device=device,
    )

    mask_generator = SAM2AutomaticMaskGenerator(
        model=model,
        points_per_side=config.points_per_side,
        pred_iou_thresh=config.pred_iou_thresh,
        stability_score_thresh=config.stability_score_thresh,
        min_mask_region_area=config.min_mask_area,
    )

    return mask_generator


def compute_heuristic_label(mask: np.ndarray, image_rgb: np.ndarray, features: dict) -> tuple[str, float]:
    """Simple heuristic labeling based on visual features."""
    area_ratio = features.get("area_ratio", 0)
    mean_hue = features.get("mean_hue", 0)
    saturation = features.get("saturation", 0)
    brightness = features.get("brightness", 0)
    elongation = features.get("elongation", 1)

    # Very dark = background
    if brightness < 0.1:
        return "unknown", 0.6

    # Low saturation + bright + elongated = instrument
    if saturation < 0.25 and brightness > 0.4 and elongation > 2.0:
        return "instrument", 0.7

    # Large area + brownish = liver
    if area_ratio > 0.15 and 0 <= mean_hue <= 25:
        return "liver", 0.65

    # Yellow hue = fat
    if 20 <= mean_hue <= 45 and saturation > 0.3:
        return "fat", 0.6

    # Greenish, small = gallbladder
    if 40 <= mean_hue <= 90 and area_ratio < 0.15:
        return "gallbladder", 0.5

    # Red hue + high saturation = blood
    if (mean_hue < 10 or mean_hue > 170) and saturation > 0.5:
        return "blood", 0.6

    # Small + elongated = vessel
    if area_ratio < 0.05 and elongation > 2.0:
        return "vessel", 0.5

    return "other_tissue", 0.4


def extract_features(mask: np.ndarray, image_rgb: np.ndarray) -> dict:
    """Extract visual features from masked region."""
    h, w = image_rgb.shape[:2]
    masked_pixels = image_rgb[mask]

    if len(masked_pixels) == 0:
        return {}

    # Convert to HSV
    image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    masked_hsv = image_hsv[mask]

    mean_hsv = masked_hsv.mean(axis=0)

    # Shape features
    area = mask.sum()
    area_ratio = area / (h * w)

    # Elongation
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    elongation = 1.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if len(largest) >= 5:
            (_, _), (ma, MA), _ = cv2.fitEllipse(largest)
            elongation = MA / ma if ma > 0 else 1

    return {
        "mean_hue": float(mean_hsv[0]),
        "saturation": float(mean_hsv[1] / 255.0),
        "brightness": float(mean_hsv[2] / 255.0),
        "area_ratio": float(area_ratio),
        "elongation": float(elongation),
    }


def create_visualization(image: np.ndarray, masks: list[dict], output_path: Path):
    """Create visualization with all masks overlaid."""
    vis = image.copy()

    # Generate colors
    np.random.seed(42)
    colors = [np.random.randint(50, 255, 3).tolist() for _ in range(len(masks))]

    for mask_data, color in zip(masks, colors):
        mask = mask_data["segmentation"]
        vis[mask] = (np.array(color) * 0.5 + vis[mask] * 0.5).astype(np.uint8)

        # Draw contour
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)

    cv2.imwrite(str(output_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def save_mask_png(mask: np.ndarray, output_path: Path):
    """Save individual mask as PNG."""
    cv2.imwrite(str(output_path), mask.astype(np.uint8) * 255)


def export_for_labelling(
    video_paths: list[Path],
    output_dir: Path,
    config: ExportConfig,
    frames_dir: Optional[Path] = None,
):
    """Main export function."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create output directories
    images_dir = output_dir / "images"
    annotations_dir = output_dir / "annotations"
    visualizations_dir = output_dir / "visualizations"
    masks_dir = output_dir / "masks"

    for d in [images_dir, annotations_dir, visualizations_dir, masks_dir]:
        d.mkdir(exist_ok=True)

    # Load SAM2
    mask_generator = load_sam2(config)

    # Initialize COCO dataset
    coco = COCODataset()

    # Review priority list
    review_list = []

    # Process each video
    for video_path in video_paths:
        video_name = video_path.stem
        logger.info(f"Processing: {video_name}")

        # Extract frames (or use existing)
        if frames_dir and frames_dir.exists():
            frame_paths = sorted(frames_dir.glob("*.jpg")) + sorted(frames_dir.glob("*.png"))
            if config.sample_frames and len(frame_paths) > config.sample_frames:
                indices = np.linspace(0, len(frame_paths) - 1, config.sample_frames, dtype=int)
                frame_paths = [frame_paths[i] for i in indices]
        else:
            temp_frames_dir = output_dir / ".temp_frames" / video_name
            frame_paths = extract_frames(video_path, temp_frames_dir, config.sample_frames)

        # Process each frame
        for frame_path in tqdm(frame_paths, desc=f"Processing {video_name}"):
            # Load image
            image = cv2.imread(str(frame_path))
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]

            # Generate masks
            masks = mask_generator.generate(image_rgb)

            if not masks:
                continue

            # Create output filename with video prefix
            frame_name = f"{video_name}_{frame_path.stem}.jpg"

            # Copy frame to images/
            output_image_path = images_dir / frame_name
            shutil.copy(frame_path, output_image_path)

            # Add to COCO
            image_id = coco.add_image(frame_name, w, h)

            # Process each mask
            for mask_idx, mask_data in enumerate(masks):
                mask = mask_data["segmentation"]
                bbox = mask_data["bbox"]
                area = mask_data["area"]
                sam2_score = mask_data.get("predicted_iou", 0.5)

                # Extract features and compute heuristic label
                features = extract_features(mask, image_rgb)
                label, confidence = compute_heuristic_label(mask, image_rgb, features)

                # Combined confidence (SAM2 score * heuristic confidence)
                combined_conf = sam2_score * confidence

                # Add to COCO
                ann_id = coco.add_annotation(
                    image_id=image_id,
                    mask=mask,
                    bbox=bbox,
                    area=area,
                    confidence=combined_conf,
                    heuristic_label=label,
                )

                # Add to review list
                review_list.append({
                    "annotation_id": ann_id,
                    "image": frame_name,
                    "mask_index": mask_idx,
                    "label": label,
                    "confidence": combined_conf,
                    "area": area,
                    "needs_review": combined_conf < 0.5,
                })

                # Save individual mask PNG
                mask_filename = f"{video_name}_{frame_path.stem}_mask_{mask_idx:02d}.png"
                save_mask_png(mask, masks_dir / mask_filename)

            # Create visualization
            vis_path = visualizations_dir / frame_name
            create_visualization(image_rgb, masks, vis_path)

    # Save COCO annotations
    coco_path = annotations_dir / "sam2_predictions.json"
    with open(coco_path, "w") as f:
        json.dump(coco.to_dict(), f, indent=2)
    logger.info(f"Saved COCO annotations: {coco_path}")

    # Save review priority list (sorted by confidence, low first)
    review_list.sort(key=lambda x: x["confidence"])
    review_path = annotations_dir / "review_priority.csv"
    with open(review_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=review_list[0].keys())
        writer.writeheader()
        writer.writerows(review_list)
    logger.info(f"Saved review priority: {review_path}")

    # Create labelling guide
    guide_path = output_dir / "labelling_guide.md"
    guide_content = f"""# Labelling Guide

## Dataset Overview
- **Total images**: {len(coco.images)}
- **Total masks**: {len(coco.annotations)}
- **Masks needing review**: {sum(1 for r in review_list if r["needs_review"])}

## Directory Structure
```
{output_dir.name}/
├── images/              # Frames to label
├── annotations/
│   ├── sam2_predictions.json   # COCO format (import to CVAT/Label Studio)
│   └── review_priority.csv     # Start with low confidence masks
├── visualizations/      # Quick visual review
├── masks/               # Individual mask PNGs
└── labelling_guide.md   # This file
```

## Workflow
1. **Quick review**: Scan `visualizations/` for obvious errors
2. **Import**: Load `sam2_predictions.json` into your labelling tool
3. **Priority**: Review masks in order of `review_priority.csv` (lowest confidence first)
4. **Labels**: {', '.join(c['name'] for c in coco.categories)}

## Import Instructions

### CVAT
1. Create new task, upload images from `images/`
2. Go to Menu → Upload Annotations → COCO 1.0
3. Select `annotations/sam2_predictions.json`

### Label Studio
1. Create project with image labeling template
2. Import images from `images/`
3. Use COCO converter for pre-annotations

Generated: {datetime.now().isoformat()}
"""
    with open(guide_path, "w") as f:
        f.write(guide_content)
    logger.info(f"Saved labelling guide: {guide_path}")

    # Cleanup temp frames
    temp_dir = output_dir / ".temp_frames"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    # Summary
    logger.info("=" * 50)
    logger.info("Export complete!")
    logger.info(f"  Images: {len(coco.images)}")
    logger.info(f"  Masks: {len(coco.annotations)}")
    logger.info(f"  Needs review: {sum(1 for r in review_list if r['needs_review'])}")
    logger.info(f"  Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Export SAM2 outputs for manual labelling",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--videos", "-v",
        nargs="+",
        type=Path,
        help="Video files to process",
    )
    parser.add_argument(
        "--frames-dir", "-f",
        type=Path,
        help="Existing frames directory (skip video extraction)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("labelling_export"),
        help="Output directory",
    )
    parser.add_argument(
        "--sample", "-n",
        type=int,
        default=None,
        help="Sample N frames per video (default: all)",
    )
    parser.add_argument(
        "--checkpoint",
        default="sam2/checkpoints/sam2.1_hiera_large.pt",
        help="SAM2 checkpoint path",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Minimum mask area in pixels",
    )

    args = parser.parse_args()

    if not args.videos and not args.frames_dir:
        parser.error("Either --videos or --frames-dir is required")

    config = ExportConfig(
        checkpoint=args.checkpoint,
        sample_frames=args.sample,
        min_mask_area=args.min_area,
    )

    video_paths = args.videos or [args.frames_dir]

    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        logger.error("pycocotools required. Install with: uv pip install pycocotools")
        return 1

    export_for_labelling(
        video_paths=video_paths,
        output_dir=args.output,
        config=config,
        frames_dir=args.frames_dir,
    )

    return 0


if __name__ == "__main__":
    exit(main())
