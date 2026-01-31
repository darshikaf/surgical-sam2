"""
COCO Dataset Builder
====================

Builds COCO-format annotations from bootstrapped labels.
"""

import json
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class COCODatasetBuilder:
    """
    Build COCO-format dataset from bootstrapped labels.
    
    Args:
        classes: List of class definitions
        output_dir: Directory to save dataset
    """
    
    def __init__(self, classes: list[dict], output_dir: Path):
        self.classes = classes
        self.output_dir = Path(output_dir)
        
        # Create directories
        self.images_dir = self.output_dir / "images"
        self.annotations_dir = self.output_dir / "annotations"
        self.masks_dir = self.output_dir / "masks"  # Optional: save raw masks
        
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        
        # Build class mapping
        self.name_to_id = {c["name"]: c["id"] for c in classes}
        
        # Storage for annotations
        self.images = []
        self.annotations = []
        self.image_id_counter = 0
        self.annotation_id_counter = 0
    
    def add_frame(self, frame_path: Path, labeled_masks: list[dict]):
        """
        Add a frame and its labeled masks to the dataset.
        
        Args:
            frame_path: Path to source frame
            labeled_masks: List of mask dicts with 'label', 'confidence', etc.
        """
        # Copy image to dataset
        self.image_id_counter += 1
        image_id = self.image_id_counter
        
        # Read image to get dimensions
        img = cv2.imread(str(frame_path))
        if img is None:
            print(f"Warning: Could not read {frame_path}")
            return
        
        height, width = img.shape[:2]
        
        # New filename
        new_filename = f"frame_{image_id:06d}.png"
        new_path = self.images_dir / new_filename
        
        # Copy image
        shutil.copy(frame_path, new_path)
        
        # Add image entry
        self.images.append({
            "id": image_id,
            "file_name": new_filename,
            "width": width,
            "height": height,
            "original_path": str(frame_path),
        })
        
        # Add annotations for each mask
        for mask_data in labeled_masks:
            self._add_annotation(image_id, mask_data, height, width)
    
    def _add_annotation(
        self,
        image_id: int,
        mask_data: dict,
        img_height: int,
        img_width: int,
    ):
        """Add a single annotation."""
        self.annotation_id_counter += 1
        annotation_id = self.annotation_id_counter
        
        mask = mask_data["segmentation"]
        label = mask_data.get("label", "unknown")
        confidence = mask_data.get("confidence", 0.0)
        method = mask_data.get("method", "unknown")
        
        # Get category ID
        category_id = self.name_to_id.get(label, self.name_to_id.get("unknown", 0))
        
        # Convert mask to RLE
        rle = self._mask_to_rle(mask)
        
        # Compute bbox from mask
        bbox = self._mask_to_bbox(mask)
        
        # Compute area
        area = int(mask.sum())
        
        # Build annotation
        annotation = {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": rle,
            "area": area,
            "bbox": bbox,
            "iscrowd": 0,
            
            # Custom metadata for tracking
            "attributes": {
                "confidence": confidence,
                "method": method,
                "label_name": label,
                "sam2_iou": mask_data.get("predicted_iou", 0),
                "sam2_stability": mask_data.get("stability_score", 0),
                "verified": False,
            }
        }
        
        # Add VLM reasoning if present
        if "vlm_reasoning" in mask_data:
            annotation["attributes"]["vlm_reasoning"] = mask_data["vlm_reasoning"]
        
        # Add heuristic info if present
        if "heuristic_label" in mask_data:
            annotation["attributes"]["heuristic_label"] = mask_data["heuristic_label"]
            annotation["attributes"]["heuristic_confidence"] = mask_data.get("heuristic_confidence", 0)
        
        self.annotations.append(annotation)
    
    def _mask_to_rle(self, mask: np.ndarray) -> dict:
        """
        Convert binary mask to COCO RLE format.
        
        Args:
            mask: Binary mask (H, W)
            
        Returns:
            RLE dict with 'counts' and 'size'
        """
        # Flatten mask in column-major (Fortran) order as COCO expects
        mask_flat = mask.flatten(order='F')
        
        # Find run lengths
        runs = []
        prev = 0
        count = 0
        
        for val in mask_flat:
            if val == prev:
                count += 1
            else:
                runs.append(count)
                count = 1
                prev = val
        runs.append(count)
        
        # COCO RLE starts with 0s, so if mask starts with 1, prepend 0
        if mask_flat[0] == 1:
            runs = [0] + runs
        
        return {
            "counts": runs,
            "size": list(mask.shape),
        }
    
    def _mask_to_bbox(self, mask: np.ndarray) -> list:
        """
        Compute bounding box from mask.
        
        Returns:
            [x, y, width, height] in COCO format
        """
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if not rows.any() or not cols.any():
            return [0, 0, 0, 0]
        
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        
        return [int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1)]
    
    def finalize(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ):
        """
        Finalize dataset and save to disk.
        
        Splits data and saves train.json, val.json, test.json.
        """
        random.seed(seed)
        
        # Shuffle images
        image_ids = [img["id"] for img in self.images]
        random.shuffle(image_ids)
        
        # Split
        n = len(image_ids)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train_ids = set(image_ids[:n_train])
        val_ids = set(image_ids[n_train:n_train + n_val])
        test_ids = set(image_ids[n_train + n_val:])
        
        # Build category list
        categories = [
            {"id": c["id"], "name": c["name"]}
            for c in self.classes
        ]
        
        # Info
        info = {
            "description": "Bootstrapped Laparoscopic Segmentation Dataset",
            "version": "1.0",
            "year": datetime.now().year,
            "contributor": "Bootstrap Pipeline",
            "date_created": datetime.now().isoformat(),
        }
        
        # Split and save
        splits = {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        }
        
        for split_name, split_ids in splits.items():
            split_images = [img for img in self.images if img["id"] in split_ids]
            split_annotations = [ann for ann in self.annotations if ann["image_id"] in split_ids]
            
            coco_data = {
                "info": info,
                "categories": categories,
                "images": split_images,
                "annotations": split_annotations,
            }
            
            output_path = self.annotations_dir / f"{split_name}.json"
            with open(output_path, "w") as f:
                json.dump(coco_data, f, indent=2)
            
            print(f"Saved {split_name}: {len(split_images)} images, {len(split_annotations)} annotations")
        
        # Save combined dataset too
        coco_all = {
            "info": info,
            "categories": categories,
            "images": self.images,
            "annotations": self.annotations,
        }
        
        with open(self.annotations_dir / "all.json", "w") as f:
            json.dump(coco_all, f, indent=2)
        
        print(f"\nTotal: {len(self.images)} images, {len(self.annotations)} annotations")


def decode_rle(rle: dict) -> np.ndarray:
    """
    Decode RLE to binary mask.
    
    Utility function for loading saved annotations.
    """
    counts = rle["counts"]
    size = rle["size"]
    
    mask_flat = np.zeros(size[0] * size[1], dtype=np.uint8)
    
    pos = 0
    val = 0
    for count in counts:
        mask_flat[pos:pos + count] = val
        pos += count
        val = 1 - val
    
    return mask_flat.reshape(size, order='F')
