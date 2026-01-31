"""
SAM2 Mask Extractor
===================

Extracts masks from frames using SAM2 automatic mask generation.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch


class SAM2MaskExtractor:
    """
    Extract segmentation masks from frames using SAM2.
    
    Args:
        checkpoint_path: Path to SAM2 checkpoint
        config: SAM2 configuration dict
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        config: dict,
        model_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    ):
        self.config = config
        self.model_config = model_config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load SAM2
        self.model, self.mask_generator = self._load_model(checkpoint_path)

        print(f"SAM2 loaded on {self.device}")

    def _load_model(self, checkpoint_path: str):
        """Load SAM2 model and create mask generator."""
        try:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

            model = build_sam2(
                config_file=self.model_config,
                ckpt_path=checkpoint_path,
                device=self.device,
            )
            
            mask_generator = SAM2AutomaticMaskGenerator(
                model=model,
                points_per_side=self.config.get("points_per_side", 32),
                pred_iou_thresh=self.config.get("pred_iou_thresh", 0.7),
                stability_score_thresh=self.config.get("stability_score_thresh", 0.85),
                min_mask_region_area=self.config.get("min_mask_region_area", 500),
            )
            
            return model, mask_generator
            
        except ImportError:
            raise ImportError(
                "SAM2 not installed. Install with: pip install segment-anything-2"
            )
    
    def extract_masks(self, frame_path: Path) -> list[dict]:
        """
        Extract all masks from a frame.
        
        Args:
            frame_path: Path to image file
            
        Returns:
            List of mask dictionaries with:
                - segmentation: binary mask (H, W)
                - area: mask area in pixels
                - bbox: bounding box [x, y, w, h]
                - predicted_iou: SAM2's IoU prediction
                - stability_score: mask stability score
                - crop_box: crop box used for generation
                - features: extracted visual features
        """
        # Load image
        image = cv2.imread(str(frame_path))
        if image is None:
            raise ValueError(f"Could not load image: {frame_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Generate masks
        masks = self.mask_generator.generate(image_rgb)
        
        # Enrich with additional features
        enriched_masks = []
        for mask_data in masks:
            enriched = self._enrich_mask_data(mask_data, image_rgb)
            enriched_masks.append(enriched)
        
        # Sort by area (largest first)
        enriched_masks.sort(key=lambda x: x["area"], reverse=True)
        
        return enriched_masks
    
    def _enrich_mask_data(self, mask_data: dict, image_rgb: np.ndarray) -> dict:
        """Add computed features to mask data."""
        mask = mask_data["segmentation"]
        bbox = mask_data["bbox"]  # [x, y, w, h]
        
        # Extract masked region
        x, y, w, h = map(int, bbox)
        
        # Compute visual features
        features = self._compute_features(mask, image_rgb, bbox)
        
        return {
            "segmentation": mask,
            "area": mask_data["area"],
            "bbox": bbox,
            "predicted_iou": mask_data.get("predicted_iou", 0),
            "stability_score": mask_data.get("stability_score", 0),
            "features": features,
        }
    
    def _compute_features(
        self, 
        mask: np.ndarray, 
        image_rgb: np.ndarray,
        bbox: list,
    ) -> dict:
        """
        Compute visual features for a mask.
        
        Features useful for heuristic labeling:
        - Color statistics (HSV)
        - Shape properties
        - Position in frame
        - Texture metrics
        """
        x, y, w, h = map(int, bbox)
        img_h, img_w = image_rgb.shape[:2]
        
        # Get masked pixels
        masked_pixels = image_rgb[mask]
        
        if len(masked_pixels) == 0:
            return self._empty_features()
        
        # Convert to HSV for color analysis
        image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        masked_hsv = image_hsv[mask]
        
        # Color statistics
        mean_rgb = masked_pixels.mean(axis=0)
        mean_hsv = masked_hsv.mean(axis=0)
        std_hsv = masked_hsv.std(axis=0)
        
        # Shape properties
        area = mask.sum()
        area_ratio = area / (img_h * img_w)
        
        # Bounding box aspect ratio
        aspect_ratio = w / h if h > 0 else 1
        
        # Elongation (how thin/elongated)
        # Using contour-based computation
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        elongation = 1.0
        solidity = 1.0
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if len(largest_contour) >= 5:
                ellipse = cv2.fitEllipse(largest_contour)
                (_, _), (ma, MA), _ = ellipse
                elongation = MA / ma if ma > 0 else 1
            
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 1
        
        # Position (normalized center)
        center_x = (x + w / 2) / img_w
        center_y = (y + h / 2) / img_h
        
        # Edge proximity
        edge_proximity = min(x, y, img_w - (x + w), img_h - (y + h)) / min(img_w, img_h)
        
        # Brightness and saturation
        brightness = mean_hsv[2] / 255.0
        saturation = mean_hsv[1] / 255.0
        
        # Texture (simple variance-based)
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        masked_gray = gray[mask]
        texture_variance = masked_gray.var() / 255.0 if len(masked_gray) > 0 else 0
        
        return {
            # Color
            "mean_hue": float(mean_hsv[0]),
            "mean_saturation": float(saturation),
            "mean_brightness": float(brightness),
            "std_hue": float(std_hsv[0]),
            "mean_rgb": mean_rgb.tolist(),
            
            # Shape
            "area_ratio": float(area_ratio),
            "aspect_ratio": float(aspect_ratio),
            "elongation": float(elongation),
            "solidity": float(solidity),
            
            # Position
            "center_x": float(center_x),
            "center_y": float(center_y),
            "edge_proximity": float(edge_proximity),
            
            # Texture
            "texture_variance": float(texture_variance),
            
            # Derived flags
            "is_large": area_ratio > 0.15,
            "is_small": area_ratio < 0.02,
            "is_elongated": elongation > 2.5,
            "is_metallic": saturation < 0.2 and brightness > 0.4,
            "is_at_edge": edge_proximity < 0.05,
        }
    
    def _empty_features(self) -> dict:
        """Return empty features dict."""
        return {
            "mean_hue": 0, "mean_saturation": 0, "mean_brightness": 0,
            "std_hue": 0, "mean_rgb": [0, 0, 0],
            "area_ratio": 0, "aspect_ratio": 1, "elongation": 1, "solidity": 1,
            "center_x": 0.5, "center_y": 0.5, "edge_proximity": 0,
            "texture_variance": 0,
            "is_large": False, "is_small": True, "is_elongated": False,
            "is_metallic": False, "is_at_edge": False,
        }
