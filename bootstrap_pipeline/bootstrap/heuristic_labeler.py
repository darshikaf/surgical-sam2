"""
Heuristic Labeler
=================

Rule-based labeling using visual and spatial features.
Fast and free, but limited accuracy.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class HeuristicLabeler:
    """
    Label masks using hand-crafted heuristics.
    
    Heuristics are based on:
    - Color (HSV ranges for different tissues)
    - Size (liver is large, vessels are small)
    - Shape (instruments are elongated)
    - Position (typical anatomical positions)
    - Texture (metallic vs tissue)
    
    Args:
        classes: List of class definitions
        config: Heuristic configuration
    """
    
    def __init__(self, classes: list[dict], config: dict):
        self.classes = {c["name"]: c for c in classes}
        self.class_names = [c["name"] for c in classes]
        self.config = config
        
        # Build class name to ID mapping
        self.name_to_id = {c["name"]: c["id"] for c in classes}
    
    def label(
        self,
        mask: np.ndarray,
        frame_path: Path,
        mask_features: dict,
    ) -> tuple[str, float, str]:
        """
        Assign a label to a mask using heuristics.
        
        Args:
            mask: Binary mask (H, W)
            frame_path: Path to source frame
            mask_features: Pre-computed features from SAM2 extractor
            
        Returns:
            label: Class name
            confidence: Confidence score (0-1)
            method: "heuristic"
        """
        features = mask_features.get("features", {})
        
        # Apply rules in order of confidence
        rules = [
            self._check_background,
            self._check_instrument,
            self._check_blood,
            self._check_liver,
            self._check_fat,
            self._check_gallbladder,
            self._check_vessel,
            self._check_other_tissue,
        ]
        
        best_label = "unknown"
        best_confidence = 0.0
        
        for rule in rules:
            label, confidence = rule(features, mask)
            if confidence > best_confidence:
                best_label = label
                best_confidence = confidence
        
        return best_label, best_confidence, "heuristic"
    
    def _check_background(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """Check if mask is background (black regions)."""
        brightness = features.get("mean_brightness", 0.5)
        saturation = features.get("mean_saturation", 0.5)
        is_at_edge = features.get("is_at_edge", False)
        
        # Very dark regions at edges are likely background
        if brightness < 0.1 and is_at_edge:
            return "background", 0.9
        
        if brightness < 0.05:
            return "background", 0.85
        
        return "background", 0.0
    
    def _check_instrument(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """
        Check if mask is a surgical instrument.
        
        Instruments are:
        - Metallic (low saturation, medium-high brightness)
        - Elongated
        - Often have high texture variance (reflections)
        """
        is_metallic = features.get("is_metallic", False)
        is_elongated = features.get("is_elongated", False)
        saturation = features.get("mean_saturation", 0.5)
        brightness = features.get("mean_brightness", 0.5)
        elongation = features.get("elongation", 1.0)
        
        sat_thresh = self.config.get("instrument_saturation_max", 0.2)
        bright_thresh = self.config.get("instrument_brightness_min", 0.4)
        elong_thresh = self.config.get("instrument_elongation_min", 2.5)
        
        confidence = 0.0
        
        # Strong metallic appearance
        if saturation < sat_thresh and brightness > bright_thresh:
            confidence += 0.4
        
        # Elongated shape
        if elongation > elong_thresh:
            confidence += 0.3
        elif elongation > 2.0:
            confidence += 0.15
        
        # Very low saturation is strong signal
        if saturation < 0.1:
            confidence += 0.2
        
        # Cap at 0.95
        confidence = min(confidence, 0.95)
        
        return "instrument", confidence
    
    def _check_blood(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """
        Check if mask is blood.
        
        Blood is:
        - Red (low hue in HSV)
        - High saturation (vivid red)
        - Often appears wet/glossy
        """
        mean_hue = features.get("mean_hue", 90)
        saturation = features.get("mean_saturation", 0.5)
        brightness = features.get("mean_brightness", 0.5)
        area_ratio = features.get("area_ratio", 0.1)
        
        hue_range = self.config.get("blood_hue_range", [0, 10])
        sat_min = self.config.get("blood_saturation_min", 0.5)
        
        confidence = 0.0
        
        # Red hue (wraps around 0/180 in HSV)
        if mean_hue <= hue_range[1] or mean_hue >= 170:
            confidence += 0.4
        
        # High saturation
        if saturation >= sat_min:
            confidence += 0.3
        
        # Blood pools are usually not huge
        if area_ratio < 0.1:
            confidence += 0.1
        
        # Vivid red is strong signal
        if saturation > 0.6 and (mean_hue <= 10 or mean_hue >= 170):
            confidence += 0.15
        
        return "blood", min(confidence, 0.9)
    
    def _check_liver(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """
        Check if mask is liver.
        
        Liver is:
        - Large (biggest organ in view)
        - Brown/reddish color
        - Usually in upper portion of frame
        """
        mean_hue = features.get("mean_hue", 90)
        saturation = features.get("mean_saturation", 0.5)
        area_ratio = features.get("area_ratio", 0.1)
        center_y = features.get("center_y", 0.5)
        is_large = features.get("is_large", False)
        
        hue_range = self.config.get("liver_hue_range", [0, 25])
        min_area = self.config.get("liver_min_area", 0.15)
        
        confidence = 0.0
        
        # Large area
        if area_ratio >= min_area:
            confidence += 0.35
        elif area_ratio >= 0.1:
            confidence += 0.15
        
        # Brown/reddish hue
        if hue_range[0] <= mean_hue <= hue_range[1]:
            confidence += 0.3
        
        # Moderate saturation (not too vivid, not gray)
        if 0.2 <= saturation <= 0.6:
            confidence += 0.15
        
        # Often in upper half
        if center_y < 0.5:
            confidence += 0.1
        
        return "liver", min(confidence, 0.9)
    
    def _check_fat(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """
        Check if mask is fat.
        
        Fat is:
        - Yellow color
        - Can vary in size
        - Often around organs
        """
        mean_hue = features.get("mean_hue", 90)
        saturation = features.get("mean_saturation", 0.5)
        brightness = features.get("mean_brightness", 0.5)
        
        hue_range = self.config.get("fat_hue_range", [20, 45])
        sat_min = self.config.get("fat_saturation_min", 0.3)
        
        confidence = 0.0
        
        # Yellow hue
        if hue_range[0] <= mean_hue <= hue_range[1]:
            confidence += 0.5
        
        # Moderate to high saturation
        if saturation >= sat_min:
            confidence += 0.2
        
        # Usually bright
        if brightness > 0.4:
            confidence += 0.1
        
        return "fat", min(confidence, 0.85)
    
    def _check_gallbladder(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """
        Check if mask is gallbladder.
        
        Gallbladder is:
        - Small to medium size
        - Greenish or dark appearance (bile)
        - Usually centrally located
        """
        mean_hue = features.get("mean_hue", 90)
        saturation = features.get("mean_saturation", 0.5)
        area_ratio = features.get("area_ratio", 0.1)
        center_x = features.get("center_x", 0.5)
        center_y = features.get("center_y", 0.5)
        
        max_area = self.config.get("gallbladder_max_area", 0.12)
        
        confidence = 0.0
        
        # Size constraint
        if 0.02 <= area_ratio <= max_area:
            confidence += 0.25
        
        # Greenish hue (60-90 in HSV) or dark
        if 50 <= mean_hue <= 100:
            confidence += 0.35
        
        # Somewhat central position
        if 0.3 <= center_x <= 0.7 and 0.3 <= center_y <= 0.7:
            confidence += 0.15
        
        # Gallbladder is tricky - keep confidence moderate
        return "gallbladder", min(confidence, 0.7)
    
    def _check_vessel(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """
        Check if mask is a vessel (cystic duct, hepatic vein, etc.).
        
        Vessels are:
        - Small and thin
        - Elongated
        - Often reddish (veins) or whitish (ducts)
        """
        area_ratio = features.get("area_ratio", 0.1)
        elongation = features.get("elongation", 1.0)
        is_small = features.get("is_small", False)
        
        max_area = self.config.get("vessel_max_area", 0.05)
        
        confidence = 0.0
        
        # Small area
        if area_ratio <= max_area:
            confidence += 0.3
        
        # Elongated
        if elongation > 2.0:
            confidence += 0.3
        elif elongation > 1.5:
            confidence += 0.15
        
        # Very thin structures
        if is_small and elongation > 1.5:
            confidence += 0.15
        
        # Vessels are hard to identify - moderate confidence
        return "vessel", min(confidence, 0.65)
    
    def _check_other_tissue(self, features: dict, mask: np.ndarray) -> tuple[str, float]:
        """
        Default category for tissue that doesn't match other rules.
        
        Includes: connective tissue, abdominal wall, etc.
        """
        saturation = features.get("mean_saturation", 0.5)
        brightness = features.get("mean_brightness", 0.5)
        is_at_edge = features.get("is_at_edge", False)
        
        confidence = 0.0
        
        # Tissue-like appearance (not metallic, not too dark)
        if saturation > 0.15 and brightness > 0.2:
            confidence += 0.3
        
        # Edge regions often are abdominal wall
        if is_at_edge:
            confidence += 0.2
        
        # This is a catch-all, keep confidence low
        return "other_tissue", min(confidence, 0.5)
    
    def get_class_id(self, class_name: str) -> int:
        """Get class ID from name."""
        return self.name_to_id.get(class_name, self.name_to_id.get("unknown", -1))
