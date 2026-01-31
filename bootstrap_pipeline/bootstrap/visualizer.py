"""
Bootstrap Visualizer
====================

Generate visualizations of bootstrapped labels for QA and debugging.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class BootstrapVisualizer:
    """
    Generate visualizations of bootstrapped labels.
    
    Args:
        classes: List of class definitions with colors
        output_dir: Directory to save visualizations
    """
    
    def __init__(self, classes: list[dict], output_dir: Path):
        self.classes = {c["name"]: c for c in classes}
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Counter for filenames
        self.frame_counter = 0
    
    def save_frame_visualization(
        self,
        frame_path: Path,
        labeled_masks: list[dict],
        show_confidence: bool = True,
    ):
        """
        Save visualization of labeled masks on frame.
        
        Creates side-by-side: original | segmentation overlay | labels
        """
        self.frame_counter += 1
        
        # Load frame
        frame = cv2.imread(str(frame_path))
        if frame is None:
            return
        
        h, w = frame.shape[:2]
        
        # Create overlay image
        overlay = frame.copy()
        
        # Create label image (colored masks)
        label_image = np.zeros_like(frame)
        
        # Draw each mask
        for mask_data in labeled_masks:
            mask = mask_data["segmentation"]
            label = mask_data.get("label", "unknown")
            confidence = mask_data.get("confidence", 0)
            method = mask_data.get("method", "unknown")
            
            # Get color
            class_info = self.classes.get(label, self.classes.get("unknown", {}))
            color = class_info.get("color", [128, 128, 128])
            color_bgr = color[::-1]  # RGB to BGR
            
            # Apply to label image
            label_image[mask] = color_bgr
            
            # Apply semi-transparent overlay
            overlay[mask] = overlay[mask] * 0.6 + np.array(color_bgr) * 0.4
            
            # Draw contour
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, color_bgr, 2)
            
            # Add label text
            if show_confidence and contours:
                # Find centroid
                M = cv2.moments(contours[0])
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    # Method indicator
                    method_char = "H" if method == "heuristic" else "V" if method == "vlm" else "?"
                    text = f"{label[:8]} {confidence:.0%} [{method_char}]"
                    
                    # Draw text with background
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.4
                    thickness = 1
                    
                    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                    cv2.rectangle(overlay, (cx - 2, cy - th - 2), (cx + tw + 2, cy + 2), (0, 0, 0), -1)
                    cv2.putText(overlay, text, (cx, cy), font, font_scale, (255, 255, 255), thickness)
        
        # Create side-by-side
        combined = np.hstack([frame, overlay, label_image])
        
        # Add header
        header = np.zeros((40, combined.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, "Original", (w // 2 - 30, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(header, "Overlay", (w + w // 2 - 30, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(header, "Labels", (2 * w + w // 2 - 25, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        final = np.vstack([header, combined])
        
        # Add legend
        final = self._add_legend(final, labeled_masks)
        
        # Save
        output_path = self.output_dir / f"frame_{self.frame_counter:06d}.jpg"
        cv2.imwrite(str(output_path), final, [cv2.IMWRITE_JPEG_QUALITY, 90])
    
    def _add_legend(self, image: np.ndarray, labeled_masks: list[dict]) -> np.ndarray:
        """Add class legend to bottom of image."""
        # Get unique classes in this frame
        unique_classes = set(m.get("label", "unknown") for m in labeled_masks)
        
        if not unique_classes:
            return image
        
        # Create legend bar
        legend_height = 30
        legend = np.zeros((legend_height, image.shape[1], 3), dtype=np.uint8)
        
        x_offset = 10
        for class_name in sorted(unique_classes):
            if class_name == "background":
                continue
            
            class_info = self.classes.get(class_name, {})
            color = class_info.get("color", [128, 128, 128])[::-1]
            
            # Draw color box
            cv2.rectangle(legend, (x_offset, 5), (x_offset + 20, 25), color, -1)
            cv2.rectangle(legend, (x_offset, 5), (x_offset + 20, 25), (255, 255, 255), 1)
            
            # Draw text
            cv2.putText(
                legend, class_name, (x_offset + 25, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
            
            x_offset += 25 + len(class_name) * 8 + 15
        
        return np.vstack([image, legend])
    
    def create_summary_grid(
        self,
        frame_paths: list[Path],
        all_labeled_masks: list[list[dict]],
        grid_size: tuple[int, int] = (4, 4),
        output_name: str = "summary_grid.jpg",
    ):
        """
        Create a grid summary of multiple frames.
        
        Useful for quick QA of bootstrap quality.
        """
        n_rows, n_cols = grid_size
        n_frames = min(len(frame_paths), n_rows * n_cols)
        
        # Sample frames evenly
        indices = np.linspace(0, len(frame_paths) - 1, n_frames, dtype=int)
        
        cell_size = (320, 240)  # Width, height per cell
        grid = np.zeros((cell_size[1] * n_rows, cell_size[0] * n_cols, 3), dtype=np.uint8)
        
        for i, idx in enumerate(indices):
            row = i // n_cols
            col = i % n_cols
            
            # Load and process frame
            frame = cv2.imread(str(frame_paths[idx]))
            if frame is None:
                continue
            
            # Apply mask overlay
            for mask_data in all_labeled_masks[idx]:
                mask = mask_data["segmentation"]
                label = mask_data.get("label", "unknown")
                class_info = self.classes.get(label, {})
                color = class_info.get("color", [128, 128, 128])[::-1]
                
                frame[mask] = frame[mask] * 0.5 + np.array(color) * 0.5
            
            # Resize
            frame_resized = cv2.resize(frame, cell_size)
            
            # Place in grid
            y1, y2 = row * cell_size[1], (row + 1) * cell_size[1]
            x1, x2 = col * cell_size[0], (col + 1) * cell_size[0]
            grid[y1:y2, x1:x2] = frame_resized
        
        # Save
        output_path = self.output_dir / output_name
        cv2.imwrite(str(output_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        
        return output_path
