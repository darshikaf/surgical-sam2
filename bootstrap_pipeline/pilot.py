#!/usr/bin/env python
"""
Pilot Script
============

Quick validation of the bootstrap pipeline on a small subset.
Run this first before processing all frames.

Usage:
    python pilot.py --frames data/your_frames --n 50
    python pilot.py --frames data/your_frames --n 50 --no-vlm  # Skip VLM (free)
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from rich import print as rprint
from rich.table import Table


def run_pilot(frames_dir: str, n_frames: int, use_vlm: bool, output_dir: str):
    """Run pilot validation."""
    
    frames_dir = Path(frames_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find frames
    frames = sorted(frames_dir.glob("*.png")) + sorted(frames_dir.glob("*.jpg"))
    
    if not frames:
        rprint(f"[red]No frames found in {frames_dir}[/]")
        return
    
    # Sample frames
    if len(frames) > n_frames:
        indices = np.linspace(0, len(frames) - 1, n_frames, dtype=int)
        frames = [frames[i] for i in indices]
    
    rprint(f"[bold]Running pilot on {len(frames)} frames[/]")
    
    # Import components
    rprint("\n[cyan]Loading SAM2...[/]")
    from bootstrap.sam2_extractor import SAM2MaskExtractor
    from bootstrap.heuristic_labeler import HeuristicLabeler
    
    # Minimal config
    sam2_config = {
        "points_per_side": 32,
        "pred_iou_thresh": 0.7,
        "stability_score_thresh": 0.85,
        "min_mask_region_area": 500,
    }
    
    classes = [
        {"id": 0, "name": "background", "color": [0, 0, 0]},
        {"id": 1, "name": "liver", "color": [139, 69, 19]},
        {"id": 2, "name": "gallbladder", "color": [0, 128, 0]},
        {"id": 3, "name": "fat", "color": [255, 255, 0]},
        {"id": 4, "name": "vessel", "color": [0, 255, 255]},
        {"id": 5, "name": "instrument", "color": [0, 255, 0]},
        {"id": 6, "name": "blood", "color": [255, 0, 0]},
        {"id": 7, "name": "other_tissue", "color": [128, 128, 128]},
        {"id": 8, "name": "unknown", "color": [255, 0, 255]},
    ]
    
    heuristic_config = {
        "confidence_threshold": 0.75,
        "liver_min_area": 0.15,
        "gallbladder_max_area": 0.12,
        "vessel_max_area": 0.05,
        "liver_hue_range": [0, 25],
        "fat_hue_range": [20, 45],
        "fat_saturation_min": 0.3,
        "blood_hue_range": [0, 10],
        "blood_saturation_min": 0.5,
        "instrument_saturation_max": 0.2,
        "instrument_brightness_min": 0.4,
        "instrument_elongation_min": 2.5,
    }
    
    # Initialize
    try:
        sam2_extractor = SAM2MaskExtractor(
            checkpoint_path="../sam2/checkpoints/sam2.1_hiera_large.pt",
            config=sam2_config,
            model_config="configs/sam2.1/sam2.1_hiera_l.yaml",
        )
    except Exception as e:
        rprint(f"[red]Failed to load SAM2: {e}[/]")
        rprint("[yellow]Make sure SAM2 checkpoint is at ../sam2/checkpoints/sam2.1_hiera_large.pt[/]")
        return
    
    heuristic_labeler = HeuristicLabeler(classes=classes, config=heuristic_config)
    
    vlm_labeler = None
    if use_vlm:
        try:
            from bootstrap.vlm_labeler import VLMLabeler
            vlm_labeler = VLMLabeler(
                classes=classes,
                config={"provider": "gemini", "model": "gemini-2.0-flash-exp", "max_retries": 2},
            )
            rprint("[green]VLM labeler initialized[/]")
        except Exception as e:
            rprint(f"[yellow]VLM not available: {e}[/]")
            use_vlm = False
    
    # Process frames
    stats = {
        "total_masks": 0,
        "heuristic_high_conf": 0,
        "heuristic_low_conf": 0,
        "vlm_labeled": 0,
        "labels": {},
    }
    
    all_results = []
    
    rprint("\n[cyan]Processing frames...[/]")
    for i, frame_path in enumerate(frames):
        rprint(f"  [{i+1}/{len(frames)}] {frame_path.name}")
        
        # Extract masks
        masks = sam2_extractor.extract_masks(frame_path)
        stats["total_masks"] += len(masks)
        
        frame_results = []
        uncertain_masks = []
        
        # Heuristic labeling
        for mask_data in masks:
            label, conf, method = heuristic_labeler.label(
                mask=mask_data["segmentation"],
                frame_path=frame_path,
                mask_features=mask_data,
            )
            
            if conf >= 0.75:
                mask_data["label"] = label
                mask_data["confidence"] = conf
                mask_data["method"] = "heuristic"
                frame_results.append(mask_data)
                stats["heuristic_high_conf"] += 1
            else:
                mask_data["heuristic_label"] = label
                mask_data["heuristic_confidence"] = conf
                uncertain_masks.append(mask_data)
                stats["heuristic_low_conf"] += 1
        
        # VLM labeling for uncertain
        if vlm_labeler and uncertain_masks:
            vlm_results = vlm_labeler.label_batch(frame_path, uncertain_masks[:5])  # Limit API calls
            for mask_data, vlm_result in zip(uncertain_masks[:5], vlm_results):
                mask_data["label"] = vlm_result["label"]
                mask_data["confidence"] = vlm_result["confidence"]
                mask_data["method"] = "vlm"
                frame_results.append(mask_data)
                stats["vlm_labeled"] += 1
            
            # Rest stay as heuristic uncertain
            for mask_data in uncertain_masks[5:]:
                mask_data["label"] = mask_data["heuristic_label"]
                mask_data["confidence"] = mask_data["heuristic_confidence"]
                mask_data["method"] = "heuristic_uncertain"
                frame_results.append(mask_data)
        else:
            for mask_data in uncertain_masks:
                mask_data["label"] = mask_data["heuristic_label"]
                mask_data["confidence"] = mask_data["heuristic_confidence"]
                mask_data["method"] = "heuristic_uncertain"
                frame_results.append(mask_data)
        
        # Count labels
        for r in frame_results:
            label = r["label"]
            stats["labels"][label] = stats["labels"].get(label, 0) + 1
        
        all_results.append((frame_path, frame_results))
        
        # Save visualization
        save_pilot_visualization(
            frame_path, frame_results, classes, output_dir / f"pilot_{i:03d}.jpg"
        )
    
    # Print summary
    rprint("\n" + "=" * 50)
    rprint("[bold green]Pilot Results[/]")
    rprint("=" * 50)
    
    table = Table(title="Statistics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    
    table.add_row("Frames processed", str(len(frames)))
    table.add_row("Total masks", str(stats["total_masks"]))
    table.add_row("Avg masks/frame", f"{stats['total_masks']/len(frames):.1f}")
    table.add_row("Heuristic (high conf)", str(stats["heuristic_high_conf"]))
    table.add_row("Heuristic (low conf)", str(stats["heuristic_low_conf"]))
    if use_vlm:
        table.add_row("VLM labeled", str(stats["vlm_labeled"]))
    
    rprint(table)
    
    # Label distribution
    label_table = Table(title="Label Distribution")
    label_table.add_column("Label", style="cyan")
    label_table.add_column("Count", justify="right")
    label_table.add_column("%", justify="right")
    
    total = sum(stats["labels"].values())
    for label, count in sorted(stats["labels"].items(), key=lambda x: -x[1]):
        pct = count / total * 100 if total > 0 else 0
        label_table.add_row(label, str(count), f"{pct:.1f}%")
    
    rprint(label_table)
    
    rprint(f"\n[bold]Visualizations saved to:[/] {output_dir}")
    rprint("\n[yellow]Review the visualizations to assess bootstrap quality.[/]")
    
    # Save stats
    with open(output_dir / "pilot_stats.json", "w") as f:
        json.dump(stats, f, indent=2)


def save_pilot_visualization(frame_path, results, classes, output_path):
    """Save simple visualization."""
    frame = cv2.imread(str(frame_path))
    if frame is None:
        return
    
    class_colors = {c["name"]: c["color"][::-1] for c in classes}
    
    for r in results:
        mask = r["segmentation"]
        label = r["label"]
        conf = r["confidence"]
        method = r["method"]
        
        color = class_colors.get(label, [128, 128, 128])
        
        # Overlay
        frame[mask] = frame[mask] * 0.5 + np.array(color) * 0.5
        
        # Contour
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, color, 2)
        
        # Label
        if contours:
            M = cv2.moments(contours[0])
            if M["m00"] > 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                method_char = "H" if "heuristic" in method else "V"
                text = f"{label[:6]} {conf:.0%} [{method_char}]"
                cv2.putText(frame, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    cv2.imwrite(str(output_path), frame)


def main():
    parser = argparse.ArgumentParser(description="Pilot bootstrap validation")
    parser.add_argument("--frames", "-f", required=True, help="Frames directory")
    parser.add_argument("--n", type=int, default=50, help="Number of frames to process")
    parser.add_argument("--no-vlm", action="store_true", help="Skip VLM labeling")
    parser.add_argument("--output", "-o", default="pilot_output", help="Output directory")
    
    args = parser.parse_args()
    run_pilot(args.frames, args.n, not args.no_vlm, args.output)


if __name__ == "__main__":
    main()
