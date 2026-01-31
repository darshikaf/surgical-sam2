"""
Bootstrapping Pipeline for Laparoscopic Segmentation
=====================================================

Generates labeled training data from unlabeled frames using SAM2 + heuristics + VLM.

Usage:
    # Full pipeline
    python -m bootstrap.run --config configs/config.yaml
    
    # Pilot on small subset first
    python -m bootstrap.run --config configs/config.yaml --pilot 50
    
    # Skip VLM (heuristics only)
    python -m bootstrap.run --config configs/config.yaml --no-vlm
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf
from rich import print as rprint
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from bootstrap.sam2_extractor import SAM2MaskExtractor
from bootstrap.heuristic_labeler import HeuristicLabeler
from bootstrap.vlm_labeler import VLMLabeler
from bootstrap.coco_builder import COCODatasetBuilder
from bootstrap.visualizer import BootstrapVisualizer


def load_config(config_path: str) -> dict:
    """Load and validate configuration."""
    config = OmegaConf.load(config_path)
    return OmegaConf.to_container(config, resolve=True)


def discover_frames(frames_dir: Path) -> list[Path]:
    """Find all image frames in directory."""
    extensions = {".png", ".jpg", ".jpeg"}
    frames = []
    
    for ext in extensions:
        frames.extend(frames_dir.glob(f"*{ext}"))
        frames.extend(frames_dir.glob(f"**/*{ext}"))
    
    return sorted(set(frames))


def run_pipeline(config: dict, pilot_frames: int = None, use_vlm: bool = True):
    """
    Main bootstrapping pipeline.
    
    Steps:
    1. Extract SAM2 masks from all frames
    2. Apply heuristic labeling (fast, free)
    3. Apply VLM labeling for uncertain masks (slower, costs money)
    4. Build COCO dataset
    5. Generate visualizations and statistics
    """
    
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Discover frames
    frames_dir = Path(config["paths"]["frames_dir"])
    all_frames = discover_frames(frames_dir)
    
    if pilot_frames:
        all_frames = all_frames[:pilot_frames]
        rprint(f"[yellow]Pilot mode: processing {pilot_frames} frames[/]")
    
    rprint(f"[bold blue]Found {len(all_frames)} frames to process[/]")
    
    # Initialize components
    rprint("\n[bold]Initializing pipeline components...[/]")
    
    sam2_extractor = SAM2MaskExtractor(
        checkpoint_path=config["paths"]["sam2_checkpoint"],
        config=config["sam2"],
    )
    
    heuristic_labeler = HeuristicLabeler(
        classes=config["classes"],
        config=config["labeling"]["heuristics"],
    )
    
    vlm_labeler = None
    if use_vlm and config["labeling"]["vlm"]["enabled"]:
        vlm_labeler = VLMLabeler(
            classes=config["classes"],
            config=config["labeling"]["vlm"],
        )
    
    coco_builder = COCODatasetBuilder(
        classes=config["classes"],
        output_dir=output_dir,
    )
    
    visualizer = BootstrapVisualizer(
        classes=config["classes"],
        output_dir=output_dir / "visualizations",
    )
    
    # Statistics tracking
    stats = {
        "total_frames": len(all_frames),
        "total_masks": 0,
        "labels_by_method": {"heuristic": 0, "vlm": 0, "unknown": 0},
        "labels_by_class": {c["name"]: 0 for c in config["classes"]},
        "confidence_distribution": {"high": 0, "medium": 0, "low": 0},
    }
    
    # Process frames
    rprint("\n[bold]Processing frames...[/]")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
    ) as progress:
        
        task = progress.add_task("Extracting masks & labeling...", total=len(all_frames))
        
        for frame_path in all_frames:
            # Step 1: Extract SAM2 masks
            masks_data = sam2_extractor.extract_masks(frame_path)
            stats["total_masks"] += len(masks_data)
            
            # Step 2: Label each mask
            labeled_masks = []
            uncertain_masks = []
            
            for mask_data in masks_data:
                # Try heuristics first
                label, confidence, method = heuristic_labeler.label(
                    mask=mask_data["segmentation"],
                    frame_path=frame_path,
                    mask_features=mask_data,
                )
                
                if confidence >= config["labeling"]["confidence"]["high"]:
                    # High confidence heuristic label
                    mask_data["label"] = label
                    mask_data["confidence"] = confidence
                    mask_data["method"] = "heuristic"
                    labeled_masks.append(mask_data)
                    stats["labels_by_method"]["heuristic"] += 1
                else:
                    # Queue for VLM
                    mask_data["heuristic_label"] = label
                    mask_data["heuristic_confidence"] = confidence
                    uncertain_masks.append(mask_data)
            
            # Step 3: VLM labeling for uncertain masks
            if vlm_labeler and uncertain_masks:
                vlm_results = vlm_labeler.label_batch(
                    frame_path=frame_path,
                    masks=uncertain_masks,
                )
                
                for mask_data, vlm_result in zip(uncertain_masks, vlm_results):
                    mask_data["label"] = vlm_result["label"]
                    mask_data["confidence"] = vlm_result["confidence"]
                    mask_data["method"] = "vlm"
                    mask_data["vlm_reasoning"] = vlm_result.get("reasoning", "")
                    labeled_masks.append(mask_data)
                    stats["labels_by_method"]["vlm"] += 1
            else:
                # No VLM, mark uncertain as unknown
                for mask_data in uncertain_masks:
                    mask_data["label"] = "unknown"
                    mask_data["confidence"] = mask_data["heuristic_confidence"]
                    mask_data["method"] = "heuristic_uncertain"
                    labeled_masks.append(mask_data)
                    stats["labels_by_method"]["unknown"] += 1
            
            # Update class statistics
            for mask_data in labeled_masks:
                label = mask_data["label"]
                conf = mask_data["confidence"]
                
                stats["labels_by_class"][label] = stats["labels_by_class"].get(label, 0) + 1
                
                if conf >= config["labeling"]["confidence"]["high"]:
                    stats["confidence_distribution"]["high"] += 1
                elif conf >= config["labeling"]["confidence"]["medium"]:
                    stats["confidence_distribution"]["medium"] += 1
                else:
                    stats["confidence_distribution"]["low"] += 1
            
            # Step 4: Add to COCO dataset
            coco_builder.add_frame(frame_path, labeled_masks)
            
            # Step 5: Save visualization (sample)
            if config["processing"]["save_visualizations"]:
                visualizer.save_frame_visualization(frame_path, labeled_masks)
            
            progress.update(task, advance=1)
    
    # Finalize and save
    rprint("\n[bold]Finalizing dataset...[/]")
    
    # Split and save COCO annotations
    coco_builder.finalize(
        train_ratio=config["split"]["train"],
        val_ratio=config["split"]["val"],
        test_ratio=config["split"]["test"],
        seed=config["split"]["seed"],
    )
    
    # Save statistics
    stats["timestamp"] = datetime.now().isoformat()
    stats["config"] = config
    
    with open(output_dir / "bootstrap_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    # Print summary
    print_summary(stats, config)
    
    return stats


def print_summary(stats: dict, config: dict):
    """Print pipeline summary."""
    
    rprint("\n" + "=" * 60)
    rprint("[bold green]Bootstrapping Complete![/]")
    rprint("=" * 60)
    
    # Overview table
    overview = Table(title="Overview")
    overview.add_column("Metric", style="cyan")
    overview.add_column("Value", justify="right")
    
    overview.add_row("Total Frames", str(stats["total_frames"]))
    overview.add_row("Total Masks", str(stats["total_masks"]))
    overview.add_row("Avg Masks/Frame", f"{stats['total_masks']/stats['total_frames']:.1f}")
    
    rprint(overview)
    
    # Labeling method table
    method_table = Table(title="Labels by Method")
    method_table.add_column("Method", style="cyan")
    method_table.add_column("Count", justify="right")
    method_table.add_column("Percentage", justify="right")
    
    total = sum(stats["labels_by_method"].values())
    for method, count in stats["labels_by_method"].items():
        pct = count / total * 100 if total > 0 else 0
        method_table.add_row(method, str(count), f"{pct:.1f}%")
    
    rprint(method_table)
    
    # Class distribution table
    class_table = Table(title="Labels by Class")
    class_table.add_column("Class", style="cyan")
    class_table.add_column("Count", justify="right")
    class_table.add_column("Percentage", justify="right")
    
    for class_name, count in sorted(stats["labels_by_class"].items(), key=lambda x: -x[1]):
        if count > 0:
            pct = count / total * 100 if total > 0 else 0
            class_table.add_row(class_name, str(count), f"{pct:.1f}%")
    
    rprint(class_table)
    
    # Confidence distribution
    conf_table = Table(title="Confidence Distribution")
    conf_table.add_column("Level", style="cyan")
    conf_table.add_column("Count", justify="right")
    conf_table.add_column("Percentage", justify="right")
    
    for level, count in stats["confidence_distribution"].items():
        pct = count / total * 100 if total > 0 else 0
        conf_table.add_row(level, str(count), f"{pct:.1f}%")
    
    rprint(conf_table)
    
    # Output paths
    rprint(f"\n[bold]Output saved to:[/] {config['paths']['output_dir']}")
    rprint("  ├── annotations/")
    rprint("  │   ├── train.json")
    rprint("  │   ├── val.json")
    rprint("  │   └── test.json")
    rprint("  ├── visualizations/")
    rprint("  └── bootstrap_stats.json")


def main():
    parser = argparse.ArgumentParser(description="Bootstrap labeling pipeline")
    parser.add_argument("--config", "-c", default="configs/config.yaml", help="Config file")
    parser.add_argument("--pilot", "-p", type=int, default=None, help="Pilot on N frames")
    parser.add_argument("--no-vlm", action="store_true", help="Skip VLM labeling")
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    run_pipeline(config, pilot_frames=args.pilot, use_vlm=not args.no_vlm)


if __name__ == "__main__":
    main()
