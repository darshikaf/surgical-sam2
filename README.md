# Surgical SAM2

SAM2-based segmentation pipeline for surgical video analysis. Automatically segment and track anatomical structures in laparoscopic surgery footage.

## Features

- **Automatic Mask Generation**: Extract all segments from surgical frames using SAM2
- **Point-Prompted Segmentation**: Click to segment specific structures
- **Video Object Tracking**: Track detected objects across video frames
- **Export for Labelling**: COCO-format output for manual refinement with CVAT/Label Studio
- **Bootstrap Pipeline**: Heuristic + VLM-based automatic labeling

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended)
- [uv](https://github.com/astral-sh/uv) package manager
- ffmpeg (for video processing)

### Setup

```bash
# Clone this repository
git clone https://github.com/yourusername/surgical-sam2.git
cd surgical-sam2

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\activate  # Windows

uv pip install -e .

# Install SAM2 from source
git clone https://github.com/facebookresearch/sam2.git
cd sam2 && uv pip install -e . && cd ..

# Download SAM2 checkpoint
mkdir -p sam2/checkpoints
cd sam2/checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
cd ../..
```

### Optional: VLM Support

For automatic labeling with Vision-Language Models:

```bash
# Gemini (recommended - fast and cost-effective)
uv pip install -e ".[vlm]"
export GOOGLE_API_KEY="your-api-key"

# Or Claude
uv pip install -e ".[vlm-anthropic]"
export ANTHROPIC_API_KEY="your-api-key"

# Or GPT-4V
uv pip install -e ".[vlm-openai]"
export OPENAI_API_KEY="your-api-key"
```

## Quick Start

### 1. Extract Frames from Video

```bash
uv run python split_frames.py --input surgery.mov --output frames/
```

### 2. Automatic Mask Generation

Generate masks for a single frame:

```bash
uv run python auto_gen.py
# Edit the script to change input path, or modify for CLI usage
```

### 3. Point-Prompted Segmentation

Click on specific structures to segment:

```bash
uv run python prompted_gen.py
# Modify point_coords in script to target specific objects
```

### 4. Video Segmentation Pipeline

End-to-end video processing:

```bash
uv run python segment_video.py surgery.mov --output output/
```

Options:
- `--min-area 1000`: Minimum mask area to track
- `--points-per-side 16`: Grid density for mask generation
- `--fps 30`: Output video framerate
- `--no-video`: Save frames only, skip video creation

### 5. Export for Manual Labelling

Generate COCO-format annotations for labelling tools:

```bash
# Single video
uv run python export_for_labelling.py --videos surgery.mov --output labelling_export/

# Multiple videos with sampling
uv run python export_for_labelling.py \
    --videos video1.mov video2.mp4 video3.mov \
    --sample 60 \
    --output labelling_export/

# From existing frames
uv run python export_for_labelling.py --frames-dir frames/ --output labelling_export/
```

Output structure:
```
labelling_export/
├── images/                    # Frames to label
├── annotations/
│   ├── sam2_predictions.json  # COCO format (import to CVAT)
│   └── review_priority.csv    # Low confidence masks first
├── visualizations/            # Quick visual review
├── masks/                     # Individual mask PNGs
└── labelling_guide.md         # Import instructions
```

## Bootstrap Pipeline

Advanced pipeline combining SAM2 + heuristic labeling + VLM refinement:

```bash
cd bootstrap_pipeline

# Quick pilot test (60 frames)
uv run python pilot.py --frames ../frames --n 60 --output pilot_output/

# Skip VLM (free, heuristics only)
uv run python pilot.py --frames ../frames --n 60 --no-vlm --output pilot_output/
```

### Supported Classes

| Class | Description |
|-------|-------------|
| liver | Large brown/reddish organ |
| gallbladder | Small sac, greenish due to bile |
| fat | Yellow adipose tissue |
| vessel | Tubular structures (ducts, veins, arteries) |
| instrument | Surgical tools (graspers, hooks, scissors) |
| blood | Bright red fluid |
| other_tissue | Connective tissue, peritoneum |
| unknown | Unidentified structures |

## Scripts Reference

| Script | Purpose |
|--------|---------|
| `split_frames.py` | Extract frames from video |
| `auto_gen.py` | Automatic mask generation (single frame) |
| `prompted_gen.py` | Point-prompted segmentation |
| `video_tracking.py` | Track objects across frames |
| `segment_video.py` | Complete video segmentation pipeline |
| `export_for_labelling.py` | Export COCO format for labelling tools |
| `bootstrap_pipeline/pilot.py` | Bootstrap pipeline pilot test |

## Configuration

### SAM2 Parameters

Adjust in scripts or via CLI:

```python
# Mask generation
points_per_side = 32      # Grid density (higher = more masks)
pred_iou_thresh = 0.7     # IoU confidence threshold
stability_score_thresh = 0.85  # Mask stability threshold
min_mask_region_area = 500     # Minimum mask size in pixels
```

### Model Variants

SAM2 offers different model sizes:

| Model | Checkpoint | Config |
|-------|------------|--------|
| Large (recommended) | `sam2.1_hiera_large.pt` | `configs/sam2.1/sam2.1_hiera_l.yaml` |
| Base+ | `sam2.1_hiera_base_plus.pt` | `configs/sam2.1/sam2.1_hiera_b+.yaml` |
| Small | `sam2.1_hiera_small.pt` | `configs/sam2.1/sam2.1_hiera_s.yaml` |
| Tiny | `sam2.1_hiera_tiny.pt` | `configs/sam2.1/sam2.1_hiera_t.yaml` |

## Troubleshooting

### Hydra Config Error

If you see `MissingConfigException`, ensure you're passing the config file path, not the checkpoint:

```python
# Correct
build_sam2(config_file="configs/sam2.1/sam2.1_hiera_l.yaml", ckpt_path="sam2/checkpoints/sam2.1_hiera_large.pt")

# Wrong
build_sam2("sam2/checkpoints/sam2.1_hiera_large.pt")
```

### SAM2.1 vs SAM2 Mismatch

Use matching config for your checkpoint version:
- SAM2.1 checkpoint → `sam2.1_hiera_l.yaml`
- SAM2 checkpoint → `sam2_hiera_l.yaml`

### Video Predictor Frame Naming

SAM2 video predictor expects numeric filenames (`00000.jpg`). The scripts handle this automatically by creating temporary symlinks.

### CUDA Out of Memory

- Reduce `points_per_side` (e.g., 16 instead of 32)
- Use a smaller model variant
- Process fewer frames at once

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [SAM2](https://github.com/facebookresearch/sam2) by Meta AI
- [Gemini](https://ai.google.dev/) for VLM labeling
