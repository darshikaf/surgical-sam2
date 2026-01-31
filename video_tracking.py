import os
import numpy as np
import cv2
import torch
from tqdm import tqdm

from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

# Setup device
if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# Config
VIDEO_DIR = "frames"  # Directory with JPEG/PNG frames
OUTPUT_DIR = "output_tracking"
CHECKPOINT = "sam2/checkpoints/sam2.1_hiera_large.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Get frame list
frame_names = sorted([
    p for p in os.listdir(VIDEO_DIR)
    if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg", ".png"]
])
print(f"Found {len(frame_names)} frames")

# SAM2 video predictor expects filenames like "00000.jpg" (just numbers)
# Create symlinks with expected naming if needed
import re
import tempfile
import shutil

def needs_renaming(names):
    """Check if files need renaming for SAM2 compatibility"""
    for name in names:
        stem = os.path.splitext(name)[0]
        if not stem.isdigit():
            return True
    return False

if needs_renaming(frame_names):
    print("Creating temporary directory with SAM2-compatible frame names...")
    TEMP_VIDEO_DIR = tempfile.mkdtemp(prefix="sam2_frames_")

    for i, name in enumerate(frame_names):
        src = os.path.join(VIDEO_DIR, name)
        ext = os.path.splitext(name)[1]
        dst = os.path.join(TEMP_VIDEO_DIR, f"{i:05d}{ext}")
        os.symlink(os.path.abspath(src), dst)

    VIDEO_DIR_FOR_SAM2 = TEMP_VIDEO_DIR
    print(f"  Created {len(frame_names)} symlinks in {TEMP_VIDEO_DIR}")
else:
    VIDEO_DIR_FOR_SAM2 = VIDEO_DIR
    TEMP_VIDEO_DIR = None

# Step 1: Auto-generate masks on first frame
print("\n=== Step 1: Auto-generating masks on first frame ===")
sam2_model = build_sam2(CONFIG, CHECKPOINT, device=device)
mask_generator = SAM2AutomaticMaskGenerator(
    sam2_model,
    points_per_side=16,         # Fewer points for faster generation
    pred_iou_thresh=0.7,
    stability_score_thresh=0.85,
)

first_frame = cv2.imread(os.path.join(VIDEO_DIR, frame_names[0]))
first_frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
auto_masks = mask_generator.generate(first_frame_rgb)

print(f"Generated {len(auto_masks)} masks")
for i, mask in enumerate(auto_masks[:10]):
    print(f"  Mask {i}: area={mask['area']}, score={mask['predicted_iou']:.3f}")

# Filter to keep only significant masks (adjust min_area as needed)
MIN_AREA = 1000
filtered_masks = [m for m in auto_masks if m['area'] >= MIN_AREA]
print(f"Keeping {len(filtered_masks)} masks with area >= {MIN_AREA}")

if len(filtered_masks) == 0:
    print("No masks found! Try lowering thresholds.")
    exit(1)

# Free memory from mask generator
del sam2_model, mask_generator
torch.cuda.empty_cache()

# Step 2: Initialize video predictor
print("\n=== Step 2: Initializing video predictor ===")
predictor = build_sam2_video_predictor(CONFIG, CHECKPOINT, device=device)
inference_state = predictor.init_state(video_path=VIDEO_DIR_FOR_SAM2)

# Step 3: Add auto-generated masks as prompts
print("\n=== Step 3: Adding masks as tracking prompts ===")
for obj_id, mask_data in enumerate(filtered_masks):
    mask = mask_data['segmentation']  # Boolean 2D array
    predictor.add_new_mask(
        inference_state=inference_state,
        frame_idx=0,
        obj_id=obj_id,
        mask=mask,
    )
    print(f"  Added object {obj_id} (area={mask_data['area']})")

# Step 4: Propagate through video
print("\n=== Step 4: Propagating masks through video ===")
video_segments = {}
for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
    video_segments[out_frame_idx] = {
        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
        for i, out_obj_id in enumerate(out_obj_ids)
    }

# Step 5: Save visualization
print("\n=== Step 5: Saving visualization ===")

# Generate distinct colors for each object
np.random.seed(42)
colors = {obj_id: np.random.randint(50, 255, 3).tolist()
          for obj_id in range(len(filtered_masks))}

for frame_idx in tqdm(range(len(frame_names)), desc="Saving frames"):
    frame = cv2.imread(os.path.join(VIDEO_DIR, frame_names[frame_idx]))
    overlay = frame.copy()

    if frame_idx in video_segments:
        for obj_id, mask in video_segments[frame_idx].items():
            mask_2d = mask.squeeze()  # Remove extra dimensions
            color = colors.get(obj_id, [0, 255, 0])
            overlay[mask_2d] = (np.array(color) * 0.5 + overlay[mask_2d] * 0.5).astype(np.uint8)

    output_path = os.path.join(OUTPUT_DIR, f"frame_{frame_idx:04d}.jpg")
    cv2.imwrite(output_path, overlay)

print(f"\nDone! Saved {len(frame_names)} frames to {OUTPUT_DIR}/")
print(f"Tracked {len(filtered_masks)} objects across {len(frame_names)} frames")

# Cleanup temporary directory
if TEMP_VIDEO_DIR is not None:
    shutil.rmtree(TEMP_VIDEO_DIR)
    print(f"Cleaned up temporary directory")
