"""
Bootstrap Pipeline for Laparoscopic Segmentation
=================================================

Generate labeled training data from unlabeled frames using SAM2 + heuristics + VLM.
"""

from bootstrap.sam2_extractor import SAM2MaskExtractor
from bootstrap.heuristic_labeler import HeuristicLabeler
from bootstrap.vlm_labeler import VLMLabeler
from bootstrap.coco_builder import COCODatasetBuilder
from bootstrap.visualizer import BootstrapVisualizer

__all__ = [
    "SAM2MaskExtractor",
    "HeuristicLabeler", 
    "VLMLabeler",
    "COCODatasetBuilder",
    "BootstrapVisualizer",
]
