"""
VLM Labeler
===========

Label masks using Vision-Language Models (Claude, GPT-4V, etc.).
More accurate than heuristics, but slower and costs money.
"""

import base64
import io
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


class VLMLabeler:
    """
    Label masks using a Vision-Language Model.
    
    Sends cropped, highlighted mask regions to the VLM for classification.
    
    Args:
        classes: List of class definitions
        config: VLM configuration
    """
    
    def __init__(self, classes: list[dict], config: dict):
        self.classes = classes
        self.class_names = [c["name"] for c in classes if c["name"] not in ("background", "unknown")]
        self.config = config
        
        self.provider = config.get("provider", "anthropic")
        self.model = config.get("model", "claude-sonnet-4-20250514")
        self.max_retries = config.get("max_retries", 3)
        
        # Initialize client
        self.client = self._init_client()
        
        # Build prompt template
        self.prompt_template = self._build_prompt()
    
    def _init_client(self):
        """Initialize API client based on provider."""
        if self.provider == "anthropic":
            try:
                import anthropic
                return anthropic.Anthropic()
            except ImportError:
                raise ImportError("Install anthropic: pip install anthropic")

        elif self.provider == "openai":
            try:
                import openai
                return openai.OpenAI()
            except ImportError:
                raise ImportError("Install openai: pip install openai")

        elif self.provider == "gemini":
            try:
                import google.generativeai as genai
                api_key = os.environ.get("GOOGLE_API_KEY")
                if not api_key:
                    raise ValueError("GOOGLE_API_KEY environment variable not set")
                genai.configure(api_key=api_key)
                return genai.GenerativeModel(self.model)
            except ImportError:
                raise ImportError("Install google-generativeai: pip install google-generativeai")

        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def _build_prompt(self) -> str:
        """Build the classification prompt."""
        class_list = "\n".join(f"- {name}" for name in self.class_names)
        
        return f"""You are an expert surgical assistant analyzing laparoscopic cholecystectomy (gallbladder removal) surgery footage.

The image shows a frame from the surgery with ONE region highlighted by a semi-transparent green overlay. Your task is to identify what anatomical structure or object is in the highlighted region.

CLASSES (choose exactly one):
{class_list}

IDENTIFICATION GUIDE:
- liver: Large, brown/reddish organ, usually the biggest structure visible, smooth surface
- gallbladder: Small sac-like structure, may appear greenish/dark due to bile, attached to liver
- fat: Yellow adipose tissue, often surrounds organs
- vessel: Thin tubular structures - includes cystic duct (connects gallbladder), hepatic vein, arteries
- instrument: Surgical tools - graspers, hooks, scissors - metallic, elongated, often shiny
- blood: Bright red fluid or pooling
- other_tissue: Connective tissue, abdominal wall, peritoneum, or tissue that doesn't fit above categories

Respond with ONLY a JSON object in this exact format:
{{"label": "<class_name>", "confidence": <0.0-1.0>, "reasoning": "<brief explanation>"}}

Be conservative with confidence scores:
- 0.9+: Absolutely certain
- 0.7-0.9: Confident
- 0.5-0.7: Likely but uncertain
- <0.5: Guessing"""
    
    def label_batch(
        self,
        frame_path: Path,
        masks: list[dict],
    ) -> list[dict]:
        """
        Label multiple masks from the same frame.
        
        Args:
            frame_path: Path to source frame
            masks: List of mask dictionaries
            
        Returns:
            List of result dicts with 'label', 'confidence', 'reasoning'
        """
        # Load frame once
        frame = cv2.imread(str(frame_path))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = []
        
        # Process each mask
        for mask_data in masks:
            result = self._label_single_mask(frame_rgb, mask_data)
            results.append(result)
        
        return results
    
    def _label_single_mask(
        self,
        frame_rgb: np.ndarray,
        mask_data: dict,
    ) -> dict:
        """Label a single mask."""
        mask = mask_data["segmentation"]
        bbox = mask_data["bbox"]
        
        # Create visualization with highlighted mask
        vis_image = self._create_mask_visualization(frame_rgb, mask, bbox)
        
        # Convert to base64
        image_b64 = self._image_to_base64(vis_image)
        
        # Call VLM
        for attempt in range(self.max_retries):
            try:
                response = self._call_vlm(image_b64)
                result = self._parse_response(response)
                
                # Validate label
                if result["label"] not in self.class_names:
                    result["label"] = "unknown"
                    result["confidence"] = 0.3
                
                return result
                
            except Exception as e:
                if attempt == self.max_retries - 1:
                    print(f"VLM labeling failed after {self.max_retries} attempts: {e}")
                    return {
                        "label": mask_data.get("heuristic_label", "unknown"),
                        "confidence": mask_data.get("heuristic_confidence", 0.3),
                        "reasoning": f"VLM failed: {str(e)}",
                    }
    
    def _create_mask_visualization(
        self,
        frame_rgb: np.ndarray,
        mask: np.ndarray,
        bbox: list,
    ) -> np.ndarray:
        """
        Create visualization with mask highlighted.
        
        Crops to region around mask with context, and applies green overlay.
        """
        h, w = frame_rgb.shape[:2]
        x, y, bw, bh = map(int, bbox)
        
        # Add padding around bbox for context
        padding = max(bw, bh) // 2
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w, x + bw + padding)
        y2 = min(h, y + bh + padding)
        
        # Crop region
        crop = frame_rgb[y1:y2, x1:x2].copy()
        mask_crop = mask[y1:y2, x1:x2]
        
        # Apply green overlay on mask
        overlay = crop.copy()
        overlay[mask_crop] = overlay[mask_crop] * 0.5 + np.array([0, 255, 0]) * 0.5
        
        # Add border around mask
        contours, _ = cv2.findContours(
            mask_crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
        
        # Resize if too large (for API efficiency)
        max_dim = 768
        oh, ow = overlay.shape[:2]
        if max(oh, ow) > max_dim:
            scale = max_dim / max(oh, ow)
            overlay = cv2.resize(overlay, (int(ow * scale), int(oh * scale)))
        
        return overlay
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert numpy image to base64 string."""
        pil_image = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
    
    def _call_vlm(self, image_b64: str) -> str:
        """Call the VLM API."""
        if self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=200,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": image_b64,
                                },
                            },
                            {
                                "type": "text",
                                "text": self.prompt_template,
                            },
                        ],
                    }
                ],
            )
            return response.content[0].text

        elif self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                max_tokens=200,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_b64}",
                                },
                            },
                            {
                                "type": "text",
                                "text": self.prompt_template,
                            },
                        ],
                    }
                ],
            )
            return response.choices[0].message.content

        elif self.provider == "gemini":
            # Decode base64 to PIL Image for Gemini
            image_bytes = base64.b64decode(image_b64)
            pil_image = Image.open(io.BytesIO(image_bytes))

            response = self.client.generate_content(
                [pil_image, self.prompt_template],
                generation_config={"max_output_tokens": 200},
            )
            return response.text
    
    def _parse_response(self, response: str) -> dict:
        """Parse VLM response JSON."""
        import json
        
        # Clean response (remove markdown code blocks if present)
        response = response.strip()
        if response.startswith("```"):
            response = response.split("```")[1]
            if response.startswith("json"):
                response = response[4:]
        response = response.strip()
        
        try:
            result = json.loads(response)
            return {
                "label": result.get("label", "unknown"),
                "confidence": float(result.get("confidence", 0.5)),
                "reasoning": result.get("reasoning", ""),
            }
        except json.JSONDecodeError:
            # Try to extract label from text
            for class_name in self.class_names:
                if class_name.lower() in response.lower():
                    return {
                        "label": class_name,
                        "confidence": 0.5,
                        "reasoning": f"Extracted from: {response[:100]}",
                    }
            
            return {
                "label": "unknown",
                "confidence": 0.3,
                "reasoning": f"Failed to parse: {response[:100]}",
            }
