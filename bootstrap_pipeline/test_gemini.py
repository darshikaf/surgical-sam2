#!/usr/bin/env python3
"""Quick test for Gemini VLM on a single image."""

import argparse
import os

import google.generativeai as genai
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Test Gemini VLM on an image")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--prompt", "-p", default="What do you see in this image?", help="Prompt to send")
    parser.add_argument("--model", "-m", default="gemini-2.0-flash-exp", help="Model name")
    args = parser.parse_args()

    # Check API key
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY environment variable not set")
        print("Run: export GOOGLE_API_KEY='your-key'")
        return 1

    # Configure
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(args.model)

    # Load image
    print(f"Loading: {args.image}")
    image = Image.open(args.image)

    # Send request
    print(f"Model: {args.model}")
    print(f"Prompt: {args.prompt}")
    print("-" * 40)

    response = model.generate_content([image, args.prompt])
    print(response.text)


if __name__ == "__main__":
    exit(main() or 0)
