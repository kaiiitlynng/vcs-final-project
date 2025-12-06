#!/usr/bin/env python3
"""Debug VeCLIP with batch processing."""

import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import sys
from pathlib import Path
import torch
import numpy as np
from transformers import CLIPModel, T5Tokenizer
import torch.nn.functional as F

# Add ml-veclip to path
ml_veclip_path = Path(__file__).parent.parent / "ml-veclip"
sys.path.insert(0, str(ml_veclip_path))

from clip_processor import image_preprocess
from data_utils import prepare_coco_dataset

# This mimics the VeCLIPProcessor from benchmark_main.py
class VeCLIPProcessor:
    def __init__(self, tokenizer, crop_size=224):
        self.tokenizer = tokenizer
        self.crop_size = crop_size

    def __call__(self, images, text, return_tensors="pt", padding=True, truncation=True, **kwargs):
        from clip_processor import image_preprocess

        # Handle single image vs list
        if not isinstance(images, list):
            images = [images]

        # Convert PIL Images to numpy arrays
        image_arrays = []
        for img in images:
            from PIL import Image
            if isinstance(img, Image.Image):
                img = np.asarray(img)
            image_arrays.append(img)

        # Process images
        pixel_values = image_preprocess(image_arrays, crop_size=self.crop_size, resize_only=False)

        # Ensure exact dimensions
        if len(pixel_values.shape) == 4:
            if not pixel_values.is_contiguous():
                pixel_values = pixel_values.contiguous()
            pixel_values = F.interpolate(
                pixel_values,
                size=(self.crop_size, self.crop_size),
                mode='bilinear',
                align_corners=False
            )

        # Process text
        if isinstance(text, str):
            text = [text]

        text_inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=padding,
            truncation=truncation
        )

        # Combine into format expected by CLIPModel
        return {
            'pixel_values': pixel_values,
            **text_inputs
        }

# Load COCO data
print("Loading COCO dataset...")
coco_data = prepare_coco_dataset(num_samples=10, split='train')

# Load model
print("\nLoading VeCLIP model...")
model_path = str(Path(__file__).parent.parent / "ml-veclip/checkpoints/veclip_b16_100m")
tokenizer = T5Tokenizer.from_pretrained("t5-base")
model = CLIPModel.from_pretrained(model_path)
processor = VeCLIPProcessor(tokenizer, crop_size=224)
print("Model loaded")

# Test with single sample (like latency benchmark)
print(f"\n{'='*60}")
print("Test 1: Single sample (batch_size=1)")
print(f"{'='*60}")
sample = coco_data[0]
print(f"Image size: {sample['image'].size}")
print(f"Text: '{sample['text']}'")

try:
    inputs = processor(
        images=sample['image'],
        text=sample['text'],
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    print(f"\nInputs prepared:")
    for k, v in inputs.items():
        print(f"  {k}: {v.shape}")

    with torch.no_grad():
        outputs = model(**inputs)
    print(f"✓ Single sample test PASSED")
except Exception as e:
    print(f"✗ Single sample test FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test with batch (like throughput benchmark)
print(f"\n{'='*60}")
print("Test 2: Batch processing (batch_size=8)")
print(f"{'='*60}")
batch_images = [coco_data[i]['image'] for i in range(8)]
batch_texts = [coco_data[i]['text'] for i in range(8)]

print(f"Batch size: {len(batch_images)}")
for i, (img, txt) in enumerate(zip(batch_images[:3], batch_texts[:3])):
    print(f"  Sample {i}: {img.size} - '{txt}'")

try:
    inputs = processor(
        images=batch_images,
        text=batch_texts,
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    print(f"\nInputs prepared:")
    for k, v in inputs.items():
        print(f"  {k}: {v.shape}")

    with torch.no_grad():
        outputs = model(**inputs)
    print(f"✓ Batch test PASSED")
    print(f"  Logits per image shape: {outputs.logits_per_image.shape}")
except Exception as e:
    print(f"✗ Batch test FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test with MPS device
print(f"\n{'='*60}")
print("Test 3: MPS device (single sample)")
print(f"{'='*60}")
if torch.backends.mps.is_available():
    device = 'mps'
    model_mps = model.to(device)
    sample = coco_data[0]

    try:
        inputs = processor(
            images=sample['image'],
            text=sample['text'],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        print(f"Inputs on {device}:")
        for k, v in inputs.items():
            print(f"  {k}: {v.shape} on {v.device}")

        with torch.no_grad():
            outputs = model_mps(**inputs)
        print(f"✓ MPS test PASSED")
    except Exception as e:
        print(f"✗ MPS test FAILED: {e}")
        import traceback
        traceback.print_exc()
else:
    print("MPS not available")
