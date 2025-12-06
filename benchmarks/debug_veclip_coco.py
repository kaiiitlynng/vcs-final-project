#!/usr/bin/env python3
"""Debug VeCLIP with actual COCO data."""

import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from transformers import CLIPModel, T5Tokenizer
import torch.nn.functional as F

# Add ml-veclip to path
ml_veclip_path = Path(__file__).parent.parent / "ml-veclip"
sys.path.insert(0, str(ml_veclip_path))

from clip_processor import image_preprocess
from data_utils import prepare_coco_dataset

# Load COCO data
print("Loading COCO dataset...")
coco_data = prepare_coco_dataset(num_samples=5, split='train')
print(f"Loaded {len(coco_data)} samples")

# Load model
print("\nLoading VeCLIP model...")
model_path = str(Path(__file__).parent.parent / "ml-veclip/checkpoints/veclip_b16_100m")
tokenizer = T5Tokenizer.from_pretrained("t5-base")
model = CLIPModel.from_pretrained(model_path)
print("Model loaded")

# Print model config
print(f"\nVision config image_size: {model.vision_model.config.image_size}")
print(f"Text config vocab_size: {model.text_model.config.vocab_size}")

# Test with each COCO sample
for i, sample in enumerate(coco_data[:3]):
    print(f"\n{'='*60}")
    print(f"Testing sample {i+1}")
    print(f"{'='*60}")

    image = sample['image']
    text = sample['text']

    print(f"Image size: {image.size}")
    print(f"Text: '{text}'")

    # Convert to numpy
    img_array = np.asarray(image)
    print(f"Image array shape: {img_array.shape}")

    # Process image
    print("\nProcessing image with VeCLIP preprocessor...")
    pixel_values = image_preprocess([img_array], crop_size=224, resize_only=False)
    print(f"Pixel values shape: {pixel_values.shape}")

    # Check if we need to resize
    if pixel_values.shape[2] != 224 or pixel_values.shape[3] != 224:
        print(f"⚠ Shape mismatch! Applying F.interpolate...")
        if not pixel_values.is_contiguous():
            pixel_values = pixel_values.contiguous()
        pixel_values = F.interpolate(
            pixel_values,
            size=(224, 224),
            mode='bilinear',
            align_corners=False
        )
        print(f"Resized to: {pixel_values.shape}")

    # Process text
    print(f"\nTokenizing text...")
    text_inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True)
    print(f"Input IDs shape: {text_inputs['input_ids'].shape}")
    print(f"Attention mask shape: {text_inputs['attention_mask'].shape}")

    # Try forward pass
    print(f"\nRunning forward pass...")
    try:
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values, **text_inputs)
        print(f"✓ Forward pass successful!")
        print(f"  Logits per image shape: {outputs.logits_per_image.shape}")
        print(f"  Logits per text shape: {outputs.logits_per_text.shape}")
    except Exception as e:
        print(f"✗ Forward pass failed!")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()

        # Debug: check what the model expects
        print(f"\n  Model signature check:")
        print(f"  Model forward expects: pixel_values, input_ids, attention_mask")
        print(f"  We're passing:")
        print(f"    pixel_values: {pixel_values.shape}")
        print(f"    input_ids: {text_inputs['input_ids'].shape}")
        print(f"    attention_mask: {text_inputs['attention_mask'].shape}")
