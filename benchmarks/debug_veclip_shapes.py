#!/usr/bin/env python3
"""Debug script to trace VeCLIP tensor shapes."""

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

# Create test image (COCO has various aspect ratios)
# Test with a wide image
test_image = Image.new('RGB', (640, 480), color='red')
test_array = np.asarray(test_image)

print(f"Original image shape: {test_array.shape}")
print(f"Original image PIL size: {test_image.size}")

# Test VeCLIP preprocessing
crop_size = 224
print(f"\nTesting VeCLIP preprocessing with crop_size={crop_size}")

# Test with resize_only=False (default)
print("\n1. Testing with resize_only=False (aspect ratio preserved + crop):")
pixel_values_crop = image_preprocess([test_array], crop_size=crop_size, resize_only=False)
print(f"   Output shape: {pixel_values_crop.shape}")

# Test with resize_only=True (direct resize)
print("\n2. Testing with resize_only=True (direct resize):")
pixel_values_resize = image_preprocess([test_array], crop_size=crop_size, resize_only=True)
print(f"   Output shape: {pixel_values_resize.shape}")

# Now test with the interpolation fix
print("\n3. Testing with F.interpolate fix:")
if len(pixel_values_crop.shape) == 4:
    if not pixel_values_crop.is_contiguous():
        pixel_values_crop = pixel_values_crop.contiguous()
    pixel_values_fixed = F.interpolate(
        pixel_values_crop,
        size=(crop_size, crop_size),
        mode='bilinear',
        align_corners=False
    )
    print(f"   Output shape after interpolate: {pixel_values_fixed.shape}")

# Load model and test actual forward pass
print("\n4. Testing actual model forward pass:")
model_path = str(Path(__file__).parent.parent / "ml-veclip/checkpoints/veclip_b16_100m")
tokenizer = T5Tokenizer.from_pretrained("t5-base")

try:
    model = CLIPModel.from_pretrained(model_path)
    print(f"   Model loaded successfully")

    # Print model vision config
    print(f"   Vision config: {model.vision_model.config}")

    # Try with original preprocessing
    print("\n   Testing with resize_only=False:")
    try:
        text_inputs = tokenizer(["a photo of a cat"], return_tensors="pt", padding=True, truncation=True)
        outputs = model(pixel_values=pixel_values_crop, **text_inputs)
        print(f"   ✓ Success with resize_only=False")
    except Exception as e:
        print(f"   ✗ Error with resize_only=False: {e}")

    # Try with resize_only=True
    print("\n   Testing with resize_only=True:")
    try:
        outputs = model(pixel_values=pixel_values_resize, **text_inputs)
        print(f"   ✓ Success with resize_only=True")
    except Exception as e:
        print(f"   ✗ Error with resize_only=True: {e}")

    # Try with interpolated version
    print("\n   Testing with F.interpolate fix:")
    try:
        outputs = model(pixel_values=pixel_values_fixed, **text_inputs)
        print(f"   ✓ Success with F.interpolate fix")
    except Exception as e:
        print(f"   ✗ Error with F.interpolate fix: {e}")

except Exception as e:
    print(f"   Error loading model: {e}")
    import traceback
    traceback.print_exc()
