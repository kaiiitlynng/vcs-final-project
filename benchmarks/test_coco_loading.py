#!/usr/bin/env python3
"""
Test the updated COCO dataset loading.
"""

from data_utils import prepare_coco_dataset

print("Testing updated COCO dataset loading...\n")

try:
    # Try to load just 5 samples
    data = prepare_coco_dataset(num_samples=5, split='train')

    print(f"\n✓ Successfully loaded {len(data)} samples")
    print(f"\nFirst sample:")
    print(f"  Image type: {type(data[0]['image'])}")
    print(f"  Image size: {data[0]['image'].size if hasattr(data[0]['image'], 'size') else 'N/A'}")
    print(f"  Text: {data[0]['text']}")

    print("\n✅ COCO dataset is now accessible!")

except Exception as e:
    print(f"\n✗ Failed: {e}")
    import traceback
    traceback.print_exc()
