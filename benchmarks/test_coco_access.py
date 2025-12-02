#!/usr/bin/env python3
"""
Simple test to check if COCO dataset is accessible.
"""

from datasets import load_dataset

print("Testing COCO dataset access...\n")

# Try different COCO dataset identifiers
coco_variants = [
    'HuggingFaceM4/COCO',
    'detection-datasets/coco',
    'coco',
    'ydshieh/coco_dataset_script',
]

for variant in coco_variants:
    print(f"Trying: {variant}")
    try:
        dataset = load_dataset(variant, split='train[:5]', trust_remote_code=True)
        print(f"  ✓ SUCCESS! Loaded {len(dataset)} samples")
        print(f"  Dataset keys: {dataset.column_names}")
        print(f"  First sample keys: {list(dataset[0].keys())}")
        print()
        break
    except Exception as e:
        print(f"  ✗ Failed: {str(e)[:100]}")
        print()

print("Test complete.")
