#!/usr/bin/env python3
"""
Quick test to check COCO dataset accessibility without downloading.
"""

from datasets import load_dataset_builder

print("Testing COCO dataset access (no download)...\n")

# Try different COCO dataset identifiers
coco_variants = [
    'HuggingFaceM4/COCO',
    'detection-datasets/coco',
    'nielsr/coco-2017',
    'ydshieh/coco_dataset_script',
]

accessible = []

for variant in coco_variants:
    print(f"Trying: {variant}")
    try:
        builder = load_dataset_builder(variant)
        print(f"  ✓ Dataset found!")
        print(f"  Description: {builder.info.description[:100] if builder.info.description else 'N/A'}")
        print(f"  Features: {list(builder.info.features.keys()) if builder.info.features else 'Unknown'}")
        accessible.append(variant)
    except Exception as e:
        print(f"  ✗ Failed: {str(e)[:100]}")
    print()

print("="*70)
print("SUMMARY")
print("="*70)

if accessible:
    print(f"\n✓ Found {len(accessible)} accessible COCO dataset(s):")
    for variant in accessible:
        print(f"  - {variant}")
    print(f"\nRecommended: {accessible[0]}")
else:
    print("\n✗ No accessible COCO datasets found")
    print("Recommendation: Use 'synthetic' dataset for benchmarking")
