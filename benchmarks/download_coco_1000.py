#!/usr/bin/env python3
"""
Download and prepare 1000 COCO samples for later use.
This will cache the dataset locally.
"""

import time
from data_utils import prepare_coco_dataset

print("="*70)
print("DOWNLOADING COCO DATASET - 1000 SAMPLES")
print("="*70)
print("\nThis will take ~20-30 minutes on first download.")
print("After this, COCO will load instantly from cache.\n")

start_time = time.time()

try:
    print("Starting download...")
    data = prepare_coco_dataset(num_samples=1000, split='train')

    elapsed = time.time() - start_time

    print("\n" + "="*70)
    print("✅ DOWNLOAD COMPLETE!")
    print("="*70)
    print(f"\nSamples prepared: {len(data)}")
    print(f"Time taken: {elapsed/60:.1f} minutes")
    print(f"\nFirst sample:")
    print(f"  Image size: {data[0]['image'].size}")
    print(f"  Caption: {data[0]['text']}")
    print(f"\nCOCO dataset is now cached and ready for use!")
    print("\nYou can now use: --dataset coco --num-samples 1000")

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
