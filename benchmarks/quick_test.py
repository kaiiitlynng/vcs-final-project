#!/usr/bin/env python3
"""
Quick test script to verify benchmark setup.
Runs a minimal benchmark to ensure everything is working correctly.
"""

import torch
from transformers import CLIPModel, CLIPProcessor
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from benchmark_utils import benchmark_latency, measure_memory_footprint, get_gpu_info
from data_utils import prepare_synthetic_dataset


def main():
    print("\n" + "="*70)
    print("BENCHMARK QUICK TEST")
    print("="*70 + "\n")

    # Check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}\n")

        # Get GPU info
        gpu_info = get_gpu_info()
        print("GPU Information:")
        for key, value in gpu_info.items():
            print(f"  {key}: {value}")
        print()

    # Load a small CLIP model
    print("Loading CLIP-ViT-B/32 (smallest model for quick test)...")
    try:
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = model.to(device).eval()
        print("✓ Model loaded successfully\n")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return 1

    # Prepare minimal test data
    print("Generating 10 synthetic test samples...")
    test_data = prepare_synthetic_dataset(num_samples=10, image_size=224)
    print("✓ Test data ready\n")

    # Test 1: Latency
    print("Test 1: Measuring latency (10 runs)...")
    try:
        latency_result = benchmark_latency(
            model,
            processor,
            test_data[0],
            num_runs=10,
            warmup=2,
            device=device
        )
        print(f"  ✓ Mean latency: {latency_result['mean_ms']:.2f} ms")
        print(f"  ✓ P95 latency: {latency_result['p95_ms']:.2f} ms\n")
    except Exception as e:
        print(f"  ✗ Latency test failed: {e}\n")
        return 1

    # Test 2: Memory profiling (CUDA only)
    if device == 'cuda':
        print("Test 2: Measuring memory usage...")
        try:
            memory_result = measure_memory_footprint(
                model,
                processor,
                test_data[0],
                device=device
            )
            print(f"  ✓ Baseline memory: {memory_result['baseline_gb']:.2f} GB")
            print(f"  ✓ Peak memory: {memory_result['peak_gb']:.2f} GB\n")
        except Exception as e:
            print(f"  ✗ Memory test failed: {e}\n")
            return 1

    # Test 3: Batch processing
    print("Test 3: Batch processing (batch_size=4)...")
    try:
        batch_data = {
            'image': [test_data[i]['image'] for i in range(4)],
            'text': [test_data[i]['text'] for i in range(4)]
        }

        inputs = processor(
            images=batch_data['image'],
            text=batch_data['text'],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        print(f"  ✓ Batch processing successful")
        print(f"  ✓ Output shape: {outputs.logits_per_image.shape}\n")
    except Exception as e:
        print(f"  ✗ Batch processing failed: {e}\n")
        return 1

    print("="*70)
    print("✅ ALL TESTS PASSED!")
    print("="*70)
    print("\nYour benchmark environment is set up correctly.")
    print("\nNext steps:")
    print("  1. Run full benchmark: python benchmark_main.py --help")
    print("  2. See README.md for usage examples")
    print("  3. Check EFFICIENCY_BENCHMARKING_GUIDE.md for detailed methodology\n")

    return 0


if __name__ == '__main__':
    sys.exit(main())
