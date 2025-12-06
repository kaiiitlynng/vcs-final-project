#!/usr/bin/env python3
"""
Test script to verify VeCLIP works with MPS (Apple Silicon) device for benchmarking.
This test ensures that VeCLIP models can be loaded and benchmarked on MPS devices.
"""

import os
import sys
import re
from pathlib import Path

# Disable tokenizer parallelism
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Add ml-veclip to path for imports
ml_veclip_path = Path(__file__).parent.parent / "ml-veclip"
if ml_veclip_path.exists():
    sys.path.insert(0, str(ml_veclip_path))

import torch
import numpy as np
from PIL import Image
from transformers import CLIPModel, T5Tokenizer
from typing import Dict, List, Any

# Import VeCLIP's custom image preprocessor
try:
    from clip_processor import image_preprocess
    VECLIP_PREPROCESSOR_AVAILABLE = True
except (ImportError, ValueError) as e:
    print(f"❌ Error: VeCLIP image preprocessor not available: {e}")
    print("Please ensure TensorFlow is installed and ml-veclip/clip_processor.py is accessible.")
    sys.exit(1)

# Import benchmark utilities
sys.path.insert(0, str(Path(__file__).parent))
from benchmark_utils import benchmark_throughput, benchmark_latency, measure_memory_footprint
from data_utils import prepare_synthetic_dataset, create_dataloader
from benchmark_main import VeCLIPProcessor, load_model_and_processor


def test_veclip_mps_basic(model_path: str):
    """
    Basic test to verify VeCLIP can be loaded and run on MPS.
    
    Args:
        model_path: Path to VeCLIP checkpoint directory
    
    Returns:
        bool: True if test passes, False otherwise
    """
    print("\n" + "="*70)
    print("TEST 1: Basic VeCLIP MPS Loading and Forward Pass")
    print("="*70 + "\n")
    
    # Check MPS availability
    if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        print("❌ MPS is not available on this system")
        print("   This test requires Apple Silicon with MPS support")
        return False
    
    print("✓ MPS is available")
    
    # Load model
    try:
        print(f"Loading VeCLIP model from: {model_path}")
        model, processor = load_model_and_processor(model_path, model_type='veclip')
        print("✓ Model and processor loaded")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Move model to MPS
    try:
        model = model.to('mps').eval()
        print("✓ Model moved to MPS device")
    except Exception as e:
        print(f"❌ Failed to move model to MPS: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test forward pass
    try:
        print("\nTesting forward pass on MPS...")
        
        # Create test data
        test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        test_text = "a photo of a cat"
        
        # Process inputs
        inputs = processor(
            images=test_image,
            text=test_text,
            return_tensors="pt",
            padding=True
        )
        
        # Move inputs to MPS
        inputs = {k: v.to('mps') if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        # Forward pass
        with torch.no_grad():
            outputs = model(**inputs)
        
        print(f"✓ Forward pass successful")
        print(f"  Output logits shape: {outputs.logits_per_image.shape}")
        
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n✅ Basic MPS test passed!")
    return True


def test_veclip_mps_benchmarks(model_path: str, num_samples: int = 10):
    """
    Test VeCLIP benchmarks on MPS device.
    
    Args:
        model_path: Path to VeCLIP checkpoint
        num_samples: Number of test samples
    
    Returns:
        bool: True if all tests pass, False otherwise
    """
    print("\n" + "="*70)
    print("TEST 2: VeCLIP Benchmark Tests on MPS")
    print("="*70 + "\n")
    
    # Check MPS availability
    if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        print("❌ MPS is not available on this system")
        return False
    
    # Load model
    try:
        model, processor = load_model_and_processor(model_path, model_type='veclip')
        model = model.to('mps').eval()
        print("✓ Model loaded and moved to MPS\n")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Prepare test data
    try:
        print(f"Preparing {num_samples} synthetic test samples...")
        test_data = prepare_synthetic_dataset(num_samples=num_samples, image_size=224)
        print("✓ Test data ready\n")
    except Exception as e:
        print(f"❌ Failed to prepare test data: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 1: Latency
    print("="*70)
    print("TEST 2.1: Latency Benchmark")
    print("="*70)
    try:
        latency_result = benchmark_latency(
            model,
            processor,
            test_data[0],
            num_runs=50,  # Reduced for faster testing
            warmup=5,
            device='mps'
        )
        print(f"\n✓ Latency test passed!")
        print(f"  Mean latency: {latency_result['mean_ms']:.2f} ms")
        print(f"  Median latency: {latency_result['median_ms']:.2f} ms")
        print(f"  P95 latency: {latency_result['p95_ms']:.2f} ms")
    except Exception as e:
        print(f"\n❌ Latency test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 2: Throughput
    print("\n" + "="*70)
    print("TEST 2.2: Throughput Benchmark")
    print("="*70)
    try:
        dataloader = create_dataloader(
            test_data,
            batch_size=4,
            shuffle=False,
            num_workers=0  # Use 0 to avoid multiprocessing issues
        )
        
        throughput_result = benchmark_throughput(
            model,
            processor,
            dataloader,
            num_iterations=10,  # Reduced for faster testing
            warmup=3,
            device='mps'
        )
        print(f"\n✓ Throughput test passed!")
        print(f"  Throughput: {throughput_result['throughput_samples_per_sec']:.2f} samples/sec")
        print(f"  Completed: {throughput_result['actual_iterations']}/{throughput_result['requested_iterations']} iterations")
    except Exception as e:
        print(f"\n❌ Throughput test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 3: Memory profiling
    print("\n" + "="*70)
    print("TEST 2.3: Memory Profiling")
    print("="*70)
    try:
        batch_data = {
            'image': [test_data[i % len(test_data)]['image'] for i in range(4)],
            'text': [test_data[i % len(test_data)]['text'] for i in range(4)]
        }
        
        memory_result = measure_memory_footprint(
            model,
            processor,
            batch_data,
            device='mps'
        )
        
        if 'error' in memory_result:
            print(f"  ⚠ {memory_result['error']}")
        else:
            print(f"\n✓ Memory profiling passed!")
            print(f"  Peak memory: {memory_result['peak_gb']:.2f} GB")
            print(f"  Baseline memory: {memory_result['baseline_gb']:.2f} GB")
            print(f"  Activation memory: {memory_result['activation_gb']:.2f} GB")
    except Exception as e:
        print(f"\n❌ Memory profiling failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*70)
    print("✅ ALL BENCHMARK TESTS PASSED!")
    print("="*70 + "\n")
    
    return True


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Test VeCLIP with MPS (Apple Silicon) device'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to VeCLIP checkpoint directory'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='Number of test samples for benchmark tests'
    )
    parser.add_argument(
        '--skip-basic',
        action='store_true',
        help='Skip basic loading test'
    )
    parser.add_argument(
        '--skip-benchmarks',
        action='store_true',
        help='Skip benchmark tests'
    )
    
    args = parser.parse_args()
    
    # Check MPS availability first
    if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        print("❌ MPS is not available on this system")
        print("   This test requires Apple Silicon with MPS support")
        sys.exit(1)
    
    print("="*70)
    print("VeCLIP MPS Compatibility Test")
    print("="*70)
    print(f"\nMPS Device: Available")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Model Path: {args.model_path}\n")
    
    all_passed = True
    
    # Test 1: Basic loading and forward pass
    if not args.skip_basic:
        if not test_veclip_mps_basic(args.model_path):
            all_passed = False
    
    # Test 2: Benchmark tests
    if not args.skip_benchmarks:
        if not test_veclip_mps_benchmarks(args.model_path, args.num_samples):
            all_passed = False
    
    if all_passed:
        print("\n" + "="*70)
        print("🎉 ALL TESTS PASSED!")
        print("="*70)
        print("\nVeCLIP is working correctly with MPS device.")
        print("You can now use VeCLIP models with benchmark_main.py using --device mps")
        print("="*70 + "\n")
        sys.exit(0)
    else:
        print("\n" + "="*70)
        print("❌ SOME TESTS FAILED")
        print("="*70 + "\n")
        sys.exit(1)


if __name__ == '__main__':
    main()

