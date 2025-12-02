#!/usr/bin/env python3
"""
Test script to isolate and debug the memory profiling section.
"""

import torch
import argparse
import json
from pathlib import Path
from transformers import CLIPModel, CLIPProcessor
from data_utils import prepare_dataset
from benchmark_utils import measure_memory_footprint


def test_memory_profiling(
    model_name: str = "openai/clip-vit-base-patch32",
    dataset: str = 'synthetic',
    num_samples: int = 100,
    batch_sizes: list = None,
    output_dir: str = None,
    device: str = 'auto'
):
    """
    Test memory profiling with configurable parameters.

    Args:
        model_name: HuggingFace model ID
        dataset: Dataset name (coco, synthetic, etc.)
        num_samples: Number of samples to use
        batch_sizes: List of batch sizes to test
        output_dir: Directory to save results (optional)
        device: Device to use ('cuda', 'mps', 'cpu', or 'auto')
    """
    if batch_sizes is None:
        batch_sizes = [1, 4, 8]

    print("\n" + "="*70)
    print("TESTING MEMORY PROFILING SECTION")
    print("="*70 + "\n")

    # Setup - Auto-detect or validate device
    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
            print("✓ Auto-detected: CUDA")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
            print("✓ Auto-detected: MPS (Apple Metal)")
        else:
            device = 'cpu'
            print("⚠ Auto-detected: CPU (no GPU)")
    else:
        if device == 'cuda' and not torch.cuda.is_available():
            print("⚠ CUDA not available, falling back to CPU")
            device = 'cpu'
        elif device == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            print("⚠ MPS not available, falling back to CPU")
            device = 'cpu'

    print(f"Device: {device}")
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset}")
    print(f"Num samples: {num_samples}")
    print(f"Batch sizes: {batch_sizes}\n")

    # Load model
    print("Loading model...")
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    model = model.to(device).eval()
    print("✓ Model loaded\n")

    # Prepare test data
    print(f"Preparing {dataset} dataset...")
    test_data = prepare_dataset(dataset_name=dataset, num_samples=num_samples)
    print("✓ Data ready\n")

    # Test memory profiling with different batch sizes
    memory_results = {
        'model_name': model_name,
        'dataset': dataset,
        'device': device,
        'num_samples': num_samples,
        'memory': {}
    }

    print("="*70)
    print("MEMORY PROFILING")
    print("="*70 + "\n")

    for bs in batch_sizes:
        print(f"Testing batch size: {bs}")

        # Create batch
        batch_data = {
            'image': [test_data[i % len(test_data)]['image'] for i in range(bs)],
            'text': [test_data[i % len(test_data)]['text'] for i in range(bs)]
        }

        # Measure memory
        memory_result = measure_memory_footprint(
            model,
            processor,
            batch_data,
            device=device
        )

        memory_results['memory'][str(bs)] = memory_result

        # Print results
        print(f"  Result: {memory_result}")

        if device in ['cuda', 'mps']:
            if 'error' in memory_result:
                print(f"  ⚠ {memory_result['error']}")
            else:
                print(f"  ✓ Peak memory: {memory_result['peak_gb']:.2f} GB")
                print(f"  ✓ Baseline memory: {memory_result['baseline_gb']:.2f} GB")
                print(f"  ✓ Activation memory: {memory_result['activation_gb']:.2f} GB")
        else:
            print(f"  ⚠ {memory_result.get('error', 'Unknown error')}")

        print()

    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\nDevice: {device}")
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset}")
    print(f"Batch sizes tested: {batch_sizes}")
    print(f"\nResults collected: {len(memory_results['memory'])}")

    for bs, result in memory_results['memory'].items():
        print(f"\n  Batch size {bs}:")
        for key, value in result.items():
            if isinstance(value, (int, float)):
                print(f"    {key}: {value:.4f}")
            else:
                print(f"    {key}: {value}")

    print("\n" + "="*70 + "\n")

    # Save results if output directory specified
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Create filename from model name
        model_short_name = model_name.split('/')[-1]
        result_file = output_path / f"memory_profiling_{model_short_name}_{dataset}.json"

        with open(result_file, 'w') as f:
            json.dump(memory_results, f, indent=2)

        print(f"Results saved to: {result_file}\n")

    return memory_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Test memory profiling for CLIP models'
    )

    parser.add_argument(
        '--model',
        type=str,
        default='openai/clip-vit-base-patch32',
        help='HuggingFace model ID (e.g., openai/clip-vit-base-patch16)'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='synthetic',
        choices=['coco', 'flickr30k', 'synthetic', 'imagenet'],
        help='Dataset to use'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=100,
        help='Number of samples to use'
    )
    parser.add_argument(
        '--batch-sizes',
        type=int,
        nargs='+',
        default=[1, 4, 8],
        help='Batch sizes to test (space-separated)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Directory to save results'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['cuda', 'mps', 'cpu', 'auto'],
        help='Device to use (auto will select best available)'
    )

    args = parser.parse_args()

    results = test_memory_profiling(
        model_name=args.model,
        dataset=args.dataset,
        num_samples=args.num_samples,
        batch_sizes=args.batch_sizes,
        output_dir=args.output_dir,
        device=args.device
    )
