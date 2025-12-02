#!/usr/bin/env python3
"""
Main benchmark script for comparing CLIP and VeCLIP computational efficiency.
Measures throughput, latency, GPU utilization, and memory usage.

Supports CUDA (NVIDIA GPUs), MPS (Apple Silicon), and CPU devices.
"""

import os
# Disable tokenizer parallelism to avoid forking warnings
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
from transformers import CLIPModel, CLIPProcessor
import sys

from benchmark_utils import (
    benchmark_throughput,
    benchmark_latency,
    measure_memory_footprint,
    profile_model_components,
    get_gpu_info,
    count_parameters
)
from data_utils import (
    prepare_dataset,
    create_dataloader,
    get_dataset_stats
)


class ModelBenchmarker:
    """Main class for benchmarking CLIP/VeCLIP models."""

    def __init__(
        self,
        model,
        processor,
        model_name: str,
        device: str = 'cuda'
    ):
        """
        Initialize benchmarker.

        Args:
            model: CLIP/VeCLIP model
            processor: Corresponding processor
            model_name: Name identifier for the model
            device: Device to run on ('cuda', 'mps', or 'cpu')
        """
        self.model = model.to(device).eval()
        self.processor = processor
        self.model_name = model_name
        self.device = device
        self.results = {
            'model_name': model_name,
            'device': device,
            'timestamp': datetime.now().isoformat(),
            'benchmarks': {}
        }

        # Get model info
        self.results['model_info'] = count_parameters(model)

        # Get GPU info (CUDA only - MPS doesn't have nvidia-ml)
        if device == 'cuda':
            self.results['gpu_info'] = get_gpu_info()
        elif device == 'mps':
            # Store basic MPS device info
            self.results['gpu_info'] = {
                'device_type': 'mps',
                'device_name': 'Apple Metal (MPS)',
                'pytorch_version': torch.version.__version__ if hasattr(torch, 'version') else torch.__version__
            }

    def run_all_benchmarks(
        self,
        test_data: List[Dict[str, Any]],
        batch_sizes: List[int] = [1, 8, 16, 32],
        num_latency_runs: int = 1000,
        num_throughput_iterations: int = 100,
        profile_components: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete benchmark suite.

        Args:
            test_data: List of image-text pairs
            batch_sizes: List of batch sizes to test
            num_latency_runs: Number of runs for latency measurement
            num_throughput_iterations: Number of iterations for throughput
            profile_components: Whether to profile individual components

        Returns:
            Dictionary containing all benchmark results
        """
        print(f"\n{'='*70}")
        print(f"Benchmarking: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"{'='*70}\n")

        # 1. Latency benchmark (batch_size=1)
        print("📊 [1/4] Running latency benchmark (batch_size=1)...")
        self.results['benchmarks']['latency'] = benchmark_latency(
            self.model,
            self.processor,
            test_data[0],
            num_runs=num_latency_runs,
            device=self.device
        )
        print(f"  ✓ Mean latency: {self.results['benchmarks']['latency']['mean_ms']:.2f} ms")

        # 2. Throughput benchmarks at different batch sizes
        print(f"\n📊 [2/4] Running throughput benchmarks...")
        self.results['benchmarks']['throughput'] = {}

        for bs in batch_sizes:
            print(f"\n  Testing batch size: {bs}")
            dataloader = create_dataloader(
                test_data,
                batch_size=bs,
                shuffle=False,
                num_workers=4
            )

            throughput_result = benchmark_throughput(
                self.model,
                self.processor,
                dataloader,
                num_iterations=num_throughput_iterations,
                device=self.device
            )

            self.results['benchmarks']['throughput'][str(bs)] = throughput_result
            print(f"  ✓ Throughput: {throughput_result['throughput_samples_per_sec']:.2f} samples/sec")

        # 3. Memory profiling
        print(f"\n📊 [3/4] Running memory profiling...")
        self.results['benchmarks']['memory'] = {}

        for bs in batch_sizes:
            print(f"\n  Testing batch size: {bs}")

            # Create batch
            batch_data = {
                'image': [test_data[i % len(test_data)]['image'] for i in range(bs)],
                'text': [test_data[i % len(test_data)]['text'] for i in range(bs)]
            }

            memory_result = measure_memory_footprint(
                self.model,
                self.processor,
                batch_data,
                device=self.device
            )

            self.results['benchmarks']['memory'][str(bs)] = memory_result

            if self.device in ['cuda', 'mps']:
                if 'error' in memory_result:
                    print(f"    ⚠ {memory_result['error']}")
                else:
                    print(f"    ✓ Peak memory: {memory_result['peak_gb']:.2f} GB")
                    print(f"    ✓ Baseline memory: {memory_result['baseline_gb']:.2f} GB")
                    print(f"    ✓ Activation memory: {memory_result['activation_gb']:.2f} GB")
            else:
                print(f"    ⚠ {memory_result.get('error', 'Skipped - GPU only')}")

        # 4. Component-level profiling (optional)
        if profile_components:
            print(f"\n📊 [4/4] Running component-level profiling...")
            try:
                component_times = profile_model_components(
                    self.model,
                    self.processor,
                    test_data[0],
                    device=self.device
                )
                self.results['benchmarks']['component_profiling'] = component_times
                print(f"  ✓ Profiled {len(component_times)} components")
            except Exception as e:
                print(f"  ⚠ Component profiling failed: {e}")
                self.results['benchmarks']['component_profiling'] = {'error': str(e)}

        print(f"\n{'='*70}")
        print(f"✅ Benchmark complete for {self.model_name}")
        print(f"{'='*70}\n")

        return self.results

    def save_results(self, output_dir: str = './benchmark_results'):
        """
        Save benchmark results to JSON.

        Args:
            output_dir: Directory to save results
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.model_name}_{timestamp}.json"

        filepath = output_path / filename

        # Convert any numpy types to native Python types for JSON serialization
        results_serializable = self._make_json_serializable(self.results)

        with open(filepath, 'w') as f:
            json.dump(results_serializable, f, indent=2)

        print(f"💾 Results saved to: {filepath}")
        return str(filepath)

    def _make_json_serializable(self, obj):
        """Convert object to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif hasattr(obj, 'item'):  # numpy types
            return obj.item()
        elif hasattr(obj, 'tolist'):  # numpy arrays
            return obj.tolist()
        else:
            return obj


def load_model_and_processor(model_path: str, model_type: str = 'clip'):
    """
    Load model and processor.

    Args:
        model_path: Path or HuggingFace model ID
        model_type: Type of model ('clip' or 'veclip')

    Returns:
        Tuple of (model, processor)
    """
    print(f"Loading {model_type.upper()} model from: {model_path}")

    try:
        model = CLIPModel.from_pretrained(model_path)
        processor = CLIPProcessor.from_pretrained(model_path)
        print(f"✓ Model loaded successfully")
        return model, processor
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark CLIP and VeCLIP models for computational efficiency'
    )

    # Model arguments
    parser.add_argument(
        '--models',
        nargs='+',
        required=True,
        help='Model paths or HuggingFace IDs to benchmark (e.g., openai/clip-vit-base-patch16)'
    )
    parser.add_argument(
        '--model-names',
        nargs='+',
        help='Custom names for models (optional, defaults to model paths)'
    )

    # Data arguments
    parser.add_argument(
        '--dataset',
        type=str,
        default='synthetic',
        choices=['coco', 'flickr30k', 'synthetic', 'imagenet'],
        help='Dataset to use for benchmarking'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=1000,
        help='Number of samples to use'
    )

    # Benchmark arguments
    parser.add_argument(
        '--batch-sizes',
        type=int,
        nargs='+',
        default=[1, 8, 16, 32],
        help='Batch sizes to test'
    )
    parser.add_argument(
        '--num-latency-runs',
        type=int,
        default=1000,
        help='Number of runs for latency measurement'
    )
    parser.add_argument(
        '--num-throughput-iterations',
        type=int,
        default=100,
        help='Number of iterations for throughput measurement'
    )
    parser.add_argument(
        '--skip-component-profiling',
        action='store_true',
        help='Skip component-level profiling'
    )

    # Output arguments
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./benchmark_results',
        help='Directory to save results'
    )

    # Device arguments
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['cuda', 'mps', 'cpu', 'auto'],
        help='Device to run benchmarks on (auto will select best available)'
    )

    args = parser.parse_args()

    # Auto-detect or validate device
    print("\n" + "="*70)
    print("DEVICE CONFIGURATION")
    print("="*70 + "\n")

    if args.device == 'auto':
        if torch.cuda.is_available():
            args.device = 'cuda'
            print("✓ Auto-detected: CUDA")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            args.device = 'mps'
            print("✓ Auto-detected: MPS (Apple Metal)")
        else:
            args.device = 'cpu'
            print("⚠ Auto-detected: CPU (no GPU acceleration available)")
    else:
        # Validate manually specified device
        if args.device == 'cuda' and not torch.cuda.is_available():
            print("⚠ CUDA not available, falling back to CPU")
            args.device = 'cpu'
        elif args.device == 'mps':
            if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                print("⚠ MPS not available, falling back to CPU")
                args.device = 'cpu'
            else:
                print("✓ Using MPS (Apple Metal) acceleration")

    print(f"\nSelected device: {args.device}")

    # Set model names
    if args.model_names:
        if len(args.model_names) != len(args.models):
            print("Error: Number of model names must match number of models")
            sys.exit(1)
        model_names = args.model_names
    else:
        model_names = [path.split('/')[-1] for path in args.models]

    # Prepare test data
    print("\n" + "="*70)
    print("PREPARING TEST DATA")
    print("="*70 + "\n")

    test_data = prepare_dataset(
        dataset_name=args.dataset,
        num_samples=args.num_samples
    )

    data_stats = get_dataset_stats(test_data)
    print(f"\nDataset statistics:")
    for key, value in data_stats.items():
        print(f"  {key}: {value}")

    # Run benchmarks for each model
    all_results = {}

    for model_path, model_name in zip(args.models, model_names):
        try:
            # Load model
            model, processor = load_model_and_processor(model_path)

            # Create benchmarker
            benchmarker = ModelBenchmarker(
                model,
                processor,
                model_name,
                device=args.device
            )

            # Run benchmarks
            results = benchmarker.run_all_benchmarks(
                test_data,
                batch_sizes=args.batch_sizes,
                num_latency_runs=args.num_latency_runs,
                num_throughput_iterations=args.num_throughput_iterations,
                profile_components=not args.skip_component_profiling
            )

            # Save individual results
            benchmarker.save_results(output_dir=args.output_dir)

            all_results[model_name] = results

            # Clean up
            del model, processor
            if args.device == 'cuda':
                torch.cuda.empty_cache()
            elif args.device == 'mps':
                torch.mps.empty_cache()

        except Exception as e:
            print(f"\n❌ Error benchmarking {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Save combined results
    combined_path = Path(args.output_dir) / 'combined_results.json'
    with open(combined_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"✅ ALL BENCHMARKS COMPLETED!")
    print(f"{'='*70}")
    print(f"\n📁 Results saved to: {args.output_dir}")
    print(f"📁 Combined results: {combined_path}")
    print(f"\n💡 Next steps:")
    print(f"   1. Analyze results: python analyze_results.py --input {args.output_dir}")
    print(f"   2. View individual JSON files for detailed metrics")
    print(f"   3. Compare models using the analysis script\n")


if __name__ == '__main__':
    main()
