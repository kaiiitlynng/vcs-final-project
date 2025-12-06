#!/usr/bin/env python3
"""
Main benchmark script for comparing CLIP and VeCLIP computational efficiency.
Measures throughput, latency, GPU utilization, and memory usage.

Supports CUDA (NVIDIA GPUs), MPS (Apple Silicon), and CPU devices.
"""

import os
import sys
# Disable tokenizer parallelism to avoid forking warnings
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Suppress MallocStackLogging warnings on macOS
# These warnings occur when Python tries to turn off malloc stack logging that was never enabled
os.environ['MallocStackLogging'] = '0'
os.environ['MallocStackLoggingNoCompact'] = '0'

# Filter stderr to suppress MallocStackLogging warnings
class MallocStackLoggingFilter:
    """Filter to suppress MallocStackLogging warnings from stderr."""
    def __init__(self, original_stderr):
        self.original_stderr = original_stderr
    
    def write(self, message):
        if 'MallocStackLogging' not in message:
            self.original_stderr.write(message)
    
    def flush(self):
        self.original_stderr.flush()
    
    def __getattr__(self, name):
        return getattr(self.original_stderr, name)

# Apply filter to stderr
sys.stderr = MallocStackLoggingFilter(sys.stderr)

import torch
import torch.nn.functional as F
import json
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
from transformers import CLIPModel, CLIPProcessor, T5Tokenizer
import numpy as np
from PIL import Image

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

# Try to import VeCLIP's custom image preprocessor
try:
    # Add ml-veclip to path for imports
    ml_veclip_path = Path(__file__).parent.parent / "ml-veclip"
    if ml_veclip_path.exists():
        sys.path.insert(0, str(ml_veclip_path))
    from clip_processor import image_preprocess
    VECLIP_PREPROCESSOR_AVAILABLE = True
except (ImportError, ValueError) as e:
    VECLIP_PREPROCESSOR_AVAILABLE = False
    print(f"Warning: VeCLIP image preprocessor not available: {e}")
    print("VeCLIP models will not work without TensorFlow and the clip_processor module.")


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

        #            1. Latency benchmark (batch_size=1)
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

    def save_results(self, output_dir: str = './benchmark_results', dataset: str = 'synthetic'):
        """
        Save benchmark results to JSON.

        Args:
            output_dir: Directory to save results
            dataset: Dataset name (coco, flickr, imagenet, or synthetic)
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)

        filename = f"{self.model_name}_{dataset}.json"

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


class VeCLIPProcessor:
    """Wrapper to make VeCLIP compatible with benchmark functions."""
    
    def __init__(self, tokenizer, crop_size=224):
        self.tokenizer = tokenizer
        self.crop_size = crop_size
    
    def __call__(self, images, text, return_tensors="pt", padding=True, truncation=True, **kwargs):
        """
        Process images and text for VeCLIP model.
        
        Args:
            images: List of PIL Images or single PIL Image
            text: List of strings or single string
            return_tensors: Always "pt" for PyTorch
            padding: Whether to pad text sequences
            truncation: Whether to truncate text sequences
        
        Returns:
            Dictionary with 'pixel_values' and text inputs
        """
        if not VECLIP_PREPROCESSOR_AVAILABLE:
            raise RuntimeError("VeCLIP image preprocessor not available. Please install TensorFlow and ensure clip_processor.py is accessible.")
        
        # Handle single image vs list
        if not isinstance(images, list):
            images = [images]
        
        # Convert PIL Images to numpy arrays
        image_arrays = []
        for i, img in enumerate(images):
            if isinstance(img, Image.Image):
                # Convert to RGB to handle grayscale images
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                img = np.asarray(img)
            # Validate image shape
            if len(img.shape) != 3:
                raise ValueError(f"Image {i} has invalid shape {img.shape}, expected (H, W, 3)")
            if img.shape[2] != 3:
                raise ValueError(f"Image {i} has {img.shape[2]} channels, expected 3 (RGB)")
            image_arrays.append(img)
        
        # Process images using VeCLIP's custom preprocessor
        # Keep original preprocessing (resize_only=False) to preserve VeCLIP's expected behavior
        pixel_values = image_preprocess(image_arrays, crop_size=self.crop_size, resize_only=False)
        
        # Always ensure exact dimensions: VeCLIP preprocessing might not guarantee exact size
        # due to aspect ratio preservation in TensorFlow preprocessing. We always resize to
        # guarantee exact crop_size x crop_size dimensions that the CLIP model expects.
        if len(pixel_values.shape) == 4:  # [batch, channels, height, width]
            # Ensure tensor is contiguous and in float format for interpolation
            if not pixel_values.is_contiguous():
                pixel_values = pixel_values.contiguous()
            # Always resize to ensure exact dimensions (even if already correct, this is safe)
            pixel_values = F.interpolate(
                pixel_values,
                size=(self.crop_size, self.crop_size),
                mode='bilinear',
                align_corners=False
            )
        else:
            raise ValueError(f"Unexpected pixel_values shape: {pixel_values.shape}, expected [batch, channels, height, width]")
        
        # Process text using T5 tokenizer
        if isinstance(text, str):
            text = [text]
        
        text_inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=padding,
            truncation=truncation
        )
        
        # Combine into format expected by CLIPModel
        return {
            'pixel_values': pixel_values,
            **text_inputs
        }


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
        if model_type.lower() == 'veclip':
            # VeCLIP requires special handling
            if not VECLIP_PREPROCESSOR_AVAILABLE:
                raise RuntimeError(
                    "VeCLIP requires TensorFlow and the clip_processor module. "
                    "Please ensure ml-veclip/clip_processor.py is accessible and TensorFlow is installed."
                )
            
            # Check if path exists
            if not model_path.startswith(('http://', 'https://')) and not os.path.exists(model_path):
                print(f"  ⚠ Warning: Path does not exist: {model_path}")
                print(f"  If this is a checkpoint path, make sure it's downloaded first.")
            
            # VeCLIP models use standard CLIP image size of 224
            # Model paths like "veclip_b16_100m" have parameter counts (100m = 100 million),
            # not image sizes, so we default to 224
            crop_size = 224
            print(f"  Using crop size: {crop_size}")
            
            # Load tokenizer (VeCLIP uses T5 tokenizer)
            print("  Loading T5 tokenizer...")
            tokenizer = T5Tokenizer.from_pretrained("t5-base")
            print("  ✓ T5 tokenizer loaded")
            
            # Load model
            print("  Loading VeCLIP model...")
            model = CLIPModel.from_pretrained(model_path)
            print("  ✓ VeCLIP model loaded")
            
            # Create processor wrapper
            processor = VeCLIPProcessor(tokenizer, crop_size=crop_size)
            print(f"✓ VeCLIP model and processor loaded successfully")
            return model, processor
        else:
            # Standard CLIP loading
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
    parser.add_argument(
        '--model-types',
        nargs='+',
        choices=['clip', 'veclip'],
        default=None,
        help='Model types for each model (clip or veclip). If not specified, will auto-detect based on model path or default to clip'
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
    
    # Set model types
    if args.model_types:
        if len(args.model_types) != len(args.models):
            print("Error: Number of model types must match number of models")
            sys.exit(1)
        model_types = args.model_types
    else:
        # Auto-detect model type based on path
        model_types = []
        for model_path in args.models:
            # Check if path contains veclip indicators
            path_lower = model_path.lower()
            if 'veclip' in path_lower or 'vecap' in path_lower:
                model_types.append('veclip')
            else:
                model_types.append('clip')
        print(f"Auto-detected model types: {model_types}")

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

    for model_path, model_name, model_type in zip(args.models, model_names, model_types):
        try:
            # Load model
            model, processor = load_model_and_processor(model_path, model_type=model_type)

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
            benchmarker.save_results(output_dir=args.output_dir, dataset=args.dataset)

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
