#!/usr/bin/env python3
"""
Test script to verify VeCLIP can be benchmarked for latency and throughput.
Adapted from benchmark_main.py to work with VeCLIP's custom tokenizer and image preprocessing.
"""

import os
import sys
import re
from pathlib import Path

# Add ml-veclip to path for imports
ml_veclip_path = Path(__file__).parent.parent / "ml-veclip"
sys.path.insert(0, str(ml_veclip_path))

# Disable tokenizer parallelism
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import numpy as np
from PIL import Image
from transformers import CLIPModel, T5Tokenizer
from typing import Dict, List, Any

# Import VeCLIP's custom image preprocessor
try:
    from clip_processor import image_preprocess
    USE_TF_PREPROCESSOR = True
except (ImportError, ValueError) as e:
    print(f"Warning: Could not import TensorFlow-based clip_processor: {e}")
    print("Using PyTorch-based fallback preprocessor for testing...")
    USE_TF_PREPROCESSOR = False
    
    # Fallback: PyTorch-based image preprocessor (approximation of VeCLIP preprocessing)
    def image_preprocess(images: List[np.ndarray], crop_size: int = 224, resize_only: bool = False):
        """
        PyTorch-based fallback image preprocessor.
        Note: This is an approximation and may not match VeCLIP's exact preprocessing.
        For production use, ensure TensorFlow is properly installed.
        """
        from torchvision import transforms
        
        MEAN_RGB = [0.48145466, 0.4578275, 0.40821073]
        STD_RGB = [0.26862954, 0.26130258, 0.27577711]
        
        if resize_only:
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((crop_size, crop_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEAN_RGB, std=STD_RGB)
            ])
        else:
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(crop_size, antialias=False),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEAN_RGB, std=STD_RGB)
            ])
        
        processed_images = []
        for img in images:
            if isinstance(img, Image.Image):
                img = np.asarray(img)
            img_tensor = transform(img)
            processed_images.append(img_tensor)
        
        return torch.stack(processed_images, 0)

# Import benchmark utilities
sys.path.insert(0, str(Path(__file__).parent))
from benchmark_utils import benchmark_throughput, benchmark_latency
from data_utils import prepare_synthetic_dataset, create_dataloader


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
        # Handle single image vs list
        if not isinstance(images, list):
            images = [images]
        
        # Convert PIL Images to numpy arrays
        image_arrays = []
        for img in images:
            if isinstance(img, Image.Image):
                img = np.asarray(img)
            image_arrays.append(img)
        
        # Process images using VeCLIP's custom preprocessor
        pixel_values = image_preprocess(image_arrays, crop_size=self.crop_size)
        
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


def load_veclip_model(model_path: str, crop_size: int = 224):
    """
    Load VeCLIP model and create processor.
    
    Args:
        model_path: Path to VeCLIP checkpoint directory or HuggingFace model ID
        crop_size: Image crop size (extracted from model path if possible)
    
    Returns:
        Tuple of (model, processor)
    """
    print(f"Loading VeCLIP model from: {model_path}")
    
    # Check if path exists
    if not model_path.startswith(('http://', 'https://')) and not os.path.exists(model_path):
        print(f"  ⚠ Warning: Path does not exist: {model_path}")
        print(f"  If this is a checkpoint path, make sure it's downloaded first.")
        print(f"  You can download checkpoints from: https://github.com/apple/ml-veclip")
    
    # Try to extract crop size from model path
    match = re.search(r'clip_[a-z]\d+_(\d+)', model_path.lower())
    if match:
        crop_size = int(match.group(1))
        print(f"  Detected crop size: {crop_size}")
    else:
        print(f"  Using default crop size: {crop_size}")
    
    try:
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
        
        return model, processor
    
    except Exception as e:
        print(f"  ✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        raise


def test_veclip_benchmarks(
    model_path: str,
    num_samples: int = 10,
    batch_size: int = 2,
    num_latency_runs: int = 10,
    num_throughput_iterations: int = 5,
    device: str = 'auto'
):
    """
    Test VeCLIP latency and throughput benchmarks.
    
    Args:
        model_path: Path to VeCLIP checkpoint
        num_samples: Number of test samples
        batch_size: Batch size for throughput test
        num_latency_runs: Number of latency measurements
        num_throughput_iterations: Number of throughput iterations
        device: Device to use ('cuda', 'mps', 'cpu', or 'auto')
    """
    print("\n" + "="*70)
    print("VeCLIP BENCHMARK TEST")
    print("="*70 + "\n")
    
    # Auto-detect device
    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
            print("✓ Auto-detected: CUDA")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
            print("✓ Auto-detected: MPS (Apple Metal)")
        else:
            device = 'cpu'
            print("⚠ Auto-detected: CPU")
    else:
        print(f"Using device: {device}")
    
    # Load model
    try:
        model, processor = load_veclip_model(model_path)
        model = model.to(device).eval()
        print(f"✓ Model moved to {device}\n")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False
    
    # Prepare test data
    print(f"Preparing {num_samples} synthetic test samples...")
    try:
        test_data = prepare_synthetic_dataset(num_samples=num_samples, image_size=224)
        print("✓ Test data ready\n")
    except Exception as e:
        print(f"❌ Failed to prepare test data: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 1: Latency
    print("="*70)
    print("TEST 1: Latency Benchmark")
    print("="*70)
    try:
        latency_result = benchmark_latency(
            model,
            processor,
            test_data[0],
            num_runs=num_latency_runs,
            warmup=3,
            device=device
        )
        print(f"\n✓ Latency test passed!")
        print(f"  Mean latency: {latency_result['mean_ms']:.2f} ms")
        print(f"  Median latency: {latency_result['median_ms']:.2f} ms")
    except Exception as e:
        print(f"\n❌ Latency test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 2: Throughput
    print("\n" + "="*70)
    print("TEST 2: Throughput Benchmark")
    print("="*70)
    try:
        dataloader = create_dataloader(
            test_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0  # Use 0 to avoid multiprocessing issues in test
        )
        
        throughput_result = benchmark_throughput(
            model,
            processor,
            dataloader,
            num_iterations=num_throughput_iterations,
            warmup=2,
            device=device
        )
        print(f"\n✓ Throughput test passed!")
        print(f"  Throughput: {throughput_result['throughput_samples_per_sec']:.2f} samples/sec")
        print(f"  Completed: {throughput_result['actual_iterations']}/{throughput_result['requested_iterations']} iterations")
    except Exception as e:
        print(f"\n❌ Throughput test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED!")
    print("="*70 + "\n")
    
    return True


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Test VeCLIP latency and throughput benchmarks'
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
        help='Number of test samples'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=2,
        help='Batch size for throughput test'
    )
    parser.add_argument(
        '--num-latency-runs',
        type=int,
        default=10,
        help='Number of latency measurements'
    )
    parser.add_argument(
        '--num-throughput-iterations',
        type=int,
        default=5,
        help='Number of throughput iterations'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['cuda', 'mps', 'cpu', 'auto'],
        help='Device to use'
    )
    
    args = parser.parse_args()
    
    success = test_veclip_benchmarks(
        model_path=args.model_path,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_latency_runs=args.num_latency_runs,
        num_throughput_iterations=args.num_throughput_iterations,
        device=args.device
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

