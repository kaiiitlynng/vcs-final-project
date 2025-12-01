# Computational Efficiency Benchmarking Guide: CLIP vs VeCLIP

## Overview
This guide provides a comprehensive methodology for benchmarking computational efficiency metrics (throughput, GPU utilization, memory usage, latency) when comparing CLIP and VeCLIP models.

---

## Table of Contents
1. [Environment Setup](#1-environment-setup)
2. [Model Preparation](#2-model-preparation)
3. [Benchmark Design](#3-benchmark-design)
4. [Instrumentation & Tooling](#4-instrumentation--tooling)
5. [Data Collection Methodology](#5-data-collection-methodology)
6. [Analysis & Comparison](#6-analysis--comparison)
7. [Advanced Profiling](#7-advanced-profiling)

---

## 1. Environment Setup

### 1.1 Create Isolated Conda Environment
```bash
# Create fresh environment
conda create -n veclip-benchmark python=3.9 -y
conda activate veclip-benchmark
```

### 1.2 Install Core Dependencies
```bash
# PyTorch with CUDA support (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Transformers and CLIP support
pip install transformers
pip install open-clip-torch
pip install datasets

# Benchmarking and profiling tools
pip install nvidia-ml-py3  # For GPU monitoring
pip install gpustat        # Human-readable GPU stats
pip install psutil         # CPU/memory monitoring
pip install py-cpuinfo     # CPU information
pip install pandas         # Data analysis
pip install matplotlib seaborn  # Visualization
pip install tqdm           # Progress bars
```

### 1.3 Clone VeCLIP Repository
```bash
cd ~/projects
git clone https://github.com/apple/ml-veclip
cd ml-veclip
pip install -r requirements.txt
```

### 1.4 Verify GPU Setup
```bash
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

---

## 2. Model Preparation

### 2.1 Load Standard CLIP Models (Hugging Face)
```python
from transformers import CLIPProcessor, CLIPModel
import torch

# Load CLIP variants
clip_models = {
    'clip-vit-base-patch16': CLIPModel.from_pretrained("openai/clip-vit-base-patch16"),
    'clip-vit-large-patch14': CLIPModel.from_pretrained("openai/clip-vit-large-patch14"),
}

clip_processors = {
    'clip-vit-base-patch16': CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16"),
    'clip-vit-large-patch14': CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14"),
}
```

### 2.2 Load VeCLIP Models
Follow the VeCLIP repository notebook (`load_veclip.ipynb`):

```python
# Download VeCLIP checkpoint (example for B/16 model)
# See: https://github.com/apple/ml-veclip for download links

from transformers import CLIPModel

# Load VeCLIP checkpoint (converted to HuggingFace format)
veclip_model = CLIPModel.from_pretrained("path/to/veclip_checkpoint")
veclip_processor = CLIPProcessor.from_pretrained("path/to/veclip_checkpoint")
```

### 2.3 Model Inventory & Comparison Matrix

| Model Name | Architecture | Resolution | Parameters | Source |
|------------|--------------|------------|------------|--------|
| CLIP-B/16 | ViT-B/16 | 224×224 | ~150M | Hugging Face |
| CLIP-L/14 | ViT-L/14 | 224×224 | ~428M | Hugging Face |
| VeCLIP-B/16 | ViT-B/16 | 224×224 | ~150M | VeCLIP Repo |
| VeCLIP-L/14 | ViT-L/14 | 224×224 | ~428M | VeCLIP Repo |
| VeCLIP-H/14 | ViT-H/14 | 336×336 | ~986M | VeCLIP Repo |

---

## 3. Benchmark Design

### 3.1 Key Efficiency Metrics

#### **Throughput Metrics**
- **Images/second**: Number of images processed per second
- **Samples/second**: Combined image-text pairs processed per second
- **Tokens/second**: For text encoding throughput

#### **Utilization Metrics**
- **GPU Utilization (%)**: Percentage of GPU compute being used
- **GPU Memory Utilization (%)**: Percentage of GPU memory in use
- **GPU Memory Bandwidth**: Memory transfer rates
- **CPU Utilization (%)**: CPU usage during processing

#### **Latency Metrics**
- **End-to-end latency**: Total time from input to output
- **Per-component latency**: Image encoder, text encoder, projection heads
- **Batch processing latency**: Time per batch at different batch sizes

#### **Resource Metrics**
- **Peak GPU memory (GB)**: Maximum GPU memory consumed
- **Average GPU memory (GB)**: Mean GPU memory during processing
- **FLOPs**: Floating point operations (theoretical)
- **MACs**: Multiply-accumulate operations

#### **Energy Metrics** (if available)
- **GPU Power Draw (W)**: Power consumption during inference
- **Energy per sample (J)**: Total energy per inference

### 3.2 Benchmark Scenarios

#### **Scenario A: Single Inference (Latency Focus)**
- Batch size = 1
- Warm-up runs to stabilize GPU state
- Measure latency distribution (min, max, mean, p50, p95, p99)

#### **Scenario B: Batch Inference (Throughput Focus)**
- Batch sizes: [1, 4, 8, 16, 32, 64, 128]
- Measure throughput scaling with batch size
- Identify optimal batch size for each model

#### **Scenario C: Mixed Precision Inference**
- Test FP32, FP16, and BF16 precision modes
- Compare speed vs accuracy trade-offs

#### **Scenario D: Multi-Modal Tasks**
- **Image-to-Text Retrieval**: Encode images, search text
- **Text-to-Image Retrieval**: Encode text, search images
- **Zero-shot Classification**: Encode images + text prompts

#### **Scenario E: Sequence Length Variation**
- Test text inputs of varying lengths (10, 30, 50, 77 tokens)
- Measure impact on throughput

---

## 4. Instrumentation & Tooling

### 4.1 PyTorch Profiler (Built-in)
```python
import torch
from torch.profiler import profile, record_function, ProfilerActivity

model = model.cuda()
model.eval()

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True
) as prof:
    with torch.no_grad():
        outputs = model(**inputs)

# Export results
prof.export_chrome_trace("trace.json")  # View in chrome://tracing
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

### 4.2 NVIDIA GPU Monitoring
```python
import pynvml
import time

def monitor_gpu(duration_sec=10, interval_sec=0.1):
    """Monitor GPU metrics during benchmark."""
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    metrics = {
        'util': [],
        'memory_used': [],
        'memory_total': [],
        'power': [],
        'temperature': []
    }

    start_time = time.time()
    while time.time() - start_time < duration_sec:
        # GPU utilization
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        metrics['util'].append(util.gpu)

        # Memory usage
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        metrics['memory_used'].append(mem_info.used / 1024**3)  # GB
        metrics['memory_total'].append(mem_info.total / 1024**3)  # GB

        # Power draw
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Watts
        metrics['power'].append(power)

        # Temperature
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        metrics['temperature'].append(temp)

        time.sleep(interval_sec)

    pynvml.nvmlShutdown()
    return metrics
```

### 4.3 Custom Throughput Benchmark
```python
import torch
import time
from tqdm import tqdm

def benchmark_throughput(model, processor, dataloader, num_iterations=100, warmup=10):
    """Measure throughput (samples/sec)."""
    model.eval()
    device = next(model.parameters()).device

    # Warmup
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= warmup:
                break
            inputs = processor(images=batch['image'], text=batch['text'], return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            _ = model(**inputs)

    # Benchmark
    torch.cuda.synchronize()
    start_time = time.time()
    total_samples = 0

    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader, total=num_iterations)):
            if i >= num_iterations:
                break

            inputs = processor(images=batch['image'], text=batch['text'], return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            _ = model(**inputs)

            total_samples += len(batch['image'])

    torch.cuda.synchronize()
    end_time = time.time()

    duration = end_time - start_time
    throughput = total_samples / duration

    return {
        'throughput': throughput,
        'duration': duration,
        'total_samples': total_samples
    }
```

### 4.4 Latency Distribution Benchmark
```python
import numpy as np

def benchmark_latency(model, processor, sample_data, num_runs=1000, warmup=10):
    """Measure latency distribution."""
    model.eval()
    device = next(model.parameters()).device

    # Warmup
    for _ in range(warmup):
        inputs = processor(images=sample_data['image'], text=sample_data['text'], return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            _ = model(**inputs)

    # Measure latency
    latencies = []

    for _ in tqdm(range(num_runs)):
        inputs = processor(images=sample_data['image'], text=sample_data['text'], return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        torch.cuda.synchronize()
        start = time.time()

        with torch.no_grad():
            _ = model(**inputs)

        torch.cuda.synchronize()
        end = time.time()

        latencies.append((end - start) * 1000)  # Convert to ms

    latencies = np.array(latencies)

    return {
        'mean': np.mean(latencies),
        'std': np.std(latencies),
        'min': np.min(latencies),
        'max': np.max(latencies),
        'p50': np.percentile(latencies, 50),
        'p95': np.percentile(latencies, 95),
        'p99': np.percentile(latencies, 99),
        'raw': latencies
    }
```

### 4.5 Memory Profiling
```python
import torch

def measure_memory_footprint(model, processor, sample_data):
    """Measure GPU memory consumption."""
    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    # Baseline memory (model only)
    baseline_mem = torch.cuda.memory_allocated() / 1024**3  # GB

    # Forward pass memory
    inputs = processor(images=sample_data['image'], text=sample_data['text'], return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    peak_mem = torch.cuda.max_memory_allocated() / 1024**3  # GB
    current_mem = torch.cuda.memory_allocated() / 1024**3  # GB

    return {
        'baseline_gb': baseline_mem,
        'peak_gb': peak_mem,
        'current_gb': current_mem,
        'activation_gb': peak_mem - baseline_mem
    }
```

---

## 5. Data Collection Methodology

### 5.1 Create Unified Benchmark Script

```python
#!/usr/bin/env python3
"""
Unified benchmark script for CLIP vs VeCLIP efficiency comparison.
"""

import torch
import json
import argparse
from datetime import datetime
from pathlib import Path
from datasets import load_dataset

class ModelBenchmarker:
    def __init__(self, model, processor, model_name, device='cuda'):
        self.model = model.to(device).eval()
        self.processor = processor
        self.model_name = model_name
        self.device = device
        self.results = {}

    def run_all_benchmarks(self, test_data, batch_sizes=[1, 8, 16, 32]):
        """Run complete benchmark suite."""
        print(f"\n{'='*60}")
        print(f"Benchmarking: {self.model_name}")
        print(f"{'='*60}\n")

        # 1. Latency benchmark (batch_size=1)
        print("1. Running latency benchmark...")
        self.results['latency'] = benchmark_latency(
            self.model, self.processor, test_data[0], num_runs=1000
        )

        # 2. Throughput benchmarks at different batch sizes
        print("2. Running throughput benchmarks...")
        self.results['throughput'] = {}
        for bs in batch_sizes:
            print(f"   - Batch size: {bs}")
            dataloader = create_dataloader(test_data, batch_size=bs)
            self.results['throughput'][bs] = benchmark_throughput(
                self.model, self.processor, dataloader, num_iterations=100
            )

        # 3. Memory profiling
        print("3. Running memory profiling...")
        self.results['memory'] = {}
        for bs in batch_sizes:
            sample = create_batch(test_data, batch_size=bs)
            self.results['memory'][bs] = measure_memory_footprint(
                self.model, self.processor, sample
            )

        # 4. Component-level profiling
        print("4. Running component-level profiling...")
        self.results['profiling'] = self.profile_components(test_data[0])

        return self.results

    def profile_components(self, sample_data):
        """Profile individual model components."""
        # Use PyTorch hooks to time each component
        timings = {}

        def hook_fn(name):
            def hook(module, input, output):
                torch.cuda.synchronize()
                if name not in timings:
                    timings[name] = []
            return hook

        # Register hooks
        hooks = []
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                hooks.append(module.register_forward_hook(hook_fn(name)))

        # Run inference
        inputs = self.processor(
            images=sample_data['image'],
            text=sample_data['text'],
            return_tensors="pt",
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            _ = self.model(**inputs)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        return timings

    def save_results(self, output_dir='./benchmark_results'):
        """Save benchmark results to JSON."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.model_name}_{timestamp}.json"

        with open(output_path / filename, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)

        print(f"\nResults saved to: {output_path / filename}")
```

### 5.2 Test Data Preparation

```python
from datasets import load_dataset
from torch.utils.data import DataLoader

def prepare_benchmark_data(dataset_name='coco', num_samples=1000):
    """Prepare standardized test data."""

    # Option 1: COCO dataset
    if dataset_name == 'coco':
        dataset = load_dataset('HuggingFaceM4/COCO', split=f'train[:{num_samples}]')

    # Option 2: Flickr30k
    elif dataset_name == 'flickr30k':
        dataset = load_dataset('nlphuji/flickr30k', split=f'test[:{num_samples}]')

    # Option 3: Custom synthetic data (for controlled testing)
    else:
        from PIL import Image
        import numpy as np

        dataset = []
        for i in range(num_samples):
            # Generate random image
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)

            # Generate random caption
            text = f"A photo of object {i % 100}"

            dataset.append({'image': img, 'text': text})

    return dataset

def create_dataloader(dataset, batch_size=8, num_workers=4):
    """Create DataLoader for benchmarking."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
```

### 5.3 Complete Benchmark Execution

```python
def main():
    # Prepare test data
    test_data = prepare_benchmark_data(dataset_name='coco', num_samples=1000)

    # Define models to benchmark
    models_to_test = [
        ('clip-vit-base-patch16', 'openai/clip-vit-base-patch16'),
        ('clip-vit-large-patch14', 'openai/clip-vit-large-patch14'),
        ('veclip-base-patch16', 'path/to/veclip-b16'),
        ('veclip-large-patch14', 'path/to/veclip-l14'),
    ]

    all_results = {}

    for model_name, model_path in models_to_test:
        # Load model
        model = CLIPModel.from_pretrained(model_path)
        processor = CLIPProcessor.from_pretrained(model_path)

        # Run benchmarks
        benchmarker = ModelBenchmarker(model, processor, model_name)
        results = benchmarker.run_all_benchmarks(
            test_data,
            batch_sizes=[1, 4, 8, 16, 32, 64]
        )

        # Save individual results
        benchmarker.save_results()

        all_results[model_name] = results

        # Clean up
        del model, processor
        torch.cuda.empty_cache()

    # Save combined results
    with open('benchmark_results/combined_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print("\n✓ All benchmarks completed!")

if __name__ == '__main__':
    main()
```

---

## 6. Analysis & Comparison

### 6.1 Generate Comparison Report

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

def analyze_results(results_dir='./benchmark_results'):
    """Analyze and compare benchmark results."""

    # Load all result files
    results = {}
    for result_file in Path(results_dir).glob('*.json'):
        with open(result_file) as f:
            model_name = result_file.stem.split('_')[0]
            results[model_name] = json.load(f)

    # Create comparison DataFrames
    latency_df = pd.DataFrame({
        model: {
            'Mean (ms)': data['latency']['mean'],
            'P50 (ms)': data['latency']['p50'],
            'P95 (ms)': data['latency']['p95'],
            'P99 (ms)': data['latency']['p99'],
        }
        for model, data in results.items()
    }).T

    throughput_df = pd.DataFrame({
        model: {
            f'BS={bs}': data['throughput'][str(bs)]['throughput']
            for bs in [1, 8, 16, 32]
        }
        for model, data in results.items()
    }).T

    memory_df = pd.DataFrame({
        model: {
            f'BS={bs}': data['memory'][str(bs)]['peak_gb']
            for bs in [1, 8, 16, 32]
        }
        for model, data in results.items()
    }).T

    return latency_df, throughput_df, memory_df

def plot_comparisons(latency_df, throughput_df, memory_df):
    """Generate comparison visualizations."""

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Latency comparison
    latency_df[['Mean (ms)', 'P95 (ms)', 'P99 (ms)']].plot(
        kind='bar', ax=axes[0, 0]
    )
    axes[0, 0].set_title('Latency Comparison (Lower is Better)')
    axes[0, 0].set_ylabel('Latency (ms)')
    axes[0, 0].legend(['Mean', 'P95', 'P99'])

    # 2. Throughput scaling
    throughput_df.T.plot(kind='line', marker='o', ax=axes[0, 1])
    axes[0, 1].set_title('Throughput Scaling (Higher is Better)')
    axes[0, 1].set_xlabel('Batch Size')
    axes[0, 1].set_ylabel('Throughput (samples/sec)')

    # 3. Memory usage
    memory_df.T.plot(kind='line', marker='s', ax=axes[1, 0])
    axes[1, 0].set_title('GPU Memory Usage')
    axes[1, 0].set_xlabel('Batch Size')
    axes[1, 0].set_ylabel('Peak Memory (GB)')

    # 4. Efficiency score (throughput / memory)
    efficiency = throughput_df.div(memory_df)
    efficiency.T.plot(kind='line', marker='^', ax=axes[1, 1])
    axes[1, 1].set_title('Efficiency Score (Throughput/Memory)')
    axes[1, 1].set_xlabel('Batch Size')
    axes[1, 1].set_ylabel('Efficiency (samples/sec/GB)')

    plt.tight_layout()
    plt.savefig('benchmark_results/comparison_plots.png', dpi=300)
    print("Plots saved to: benchmark_results/comparison_plots.png")
```

### 6.2 Statistical Analysis

```python
import scipy.stats as stats

def statistical_comparison(clip_latencies, veclip_latencies):
    """Perform statistical tests to compare models."""

    # T-test for mean difference
    t_stat, p_value = stats.ttest_ind(clip_latencies, veclip_latencies)

    # Effect size (Cohen's d)
    mean_diff = np.mean(clip_latencies) - np.mean(veclip_latencies)
    pooled_std = np.sqrt((np.std(clip_latencies)**2 + np.std(veclip_latencies)**2) / 2)
    cohens_d = mean_diff / pooled_std

    # Mann-Whitney U test (non-parametric)
    u_stat, u_pvalue = stats.mannwhitneyu(clip_latencies, veclip_latencies)

    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'cohens_d': cohens_d,
        'significant': p_value < 0.05,
        'mann_whitney_u': u_stat,
        'mann_whitney_p': u_pvalue
    }
```

### 6.3 Generate Summary Report

```python
def generate_summary_report(results):
    """Generate markdown summary report."""

    report = f"""
# CLIP vs VeCLIP Efficiency Benchmark Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Executive Summary

### Key Findings

| Metric | CLIP-B/16 | VeCLIP-B/16 | Difference | Winner |
|--------|-----------|-------------|------------|--------|
| Mean Latency (ms) | {results['clip-b16']['latency']['mean']:.2f} | {results['veclip-b16']['latency']['mean']:.2f} | {abs(results['clip-b16']['latency']['mean'] - results['veclip-b16']['latency']['mean']):.2f} | {'CLIP' if results['clip-b16']['latency']['mean'] < results['veclip-b16']['latency']['mean'] else 'VeCLIP'} |
| Peak Throughput (samples/s) | {max(results['clip-b16']['throughput'].values()):.2f} | {max(results['veclip-b16']['throughput'].values()):.2f} | {abs(max(results['clip-b16']['throughput'].values()) - max(results['veclip-b16']['throughput'].values())):.2f} | {'CLIP' if max(results['clip-b16']['throughput'].values()) > max(results['veclip-b16']['throughput'].values()) else 'VeCLIP'} |
| Peak Memory (GB) | {max(results['clip-b16']['memory'].values()):.2f} | {max(results['veclip-b16']['memory'].values()):.2f} | {abs(max(results['clip-b16']['memory'].values()) - max(results['veclip-b16']['memory'].values())):.2f} | {'CLIP' if max(results['clip-b16']['memory'].values()) < max(results['veclip-b16']['memory'].values()) else 'VeCLIP'} |

## Detailed Results

[Include detailed tables and analysis here]

## Recommendations

Based on the benchmark results:
- For latency-critical applications: [Recommendation]
- For high-throughput scenarios: [Recommendation]
- For memory-constrained environments: [Recommendation]
"""

    with open('benchmark_results/SUMMARY_REPORT.md', 'w') as f:
        f.write(report)

    print("Summary report saved to: benchmark_results/SUMMARY_REPORT.md")
```

---

## 7. Advanced Profiling

### 7.1 FLOPs Analysis

```python
from fvcore.nn import FlopCountAnalysis

def count_flops(model, sample_input):
    """Count FLOPs for model."""
    flops = FlopCountAnalysis(model, sample_input)
    total_flops = flops.total()

    print(f"Total FLOPs: {total_flops / 1e9:.2f} GFLOPs")
    print("\nFLOPs by module:")
    print(flops.by_module())

    return total_flops
```

### 7.2 NVIDIA Nsight Systems Profiling

```bash
# Profile with Nsight Systems
nsys profile \
    --trace=cuda,nvtx,osrt \
    --output=veclip_profile \
    --force-overwrite=true \
    python benchmark_script.py

# View results
nsys-ui veclip_profile.nsys-rep
```

### 7.3 TensorBoard Profiling

```python
import torch.profiler

def tensorboard_profile(model, inputs, log_dir='./logs'):
    """Profile with TensorBoard visualization."""

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(log_dir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:
        for _ in range(10):
            model(**inputs)
            prof.step()

    print(f"TensorBoard logs saved to: {log_dir}")
    print(f"View with: tensorboard --logdir={log_dir}")
```

---

## 8. Gates Cluster Specific Considerations

### 8.1 SLURM Job Script Template

```bash
#!/bin/bash
#SBATCH --job-name=clip_veclip_benchmark
#SBATCH --output=logs/benchmark_%j.out
#SBATCH --error=logs/benchmark_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00

# Load modules
module load cuda/11.8
module load python/3.9

# Activate environment
source ~/.bashrc
conda activate veclip-benchmark

# Run benchmark
python benchmark_script.py \
    --model clip-vit-base-patch16 \
    --output-dir ./results/${SLURM_JOB_ID} \
    --batch-sizes 1,8,16,32,64 \
    --num-iterations 1000

# Save GPU info
nvidia-smi > results/${SLURM_JOB_ID}/gpu_info.txt
```

### 8.2 Multi-GPU Benchmarking

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

def setup_distributed():
    """Setup for multi-GPU benchmarking."""
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank

def benchmark_distributed(model, dataloader, local_rank):
    """Benchmark with multiple GPUs."""
    model = model.to(local_rank)
    model = DistributedDataParallel(model, device_ids=[local_rank])

    # Run benchmark
    # ... (similar to single-GPU benchmark)
```

---

## 9. Best Practices & Tips

### 9.1 Reproducibility Checklist
- [ ] Fix random seeds (`torch.manual_seed()`, `np.random.seed()`)
- [ ] Use deterministic algorithms (`torch.use_deterministic_algorithms(True)`)
- [ ] Document GPU model, CUDA version, PyTorch version
- [ ] Use same test data across all models
- [ ] Run multiple trials and report confidence intervals
- [ ] Control for GPU temperature (cool-down periods between runs)

### 9.2 Common Pitfalls
- **Cold start effects**: Always use warmup runs
- **GPU throttling**: Monitor temperature, add delays between benchmarks
- **Background processes**: Ensure clean GPU state between runs
- **Batch size effects**: Test across multiple batch sizes
- **Mixed precision**: Test FP32 and FP16 separately

### 9.3 Validation Steps
1. Verify model outputs are identical (within numerical precision)
2. Check that accuracy metrics match published results
3. Compare against baseline CLIP numbers from literature
4. Sanity check: Larger models should have lower throughput

---

## 10. Next Steps

1. **Start with single model**: Validate your benchmark pipeline with one CLIP model
2. **Add VeCLIP**: Integrate VeCLIP once pipeline is stable
3. **Scale up**: Run full benchmark suite across all models and batch sizes
4. **Analyze bottlenecks**: Use profiling to identify specific components causing differences
5. **Iterate**: If VeCLIP shows efficiency issues, profile deeper to find root causes

---

## References

- [VeCLIP Repository](https://github.com/apple/ml-veclip)
- [OpenCLIP Benchmarks](https://github.com/mlfoundations/open_clip)
- [PyTorch Profiler Tutorial](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [NVIDIA Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)

---

**Good luck with your benchmarking! 🚀**
