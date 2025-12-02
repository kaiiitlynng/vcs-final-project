#!/usr/bin/env python3
"""
Benchmark utilities for measuring computational efficiency metrics.
Provides functions for throughput, latency, memory profiling, and GPU monitoring.
"""

import torch
import time
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Any, Optional
import pynvml


def benchmark_throughput(
    model,
    processor,
    dataloader,
    num_iterations: int = 100,
    warmup: int = 10,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """
    Measure throughput (samples/sec) for a model.

    Args:
        model: The model to benchmark
        processor: Processor for preparing inputs
        dataloader: DataLoader providing batches
        num_iterations: Number of iterations to run
        warmup: Number of warmup iterations
        device: Device to run on ('cuda' or 'cpu')

    Returns:
        Dictionary containing throughput metrics
    """
    model.eval()
    model = model.to(device)

    # Warmup
    print(f"  Warming up ({warmup} iterations)...")
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= warmup:
                break

            inputs = processor(
                images=batch['image'],
                text=batch['text'],
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            _ = model(**inputs)

    # Benchmark
    print(f"  Running benchmark ({num_iterations} iterations)...")
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()

    start_time = time.time()
    total_samples = 0
    actual_iterations = 0

    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader, total=num_iterations, desc="  Progress")):
            if i >= num_iterations:
                break

            inputs = processor(
                images=batch['image'],
                text=batch['text'],
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            _ = model(**inputs)

            total_samples += len(batch['image'])
            actual_iterations += 1

    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()

    end_time = time.time()
    duration = end_time - start_time
    throughput = total_samples / duration

    # Warn if we didn't complete all requested iterations
    if actual_iterations < num_iterations:
        print(f"    ⚠ Note: Only {actual_iterations}/{num_iterations} iterations completed (dataloader exhausted)")

    return {
        'throughput_samples_per_sec': throughput,
        'duration_sec': duration,
        'total_samples': total_samples,
        'actual_iterations': actual_iterations,
        'requested_iterations': num_iterations,
        'avg_batch_time_ms': (duration / actual_iterations) * 1000 if actual_iterations > 0 else 0
    }


def benchmark_latency(
    model,
    processor,
    sample_data: Dict[str, Any],
    num_runs: int = 1000,
    warmup: int = 10,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """
    Measure latency distribution for a model.

    Args:
        model: The model to benchmark
        processor: Processor for preparing inputs
        sample_data: Single sample with 'image' and 'text' keys
        num_runs: Number of runs to measure
        warmup: Number of warmup runs
        device: Device to run on

    Returns:
        Dictionary containing latency statistics
    """
    model.eval()
    model = model.to(device)

    # Warmup
    for _ in range(warmup):
        inputs = processor(
            images=sample_data['image'],
            text=sample_data['text'],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            _ = model(**inputs)

    # Measure latency
    latencies = []

    for _ in tqdm(range(num_runs), desc="  Measuring latency"):
        inputs = processor(
            images=sample_data['image'],
            text=sample_data['text'],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        if device == 'cuda':
            torch.cuda.synchronize()
        elif device == 'mps':
            torch.mps.synchronize()

        start = time.time()

        with torch.no_grad():
            _ = model(**inputs)

        if device == 'cuda':
            torch.cuda.synchronize()
        elif device == 'mps':
            torch.mps.synchronize()

        end = time.time()
        latencies.append((end - start) * 1000)  # Convert to ms

    latencies = np.array(latencies)

    return {
        'mean_ms': float(np.mean(latencies)),
        'std_ms': float(np.std(latencies)),
        'min_ms': float(np.min(latencies)),
        'max_ms': float(np.max(latencies)),
        'median_ms': float(np.median(latencies)),
        'p50_ms': float(np.percentile(latencies, 50)),
        'p95_ms': float(np.percentile(latencies, 95)),
        'p99_ms': float(np.percentile(latencies, 99)),
        'raw_latencies': latencies.tolist()
    }


def measure_memory_footprint(
    model,
    processor,
    sample_data: Dict[str, Any],
    device: str = 'cuda'
) -> Dict[str, Any]:
    """
    Measure GPU memory consumption for a model.

    Args:
        model: The model to benchmark
        processor: Processor for preparing inputs
        sample_data: Sample data with 'image' and 'text' keys
        device: Device to run on ('cuda', 'mps', or 'cpu')

    Returns:
        Dictionary containing memory metrics
    """
    if device not in ['cuda', 'mps']:
        return {'error': f'Memory profiling only available for CUDA and MPS devices (got: {device})'}

    model = model.to(device)

    # Reset and clear memory based on device
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    elif device == 'mps':
        torch.mps.empty_cache()

    # Baseline memory (model only)
    if device == 'cuda':
        baseline_mem = torch.cuda.memory_allocated() / 1024**3  # GB
    elif device == 'mps':
        baseline_mem = torch.mps.current_allocated_memory() / 1024**3  # GB

    # Forward pass memory
    inputs = processor(
        images=sample_data['image'],
        text=sample_data['text'],
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # Get memory stats based on device
    if device == 'cuda':
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3  # GB
        current_mem = torch.cuda.memory_allocated() / 1024**3  # GB
    elif device == 'mps':
        # MPS doesn't have peak tracking, use current as approximation
        current_mem = torch.mps.current_allocated_memory() / 1024**3  # GB
        peak_mem = current_mem  # Approximation

    return {
        'baseline_gb': baseline_mem,
        'peak_gb': peak_mem,
        'current_gb': current_mem,
        'activation_gb': peak_mem - baseline_mem,
        'input_size_gb': sum(v.element_size() * v.nelement() for v in inputs.values()) / 1024**3,
        'device': device
    }


def monitor_gpu_during_benchmark(
    duration_sec: float = 10.0,
    interval_sec: float = 0.1,
    device_id: int = 0
) -> Dict[str, List[float]]:
    """
    Monitor GPU metrics during a benchmark run.

    Args:
        duration_sec: How long to monitor
        interval_sec: Sampling interval
        device_id: GPU device ID

    Returns:
        Dictionary containing lists of metrics over time
    """
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)

    metrics = {
        'gpu_util_percent': [],
        'memory_used_gb': [],
        'memory_util_percent': [],
        'power_watts': [],
        'temperature_celsius': [],
        'timestamps': []
    }

    start_time = time.time()

    while time.time() - start_time < duration_sec:
        current_time = time.time() - start_time

        # GPU utilization
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        metrics['gpu_util_percent'].append(util.gpu)
        metrics['memory_util_percent'].append(util.memory)

        # Memory usage
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        metrics['memory_used_gb'].append(mem_info.used / 1024**3)

        # Power draw
        try:
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Watts
            metrics['power_watts'].append(power)
        except pynvml.NVMLError:
            metrics['power_watts'].append(None)

        # Temperature
        try:
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            metrics['temperature_celsius'].append(temp)
        except pynvml.NVMLError:
            metrics['temperature_celsius'].append(None)

        metrics['timestamps'].append(current_time)

        time.sleep(interval_sec)

    pynvml.nvmlShutdown()

    # Calculate statistics
    stats = {
        'avg_gpu_util': np.mean(metrics['gpu_util_percent']),
        'max_gpu_util': np.max(metrics['gpu_util_percent']),
        'avg_memory_gb': np.mean(metrics['memory_used_gb']),
        'max_memory_gb': np.max(metrics['memory_used_gb']),
        'avg_power_watts': np.mean([p for p in metrics['power_watts'] if p is not None]) if any(metrics['power_watts']) else None,
        'avg_temp_celsius': np.mean([t for t in metrics['temperature_celsius'] if t is not None]) if any(metrics['temperature_celsius']) else None,
        'raw_metrics': metrics
    }

    return stats


def profile_model_components(
    model,
    processor,
    sample_data: Dict[str, Any],
    device: str = 'cuda'
) -> Dict[str, float]:
    """
    Profile individual components of the model using PyTorch profiler.

    Args:
        model: The model to profile
        processor: Processor for preparing inputs
        sample_data: Sample data
        device: Device to run on

    Returns:
        Dictionary mapping component names to execution times
    """
    from torch.profiler import profile, ProfilerActivity

    model = model.to(device)
    model.eval()

    inputs = processor(
        images=sample_data['image'],
        text=sample_data['text'],
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Set profiler activities based on device
    if device == 'cuda':
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    else:
        # MPS and CPU both use CPU-only profiling
        activities = [ProfilerActivity.CPU]

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True
    ) as prof:
        with torch.no_grad():
            _ = model(**inputs)

    # Parse profiler results
    events = prof.key_averages()
    component_times = {}

    for evt in events:
        if evt.key:
            component_times[evt.key] = {
                'cpu_time_ms': evt.cpu_time_total / 1000,
                'cuda_time_ms': evt.cuda_time_total / 1000 if device == 'cuda' else 0,
                'self_cpu_time_ms': evt.self_cpu_time_total / 1000,
                'self_cuda_time_ms': evt.self_cuda_time_total / 1000 if device == 'cuda' else 0
            }

    return component_times


def get_gpu_info(device_id: int = 0) -> Dict[str, Any]:
    """
    Get GPU device information.

    Args:
        device_id: GPU device ID

    Returns:
        Dictionary containing GPU information
    """
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)

    info = {
        'name': pynvml.nvmlDeviceGetName(handle),
        'driver_version': pynvml.nvmlSystemGetDriverVersion(),
        'cuda_version': torch.version.cuda,
        'memory_total_gb': pynvml.nvmlDeviceGetMemoryInfo(handle).total / 1024**3,
        'compute_capability': '.'.join(map(str, torch.cuda.get_device_capability(device_id))),
        'multi_processor_count': pynvml.nvmlDeviceGetNumGpus() if hasattr(pynvml, 'nvmlDeviceGetNumGpus') else 'N/A'
    }

    pynvml.nvmlShutdown()
    return info


def count_parameters(model) -> Dict[str, int]:
    """
    Count model parameters.

    Args:
        model: The model to analyze

    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'total_parameters_millions': total_params / 1e6,
        'trainable_parameters_millions': trainable_params / 1e6
    }
