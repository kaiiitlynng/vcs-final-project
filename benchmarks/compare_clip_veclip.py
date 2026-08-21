#!/usr/bin/env python3
"""
Compare CLIP vs VeCLIP results per dataset.
Generates visualizations for latency, throughput, memory usage, and component profiling.
Results are compared per dataset within each phase (base/large), not across datasets or phases.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import re

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 10


def extract_dataset_from_filename(filename: str) -> str:
    """Extract dataset name from filename."""
    # Pattern: MODEL_dataset.json
    match = re.search(r'_(coco|flickr30k|imagenet|synthetic)\.json$', filename)
    if match:
        return match.group(1)
    return None


def load_results_by_dataset(results_dir: Path, phase: str) -> Dict[str, Dict[str, Any]]:
    """
    Load results organized by dataset.
    
    Returns:
        Dict mapping dataset -> model_name -> results
    """
    results_by_dataset = defaultdict(dict)
    
    # Find all JSON files (excluding combined files)
    json_files = [f for f in results_dir.glob('*.json') 
                  if 'combined' not in f.name.lower()]
    
    for json_file in json_files:
        dataset = extract_dataset_from_filename(json_file.name)
        if not dataset:
            continue
            
        with open(json_file) as f:
            data = json.load(f)
            model_name = data.get('model_name', json_file.stem)
            results_by_dataset[dataset][model_name] = data
    
    return dict(results_by_dataset)


def get_model_pair(model_names: List[str], phase: str) -> Tuple[str, str]:
    """Identify CLIP and VeCLIP model names."""
    clip_model = None
    veclip_model = None
    
    if phase == "base":
        for name in model_names:
            if "CLIP-B-16" in name or "clip-b-16" in name.lower():
                clip_model = name
            elif "veclip" in name.lower():
                veclip_model = name
    elif phase == "large":
        for name in model_names:
            if "CLIP-L-14" in name or "clip-l-14" in name.lower():
                clip_model = name
            elif "vecapdfn" in name.lower() or "veclip" in name.lower():
                veclip_model = name
    
    return clip_model, veclip_model


def plot_latency_comparison(clip_data: Dict, veclip_data: Dict, dataset: str, 
                           phase: str, output_dir: Path):
    """Plot latency comparison between CLIP and VeCLIP."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    clip_lat = clip_data['benchmarks']['latency']
    veclip_lat = veclip_data['benchmarks']['latency']
    
    # 1. Mean and Median comparison
    metrics = ['mean_ms', 'median_ms', 'p95_ms', 'p99_ms']
    metric_labels = ['Mean', 'Median', 'P95', 'P99']
    clip_values = [clip_lat[m] for m in metrics]
    veclip_values = [veclip_lat[m] for m in metrics]
    
    x = np.arange(len(metric_labels))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, clip_values, width, label='CLIP', color='#2E86AB', alpha=0.8)
    axes[0, 0].bar(x + width/2, veclip_values, width, label='VeCLIP', color='#A23B72', alpha=0.8)
    axes[0, 0].set_xlabel('Metric', fontsize=12)
    axes[0, 0].set_ylabel('Latency (ms)', fontsize=12)
    axes[0, 0].set_title('Latency Metrics Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(metric_labels)
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (c, v) in enumerate(zip(clip_values, veclip_values)):
        axes[0, 0].text(i - width/2, c, f'{c:.1f}', ha='center', va='bottom', fontsize=9)
        axes[0, 0].text(i + width/2, v, f'{v:.1f}', ha='center', va='bottom', fontsize=9)
    
    # 2. Latency distribution (box plot)
    clip_raw = clip_data['benchmarks']['latency']['raw_latencies']
    veclip_raw = veclip_data['benchmarks']['latency']['raw_latencies']
    
    box_data = [clip_raw, veclip_raw]
    bp = axes[0, 1].boxplot(box_data, patch_artist=True)
    axes[0, 1].set_xticklabels(['CLIP', 'VeCLIP'])
    bp['boxes'][0].set_facecolor('#2E86AB')
    bp['boxes'][1].set_facecolor('#A23B72')
    axes[0, 1].set_ylabel('Latency (ms)', fontsize=12)
    axes[0, 1].set_title('Latency Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # 3. Latency histogram
    axes[1, 0].hist(clip_raw, bins=50, alpha=0.6, label='CLIP', color='#2E86AB', density=True)
    axes[1, 0].hist(veclip_raw, bins=50, alpha=0.6, label='VeCLIP', color='#A23B72', density=True)
    axes[1, 0].set_xlabel('Latency (ms)', fontsize=12)
    axes[1, 0].set_ylabel('Density', fontsize=12)
    axes[1, 0].set_title('Latency Distribution Histogram', fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # 4. Speedup comparison
    speedup = {
        'Mean': clip_lat['mean_ms'] / veclip_lat['mean_ms'],
        'Median': clip_lat['median_ms'] / veclip_lat['median_ms'],
        'P95': clip_lat['p95_ms'] / veclip_lat['p95_ms'],
        'P99': clip_lat['p99_ms'] / veclip_lat['p99_ms'],
    }
    
    colors = ['green' if v > 1 else 'red' for v in speedup.values()]
    bars = axes[1, 1].bar(speedup.keys(), speedup.values(), color=colors, alpha=0.7)
    axes[1, 1].axhline(y=1, color='black', linestyle='--', linewidth=1)
    axes[1, 1].set_ylabel('Speedup (CLIP/VeCLIP)', fontsize=12)
    axes[1, 1].set_title('Speedup Factor (Higher is Better)', fontsize=14, fontweight='bold')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, speedup.values()):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.2f}x', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle(f'Latency Comparison: {dataset.upper()} ({phase.upper()})', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_file = output_dir / f'latency_{phase}_{dataset}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def plot_throughput_comparison(clip_data: Dict, veclip_data: Dict, dataset: str,
                               phase: str, output_dir: Path):
    """Plot throughput comparison between CLIP and VeCLIP."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    clip_tp = clip_data['benchmarks']['throughput']
    veclip_tp = veclip_data['benchmarks']['throughput']
    
    # Extract batch sizes and throughput values
    batch_sizes = sorted([int(bs) for bs in clip_tp.keys()])
    clip_throughputs = [clip_tp[str(bs)]['throughput_samples_per_sec'] for bs in batch_sizes]
    veclip_throughputs = [veclip_tp[str(bs)]['throughput_samples_per_sec'] for bs in batch_sizes]
    
    # 1. Throughput scaling
    axes[0].plot(batch_sizes, clip_throughputs, marker='o', linewidth=2, 
                label='CLIP', color='#2E86AB', markersize=8)
    axes[0].plot(batch_sizes, veclip_throughputs, marker='s', linewidth=2,
                label='VeCLIP', color='#A23B72', markersize=8)
    axes[0].set_xlabel('Batch Size', fontsize=12)
    axes[0].set_ylabel('Throughput (samples/sec)', fontsize=12)
    axes[0].set_title('Throughput Scaling', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_xticks(batch_sizes)
    
    # Add value labels
    for bs, ct, vt in zip(batch_sizes, clip_throughputs, veclip_throughputs):
        axes[0].text(bs, ct, f'{ct:.2f}', ha='center', va='bottom', fontsize=9)
        axes[0].text(bs, vt, f'{vt:.2f}', ha='center', va='top', fontsize=9)
    
    # 2. Throughput speedup
    speedup = [c / v if v > 0 else 0 for c, v in zip(clip_throughputs, veclip_throughputs)]
    colors = ['green' if s > 1 else 'red' for s in speedup]
    bars = axes[1].bar(range(len(batch_sizes)), speedup, color=colors, alpha=0.7)
    axes[1].axhline(y=1, color='black', linestyle='--', linewidth=1)
    axes[1].set_xlabel('Batch Size', fontsize=12)
    axes[1].set_ylabel('Speedup (CLIP/VeCLIP)', fontsize=12)
    axes[1].set_title('Throughput Speedup Factor', fontsize=14, fontweight='bold')
    axes[1].set_xticks(range(len(batch_sizes)))
    axes[1].set_xticklabels(batch_sizes)
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val, bs in zip(bars, speedup, batch_sizes):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}x', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle(f'Throughput Comparison: {dataset.upper()} ({phase.upper()})',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = output_dir / f'throughput_{phase}_{dataset}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def plot_memory_comparison(clip_data: Dict, veclip_data: Dict, dataset: str,
                           phase: str, output_dir: Path):
    """Plot memory usage comparison between CLIP and VeCLIP."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    clip_mem = clip_data['benchmarks']['memory']
    veclip_mem = veclip_data['benchmarks']['memory']
    
    # Extract batch sizes and memory values
    batch_sizes = sorted([int(bs) for bs in clip_mem.keys()])
    clip_peak = [clip_mem[str(bs)]['peak_gb'] for bs in batch_sizes]
    veclip_peak = [veclip_mem[str(bs)]['peak_gb'] for bs in batch_sizes]
    clip_baseline = [clip_mem[str(bs)]['baseline_gb'] for bs in batch_sizes]
    veclip_baseline = [veclip_mem[str(bs)]['baseline_gb'] for bs in batch_sizes]
    
    # 1. Peak memory usage
    x = np.arange(len(batch_sizes))
    width = 0.35
    
    axes[0].bar(x - width/2, clip_peak, width, label='CLIP (Peak)', color='#2E86AB', alpha=0.8)
    axes[0].bar(x + width/2, veclip_peak, width, label='VeCLIP (Peak)', color='#A23B72', alpha=0.8)
    axes[0].set_xlabel('Batch Size', fontsize=12)
    axes[0].set_ylabel('Memory (GB)', fontsize=12)
    axes[0].set_title('Peak Memory Usage', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(batch_sizes)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (c, v) in enumerate(zip(clip_peak, veclip_peak)):
        axes[0].text(i - width/2, c, f'{c:.3f}', ha='center', va='bottom', fontsize=9)
        axes[0].text(i + width/2, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 2. Memory efficiency (throughput per GB)
    clip_tp = clip_data['benchmarks']['throughput']
    veclip_tp = veclip_data['benchmarks']['throughput']
    
    clip_efficiency = [clip_tp[str(bs)]['throughput_samples_per_sec'] / clip_peak[i] 
                       for i, bs in enumerate(batch_sizes)]
    veclip_efficiency = [veclip_tp[str(bs)]['throughput_samples_per_sec'] / veclip_peak[i]
                        for i, bs in enumerate(batch_sizes)]
    
    axes[1].plot(batch_sizes, clip_efficiency, marker='o', linewidth=2,
                label='CLIP', color='#2E86AB', markersize=8)
    axes[1].plot(batch_sizes, veclip_efficiency, marker='s', linewidth=2,
                label='VeCLIP', color='#A23B72', markersize=8)
    axes[1].set_xlabel('Batch Size', fontsize=12)
    axes[1].set_ylabel('Efficiency (samples/sec/GB)', fontsize=12)
    axes[1].set_title('Memory Efficiency', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_xticks(batch_sizes)
    
    plt.suptitle(f'Memory Usage Comparison: {dataset.upper()} ({phase.upper()})',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = output_dir / f'memory_{phase}_{dataset}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def plot_component_profiling(clip_data: Dict, veclip_data: Dict, dataset: str,
                             phase: str, output_dir: Path, top_n: int = 15):
    """Plot component profiling comparison."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    
    clip_prof = clip_data['benchmarks'].get('component_profiling', {})
    veclip_prof = veclip_data['benchmarks'].get('component_profiling', {})
    
    if not clip_prof or not veclip_prof:
        print(f"  ⚠ Warning: Component profiling data not available for {dataset}")
        plt.close()
        return
    
    # Extract top components by CPU time
    clip_components = sorted(clip_prof.items(), 
                            key=lambda x: x[1].get('cpu_time_ms', 0), 
                            reverse=True)[:top_n]
    veclip_components = sorted(veclip_prof.items(),
                              key=lambda x: x[1].get('cpu_time_ms', 0),
                              reverse=True)[:top_n]
    
    # Get all unique components
    all_components = set([c[0] for c in clip_components] + [c[0] for c in veclip_components])
    component_dict = {c: {'clip': 0, 'veclip': 0} for c in all_components}
    
    for comp, data in clip_components:
        if comp in component_dict:
            component_dict[comp]['clip'] = data.get('cpu_time_ms', 0)
    
    for comp, data in veclip_components:
        if comp in component_dict:
            component_dict[comp]['veclip'] = data.get('cpu_time_ms', 0)
    
    # Sort by total time
    sorted_components = sorted(component_dict.items(),
                              key=lambda x: x[1]['clip'] + x[1]['veclip'],
                              reverse=True)[:top_n]
    
    components = [c[0] for c in sorted_components]
    clip_times = [component_dict[c]['clip'] for c in components]
    veclip_times = [component_dict[c]['veclip'] for c in components]
    
    # 1. Horizontal bar chart comparison
    y_pos = np.arange(len(components))
    width = 0.35
    
    axes[0].barh(y_pos - width/2, clip_times, width, label='CLIP', color='#2E86AB', alpha=0.8)
    axes[0].barh(y_pos + width/2, veclip_times, width, label='VeCLIP', color='#A23B72', alpha=0.8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([c.replace('aten::', '') for c in components], fontsize=9)
    axes[0].set_xlabel('CPU Time (ms)', fontsize=12)
    axes[0].set_title('Top Components by CPU Time', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(axis='x', alpha=0.3)
    axes[0].invert_yaxis()
    
    # 2. Stacked area or grouped comparison
    x = np.arange(len(components))
    axes[1].bar(x - width/2, clip_times, width, label='CLIP', color='#2E86AB', alpha=0.8)
    axes[1].bar(x + width/2, veclip_times, width, label='VeCLIP', color='#A23B72', alpha=0.8)
    axes[1].set_xlabel('Component', fontsize=12)
    axes[1].set_ylabel('CPU Time (ms)', fontsize=12)
    axes[1].set_title('Component Time Comparison', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c.replace('aten::', '')[:20] for c in components], 
                           rotation=45, ha='right', fontsize=8)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.suptitle(f'Component Profiling: {dataset.upper()} ({phase.upper()})',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_file = output_dir / f'component_profiling_{phase}_{dataset}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def plot_mean_latency_comparison(base_results: Dict, large_results: Dict, output_dir: Path):
    """Plot mean latency comparison across all datasets for both base and large phases."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Define dataset order
    datasets = ['coco', 'flickr30k', 'imagenet', 'synthetic']
    dataset_labels = ['COCO', 'Flickr30k', 'ImageNet', 'Synthetic']
    
    # Collect data for base phase
    base_clip_values = []
    base_veclip_values = []
    
    for dataset in datasets:
        if dataset in base_results:
            models = base_results[dataset]
            clip_model, veclip_model = get_model_pair(list(models.keys()), "base")
            
            if clip_model and veclip_model:
                clip_mean = models[clip_model]['benchmarks']['latency']['mean_ms']
                veclip_mean = models[veclip_model]['benchmarks']['latency']['mean_ms']
                base_clip_values.append(clip_mean)
                base_veclip_values.append(veclip_mean)
            else:
                base_clip_values.append(0)
                base_veclip_values.append(0)
        else:
            base_clip_values.append(0)
            base_veclip_values.append(0)
    
    # Collect data for large phase
    large_clip_values = []
    large_veclip_values = []
    
    for dataset in datasets:
        if dataset in large_results:
            models = large_results[dataset]
            clip_model, veclip_model = get_model_pair(list(models.keys()), "large")
            
            if clip_model and veclip_model:
                clip_mean = models[clip_model]['benchmarks']['latency']['mean_ms']
                veclip_mean = models[veclip_model]['benchmarks']['latency']['mean_ms']
                large_clip_values.append(clip_mean)
                large_veclip_values.append(veclip_mean)
            else:
                large_clip_values.append(0)
                large_veclip_values.append(0)
        else:
            large_clip_values.append(0)
            large_veclip_values.append(0)
    
    # Plot base phase
    x = np.arange(len(dataset_labels))
    width = 0.35
    
    bars1 = axes[0].bar(x - width/2, base_clip_values, width, label='CLIP', 
                       color='#2E86AB', alpha=0.8)
    bars2 = axes[0].bar(x + width/2, base_veclip_values, width, label='VeCLIP', 
                       color='#A23B72', alpha=0.8)
    
    axes[0].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Mean Latency (ms)', fontsize=12, fontweight='bold')
    axes[0].set_title('Base Models (CLIP-B-16 vs VeCLIP-B-16)', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dataset_labels)
    axes[0].legend(fontsize=11)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars for base
    for i, (c, v) in enumerate(zip(base_clip_values, base_veclip_values)):
        if c > 0:
            axes[0].text(i - width/2, c, f'{c:.1f}', ha='center', va='bottom', 
                        fontsize=9, fontweight='bold')
        if v > 0:
            axes[0].text(i + width/2, v, f'{v:.1f}', ha='center', va='bottom', 
                        fontsize=9, fontweight='bold')
    
    # Plot large phase
    bars3 = axes[1].bar(x - width/2, large_clip_values, width, label='CLIP', 
                       color='#2E86AB', alpha=0.8)
    bars4 = axes[1].bar(x + width/2, large_veclip_values, width, label='VeCLIP', 
                       color='#A23B72', alpha=0.8)
    
    axes[1].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Mean Latency (ms)', fontsize=12, fontweight='bold')
    axes[1].set_title('Large Models (CLIP-L-14 vs VeCLIP-L-14)', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dataset_labels)
    axes[1].legend(fontsize=11)
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars for large
    for i, (c, v) in enumerate(zip(large_clip_values, large_veclip_values)):
        if c > 0:
            axes[1].text(i - width/2, c, f'{c:.1f}', ha='center', va='bottom', 
                        fontsize=9, fontweight='bold')
        if v > 0:
            axes[1].text(i + width/2, v, f'{v:.1f}', ha='center', va='bottom', 
                        fontsize=9, fontweight='bold')
    
    plt.suptitle('Mean Latency Comparison: CLIP vs VeCLIP Across Datasets', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = output_dir / 'mean_latency_comparison_all_datasets.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def generate_comparison_report(results_by_dataset: Dict, phase: str, output_dir: Path):
    """Generate a summary report comparing CLIP vs VeCLIP."""
    report_lines = [f"# CLIP vs VeCLIP Comparison Report - {phase.upper()}\n"]
    report_lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    for dataset, models in results_by_dataset.items():
        clip_model, veclip_model = get_model_pair(list(models.keys()), phase)
        
        if not clip_model or not veclip_model:
            continue
        
        clip_data = models[clip_model]
        veclip_data = models[veclip_model]
        
        report_lines.append(f"## {dataset.upper()}\n\n")
        
        # Latency comparison
        clip_lat = clip_data['benchmarks']['latency']
        veclip_lat = veclip_data['benchmarks']['latency']
        
        report_lines.append("### Latency (ms)\n\n")
        report_lines.append("| Metric | CLIP | VeCLIP | Speedup |\n")
        report_lines.append("|--------|------|--------|----------|\n")
        
        for metric in ['mean_ms', 'median_ms', 'p95_ms', 'p99_ms']:
            c_val = clip_lat[metric]
            v_val = veclip_lat[metric]
            speedup = c_val / v_val if v_val > 0 else 0
            metric_name = metric.replace('_ms', '').replace('_', ' ').title()
            report_lines.append(f"| {metric_name} | {c_val:.2f} | {v_val:.2f} | {speedup:.2f}x |\n")
        
        report_lines.append("\n")
        
        # Throughput comparison
        report_lines.append("### Throughput (samples/sec)\n\n")
        report_lines.append("| Batch Size | CLIP | VeCLIP | Speedup |\n")
        report_lines.append("|------------|------|--------|----------|\n")
        
        clip_tp = clip_data['benchmarks']['throughput']
        veclip_tp = veclip_data['benchmarks']['throughput']
        batch_sizes = sorted([int(bs) for bs in clip_tp.keys()])
        
        for bs in batch_sizes:
            c_val = clip_tp[str(bs)]['throughput_samples_per_sec']
            v_val = veclip_tp[str(bs)]['throughput_samples_per_sec']
            speedup = c_val / v_val if v_val > 0 else 0
            report_lines.append(f"| {bs} | {c_val:.2f} | {v_val:.2f} | {speedup:.2f}x |\n")
        
        report_lines.append("\n")
        
        # Memory comparison
        report_lines.append("### Memory Usage (GB)\n\n")
        report_lines.append("| Batch Size | CLIP (Peak) | VeCLIP (Peak) |\n")
        report_lines.append("|------------|-------------|---------------|\n")
        
        clip_mem = clip_data['benchmarks']['memory']
        veclip_mem = veclip_data['benchmarks']['memory']
        
        for bs in batch_sizes:
            c_val = clip_mem[str(bs)]['peak_gb']
            v_val = veclip_mem[str(bs)]['peak_gb']
            report_lines.append(f"| {bs} | {c_val:.3f} | {v_val:.3f} |\n")
        
        report_lines.append("\n---\n\n")
    
    report_path = output_dir / f'comparison_report_{phase}.md'
    with open(report_path, 'w') as f:
        f.writelines(report_lines)
    print(f"  ✓ Saved: {report_path.name}")


def main():
    parser = argparse.ArgumentParser(
        description='Compare CLIP vs VeCLIP results per dataset'
    )
    
    parser.add_argument(
        '--base-dir',
        type=str,
        default='benchmarks/results/phase1_base',
        help='Directory containing phase1_base results'
    )
    parser.add_argument(
        '--large-dir',
        type=str,
        default='benchmarks/results/phase1_large',
        help='Directory containing phase1_large results'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='benchmarks/comparison_results',
        help='Output directory for plots and reports'
    )
    
    args = parser.parse_args()
    
    base_dir = Path(args.base_dir)
    large_dir = Path(args.large_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("\n" + "="*70)
    print("CLIP vs VeCLIP COMPARISON")
    print("="*70 + "\n")
    
    base_results = None
    large_results = None
    
    # Process phase1_base
    if base_dir.exists():
        print(f"📂 Processing phase1_base results from: {base_dir}")
        base_results = load_results_by_dataset(base_dir, "base")
        
        for dataset, models in base_results.items():
            clip_model, veclip_model = get_model_pair(list(models.keys()), "base")
            
            if not clip_model or not veclip_model:
                print(f"  ⚠ Warning: Could not find CLIP/VeCLIP pair for {dataset}")
                continue
            
            print(f"\n  📊 Comparing {dataset}...")
            print(f"     CLIP: {clip_model}")
            print(f"     VeCLIP: {veclip_model}")
            
            clip_data = models[clip_model]
            veclip_data = models[veclip_model]
            
            plot_latency_comparison(clip_data, veclip_data, dataset, "base", output_dir)
            plot_throughput_comparison(clip_data, veclip_data, dataset, "base", output_dir)
            plot_memory_comparison(clip_data, veclip_data, dataset, "base", output_dir)
            plot_component_profiling(clip_data, veclip_data, dataset, "base", output_dir)
        
        generate_comparison_report(base_results, "base", output_dir)
        print()
    
    # Process phase1_large
    if large_dir.exists():
        print(f"\n📂 Processing phase1_large results from: {large_dir}")
        large_results = load_results_by_dataset(large_dir, "large")
        
        for dataset, models in large_results.items():
            clip_model, veclip_model = get_model_pair(list(models.keys()), "large")
            
            if not clip_model or not veclip_model:
                print(f"  ⚠ Warning: Could not find CLIP/VeCLIP pair for {dataset}")
                continue
            
            print(f"\n  📊 Comparing {dataset}...")
            print(f"     CLIP: {clip_model}")
            print(f"     VeCLIP: {veclip_model}")
            
            clip_data = models[clip_model]
            veclip_data = models[veclip_model]
            
            plot_latency_comparison(clip_data, veclip_data, dataset, "large", output_dir)
            plot_throughput_comparison(clip_data, veclip_data, dataset, "large", output_dir)
            plot_memory_comparison(clip_data, veclip_data, dataset, "large", output_dir)
            plot_component_profiling(clip_data, veclip_data, dataset, "large", output_dir)
        
        generate_comparison_report(large_results, "large", output_dir)
        print()
    
    # Generate cross-dataset mean latency comparison
    if base_results and large_results:
        print("\n📊 Generating mean latency comparison across all datasets...")
        plot_mean_latency_comparison(base_results, large_results, output_dir)
        print()
    
    print("\n" + "="*70)
    print("✅ COMPARISON COMPLETE")
    print("="*70)
    print(f"\n📁 All outputs saved to: {output_dir}\n")


if __name__ == '__main__':
    main()

