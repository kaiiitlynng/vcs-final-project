#!/usr/bin/env python3
"""
Analysis and visualization script for benchmark results.
Generates comparison plots, statistical analysis, and summary reports.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import scipy.stats as stats


# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10


def load_all_results(results_dir: str) -> Dict[str, Any]:
    """
    Load all benchmark result files from a directory.

    Args:
        results_dir: Directory containing result JSON files

    Returns:
        Dictionary mapping model names to results
    """
    results_path = Path(results_dir)

    if not results_path.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    results = {}

    # Load combined results if available
    combined_file = results_path / 'combined_results.json'
    if combined_file.exists():
        print(f"Loading combined results from: {combined_file}")
        with open(combined_file) as f:
            return json.load(f)

    # Otherwise, load individual files
    json_files = list(results_path.glob('*.json'))

    if not json_files:
        raise FileNotFoundError(f"No JSON result files found in: {results_dir}")

    print(f"Found {len(json_files)} result files")

    for json_file in json_files:
        if json_file.name == 'combined_results.json':
            continue

        with open(json_file) as f:
            data = json.load(f)
            model_name = data.get('model_name', json_file.stem)
            results[model_name] = data

    return results


def create_comparison_dataframes(results: Dict[str, Any]) -> tuple:
    """
    Create pandas DataFrames for comparison.

    Args:
        results: Dictionary of benchmark results

    Returns:
        Tuple of (latency_df, throughput_df, memory_df, params_df)
    """
    # Latency comparison
    latency_data = {}
    for model_name, data in results.items():
        if 'benchmarks' in data and 'latency' in data['benchmarks']:
            latency_data[model_name] = {
                'Mean (ms)': data['benchmarks']['latency']['mean_ms'],
                'Median (ms)': data['benchmarks']['latency']['median_ms'],
                'P95 (ms)': data['benchmarks']['latency']['p95_ms'],
                'P99 (ms)': data['benchmarks']['latency']['p99_ms'],
                'Std (ms)': data['benchmarks']['latency']['std_ms'],
            }

    latency_df = pd.DataFrame(latency_data).T

    # Throughput comparison
    throughput_data = {}
    for model_name, data in results.items():
        if 'benchmarks' in data and 'throughput' in data['benchmarks']:
            throughput_data[model_name] = {
                f'BS={bs}': data['benchmarks']['throughput'][bs]['throughput_samples_per_sec']
                for bs in data['benchmarks']['throughput'].keys()
            }

    throughput_df = pd.DataFrame(throughput_data).T

    # Memory comparison
    memory_data = {}
    for model_name, data in results.items():
        if 'benchmarks' in data and 'memory' in data['benchmarks']:
            memory_data[model_name] = {
                f'BS={bs}': data['benchmarks']['memory'][bs]['peak_gb']
                for bs in data['benchmarks']['memory'].keys()
            }

    memory_df = pd.DataFrame(memory_data).T

    # Model parameters
    params_data = {}
    for model_name, data in results.items():
        if 'model_info' in data:
            params_data[model_name] = {
                'Total Params (M)': data['model_info']['total_parameters_millions'],
                'Trainable Params (M)': data['model_info']['trainable_parameters_millions'],
            }

    params_df = pd.DataFrame(params_data).T

    return latency_df, throughput_df, memory_df, params_df


def plot_latency_comparison(latency_df: pd.DataFrame, output_path: Path):
    """Plot latency comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Mean latency
    latency_df['Mean (ms)'].plot(kind='bar', ax=axes[0], color='steelblue')
    axes[0].set_title('Mean Latency Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Latency (ms)', fontsize=12)
    axes[0].set_xlabel('Model', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)

    # Latency percentiles
    latency_df[['Mean (ms)', 'P95 (ms)', 'P99 (ms)']].plot(
        kind='bar',
        ax=axes[1],
        color=['steelblue', 'orange', 'red']
    )
    axes[1].set_title('Latency Distribution (Lower is Better)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Latency (ms)', fontsize=12)
    axes[1].set_xlabel('Model', fontsize=12)
    axes[1].legend(['Mean', 'P95', 'P99'], loc='upper left')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / 'latency_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: latency_comparison.png")


def plot_throughput_comparison(throughput_df: pd.DataFrame, output_path: Path):
    """Plot throughput scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Throughput scaling
    throughput_df.T.plot(kind='line', marker='o', ax=axes[0], linewidth=2)
    axes[0].set_title('Throughput Scaling (Higher is Better)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Batch Size', fontsize=12)
    axes[0].set_ylabel('Throughput (samples/sec)', fontsize=12)
    axes[0].legend(loc='upper left')
    axes[0].grid(alpha=0.3)

    # Speedup comparison (relative to batch size 1)
    speedup_df = throughput_df.div(throughput_df.iloc[:, 0], axis=0)
    speedup_df.T.plot(kind='line', marker='s', ax=axes[1], linewidth=2)
    axes[1].set_title('Throughput Speedup (vs Batch Size 1)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Batch Size', fontsize=12)
    axes[1].set_ylabel('Speedup Factor', fontsize=12)
    axes[1].legend(loc='upper left')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / 'throughput_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: throughput_comparison.png")


def plot_memory_comparison(memory_df: pd.DataFrame, output_path: Path):
    """Plot memory usage."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    memory_df.T.plot(kind='line', marker='^', ax=ax, linewidth=2)
    ax.set_title('GPU Memory Usage (Lower is Better)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Batch Size', fontsize=12)
    ax.set_ylabel('Peak Memory (GB)', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / 'memory_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: memory_comparison.png")


def plot_efficiency_metrics(throughput_df: pd.DataFrame, memory_df: pd.DataFrame, output_path: Path):
    """Plot efficiency metrics (throughput per GB)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Efficiency score (throughput / memory)
    efficiency_df = throughput_df / memory_df
    efficiency_df.T.plot(kind='line', marker='d', ax=axes[0], linewidth=2)
    axes[0].set_title('Computational Efficiency (Throughput/Memory)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Batch Size', fontsize=12)
    axes[0].set_ylabel('Efficiency (samples/sec/GB)', fontsize=12)
    axes[0].legend(loc='upper left')
    axes[0].grid(alpha=0.3)

    # Peak efficiency comparison
    peak_efficiency = efficiency_df.max(axis=1)
    peak_efficiency.plot(kind='bar', ax=axes[1], color='green')
    axes[1].set_title('Peak Efficiency Score', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Peak Efficiency (samples/sec/GB)', fontsize=12)
    axes[1].set_xlabel('Model', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / 'efficiency_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: efficiency_comparison.png")


def plot_comprehensive_overview(
    latency_df: pd.DataFrame,
    throughput_df: pd.DataFrame,
    memory_df: pd.DataFrame,
    params_df: pd.DataFrame,
    output_path: Path
):
    """Create comprehensive overview plot."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Latency
    latency_df['Mean (ms)'].plot(kind='barh', ax=axes[0, 0], color='steelblue')
    axes[0, 0].set_title('Mean Latency', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Latency (ms)')
    axes[0, 0].invert_yaxis()

    # 2. Peak Throughput
    peak_throughput = throughput_df.max(axis=1)
    peak_throughput.plot(kind='barh', ax=axes[0, 1], color='green')
    axes[0, 1].set_title('Peak Throughput', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Throughput (samples/sec)')
    axes[0, 1].invert_yaxis()

    # 3. Peak Memory
    peak_memory = memory_df.max(axis=1)
    peak_memory.plot(kind='barh', ax=axes[1, 0], color='orange')
    axes[1, 0].set_title('Peak Memory Usage', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Memory (GB)')
    axes[1, 0].invert_yaxis()

    # 4. Model Parameters
    if not params_df.empty:
        params_df['Total Params (M)'].plot(kind='barh', ax=axes[1, 1], color='purple')
        axes[1, 1].set_title('Model Size', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Parameters (Millions)')
        axes[1, 1].invert_yaxis()

    plt.suptitle('Comprehensive Benchmark Overview', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path / 'comprehensive_overview.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: comprehensive_overview.png")


def statistical_comparison(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Perform statistical tests comparing models.

    Args:
        results: Benchmark results

    Returns:
        Dictionary with statistical test results
    """
    model_names = list(results.keys())

    if len(model_names) < 2:
        return {'error': 'Need at least 2 models for comparison'}

    stats_results = {}

    # Compare latencies between first two models
    model1, model2 = model_names[0], model_names[1]

    latencies1 = np.array(results[model1]['benchmarks']['latency']['raw_latencies'])
    latencies2 = np.array(results[model2]['benchmarks']['latency']['raw_latencies'])

    # T-test
    t_stat, p_value = stats.ttest_ind(latencies1, latencies2)

    # Effect size (Cohen's d)
    mean_diff = np.mean(latencies1) - np.mean(latencies2)
    pooled_std = np.sqrt((np.std(latencies1)**2 + np.std(latencies2)**2) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0

    # Mann-Whitney U test (non-parametric)
    u_stat, u_pvalue = stats.mannwhitneyu(latencies1, latencies2)

    stats_results[f'{model1}_vs_{model2}'] = {
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'cohens_d': float(cohens_d),
        'significant_at_0.05': p_value < 0.05,
        'mann_whitney_u': float(u_stat),
        'mann_whitney_p': float(u_pvalue),
        'interpretation': 'Statistically significant difference' if p_value < 0.05 else 'No significant difference'
    }

    return stats_results


def generate_summary_report(
    results: Dict[str, Any],
    latency_df: pd.DataFrame,
    throughput_df: pd.DataFrame,
    memory_df: pd.DataFrame,
    params_df: pd.DataFrame,
    stats_results: Dict[str, Any],
    output_path: Path
):
    """Generate markdown summary report."""

    report = f"""# CLIP vs VeCLIP Efficiency Benchmark Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Number of Models:** {len(results)}

---

## Executive Summary

### Models Tested
"""

    for model_name, data in results.items():
        report += f"\n- **{model_name}**"
        if 'model_info' in data:
            params = data['model_info']['total_parameters_millions']
            report += f" ({params:.1f}M parameters)"

    report += "\n\n### Key Findings\n\n"

    # Create comparison table
    report += "| Metric | " + " | ".join(results.keys()) + " |\n"
    report += "|--------|" + "|".join(["--------"] * len(results)) + "|\n"

    # Latency row
    report += "| **Mean Latency (ms)** |"
    for model in results.keys():
        val = latency_df.loc[model, 'Mean (ms)']
        report += f" {val:.2f} |"
    report += "\n"

    # Peak throughput row
    report += "| **Peak Throughput (samples/s)** |"
    for model in results.keys():
        val = throughput_df.loc[model].max()
        report += f" {val:.2f} |"
    report += "\n"

    # Peak memory row
    report += "| **Peak Memory (GB)** |"
    for model in results.keys():
        val = memory_df.loc[model].max()
        report += f" {val:.2f} |"
    report += "\n"

    # Efficiency row
    efficiency_df = throughput_df / memory_df
    report += "| **Peak Efficiency (samples/s/GB)** |"
    for model in results.keys():
        val = efficiency_df.loc[model].max()
        report += f" {val:.2f} |"
    report += "\n"

    report += "\n---\n\n## Detailed Results\n\n"

    # Latency details
    report += "### Latency Analysis\n\n"
    report += latency_df.to_markdown() + "\n\n"

    # Throughput details
    report += "### Throughput Scaling\n\n"
    report += throughput_df.to_markdown() + "\n\n"

    # Memory details
    report += "### Memory Usage\n\n"
    report += memory_df.to_markdown() + "\n\n"

    # Statistical comparison
    if stats_results and 'error' not in stats_results:
        report += "### Statistical Analysis\n\n"
        for comparison, stats_data in stats_results.items():
            report += f"#### {comparison}\n\n"
            report += f"- **T-statistic:** {stats_data['t_statistic']:.4f}\n"
            report += f"- **P-value:** {stats_data['p_value']:.4f}\n"
            report += f"- **Cohen's d:** {stats_data['cohens_d']:.4f}\n"
            report += f"- **Result:** {stats_data['interpretation']}\n\n"

    # GPU info
    if any('gpu_info' in data for data in results.values()):
        report += "### Hardware Information\n\n"
        gpu_info = next((data['gpu_info'] for data in results.values() if 'gpu_info' in data), None)
        if gpu_info:
            report += f"- **GPU:** {gpu_info['name']}\n"
            report += f"- **CUDA Version:** {gpu_info['cuda_version']}\n"
            report += f"- **Memory:** {gpu_info['memory_total_gb']:.2f} GB\n\n"

    report += "---\n\n## Visualizations\n\n"
    report += "See the following plots for detailed comparisons:\n\n"
    report += "- `latency_comparison.png` - Latency metrics\n"
    report += "- `throughput_comparison.png` - Throughput scaling\n"
    report += "- `memory_comparison.png` - Memory usage\n"
    report += "- `efficiency_comparison.png` - Efficiency metrics\n"
    report += "- `comprehensive_overview.png` - Overall comparison\n\n"

    report += "---\n\n## Recommendations\n\n"

    # Find best models for different use cases
    best_latency = latency_df['Mean (ms)'].idxmin()
    best_throughput = throughput_df.max(axis=1).idxmax()
    best_memory = memory_df.max(axis=1).idxmin()
    best_efficiency = (throughput_df / memory_df).max(axis=1).idxmax()

    report += f"**For latency-critical applications:** Use **{best_latency}** (lowest latency)\n\n"
    report += f"**For high-throughput scenarios:** Use **{best_throughput}** (highest throughput)\n\n"
    report += f"**For memory-constrained environments:** Use **{best_memory}** (lowest memory usage)\n\n"
    report += f"**For best overall efficiency:** Use **{best_efficiency}** (highest throughput/memory ratio)\n\n"

    # Save report
    report_path = output_path / 'BENCHMARK_SUMMARY_REPORT.md'
    with open(report_path, 'w') as f:
        f.write(report)

    print(f"\n  ✓ Saved: BENCHMARK_SUMMARY_REPORT.md")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze and visualize benchmark results'
    )

    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Directory containing benchmark results'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for plots and reports (defaults to input directory)'
    )

    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else Path(args.input)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("\n" + "="*70)
    print("BENCHMARK RESULTS ANALYSIS")
    print("="*70 + "\n")

    # Load results
    print("📂 Loading results...")
    results = load_all_results(args.input)
    print(f"  ✓ Loaded results for {len(results)} models\n")

    # Create DataFrames
    print("📊 Creating comparison tables...")
    latency_df, throughput_df, memory_df, params_df = create_comparison_dataframes(results)
    print(f"  ✓ Created comparison DataFrames\n")

    # Generate plots
    print("📈 Generating visualizations...")
    plot_latency_comparison(latency_df, output_dir)
    plot_throughput_comparison(throughput_df, output_dir)
    plot_memory_comparison(memory_df, output_dir)
    plot_efficiency_metrics(throughput_df, memory_df, output_dir)
    plot_comprehensive_overview(latency_df, throughput_df, memory_df, params_df, output_dir)
    print()

    # Statistical analysis
    print("📊 Running statistical analysis...")
    stats_results = statistical_comparison(results)
    print(f"  ✓ Completed statistical tests\n")

    # Generate summary report
    print("📝 Generating summary report...")
    generate_summary_report(
        results,
        latency_df,
        throughput_df,
        memory_df,
        params_df,
        stats_results,
        output_dir
    )

    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)
    print(f"\n📁 All outputs saved to: {output_dir}")
    print(f"\n💡 View the summary report: {output_dir / 'BENCHMARK_SUMMARY_REPORT.md'}\n")


if __name__ == '__main__':
    main()
