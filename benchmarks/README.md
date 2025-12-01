# CLIP vs VeCLIP Computational Efficiency Benchmarks

Comprehensive benchmarking suite for measuring and comparing computational efficiency between CLIP and VeCLIP models.

## 📋 Overview

This benchmark suite provides tools to measure:
- **Throughput** (samples/second)
- **Latency** (mean, P50, P95, P99)
- **GPU Utilization** (%)
- **Memory Usage** (GB)
- **Computational Efficiency** (throughput/memory ratio)

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create conda environment
conda create -n veclip-benchmark python=3.9 -y
conda activate veclip-benchmark

# Install dependencies
cd benchmarks
pip install -r requirements.txt

# Verify GPU setup
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### 2. Run Benchmarks Locally

**Example: Benchmark CLIP models**
```bash
python benchmark_main.py \
    --models openai/clip-vit-base-patch16 openai/clip-vit-large-patch14 \
    --model-names clip-base clip-large \
    --dataset synthetic \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir ./results
```

**Example: Benchmark CLIP vs VeCLIP**
```bash
python benchmark_main.py \
    --models openai/clip-vit-base-patch16 /path/to/veclip-checkpoint \
    --model-names clip-base veclip-base \
    --dataset coco \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 64 \
    --num-latency-runs 1000 \
    --num-throughput-iterations 100 \
    --output-dir ./results
```

### 3. Analyze Results

```bash
python analyze_results.py --input ./results --output ./results
```

This generates:
- Comparison plots (PNG files)
- Statistical analysis
- Summary report (Markdown)

### 4. Run on Gates Cluster (SLURM)

```bash
# Edit run_benchmark.sh to configure models and parameters
nano run_benchmark.sh

# Submit job
sbatch run_benchmark.sh

# Monitor job
squeue -u $USER

# View results when complete
cat results/<job_id>/BENCHMARK_SUMMARY_REPORT.md
```

## 📂 Project Structure

```
benchmarks/
├── benchmark_main.py          # Main benchmark script
├── benchmark_utils.py         # Utility functions (throughput, latency, memory)
├── data_utils.py             # Dataset preparation
├── analyze_results.py        # Analysis and visualization
├── run_benchmark.sh          # SLURM job script for cluster
├── requirements.txt          # Python dependencies
└── README.md                 # This file

results/                      # Output directory (created automatically)
├── <job_id>/                 # Results per job/run
│   ├── *.json               # Raw benchmark data
│   ├── *.png                # Visualization plots
│   ├── BENCHMARK_SUMMARY_REPORT.md  # Summary report
│   └── gpu_info.txt         # GPU hardware info
└── combined_results.json    # Aggregated results
```

## 🛠️ Command-Line Reference

### benchmark_main.py

**Required Arguments:**
- `--models`: Model paths or HuggingFace IDs (space-separated)

**Optional Arguments:**
- `--model-names`: Custom names for models (default: uses model path)
- `--dataset`: Dataset to use (`coco`, `flickr30k`, `synthetic`, `imagenet`)
- `--num-samples`: Number of samples (default: 1000)
- `--batch-sizes`: Batch sizes to test (default: 1 8 16 32)
- `--num-latency-runs`: Latency measurement runs (default: 1000)
- `--num-throughput-iterations`: Throughput iterations (default: 100)
- `--skip-component-profiling`: Skip detailed component profiling
- `--output-dir`: Output directory (default: ./benchmark_results)
- `--device`: Device to use (`cuda` or `cpu`)

**Examples:**

```bash
# Quick test with synthetic data
python benchmark_main.py \
    --models openai/clip-vit-base-patch16 \
    --dataset synthetic \
    --num-samples 100 \
    --batch-sizes 1 8

# Full benchmark with COCO
python benchmark_main.py \
    --models openai/clip-vit-base-patch16 /path/to/veclip \
    --model-names clip-base veclip-base \
    --dataset coco \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 64 128

# CPU-only benchmark
python benchmark_main.py \
    --models openai/clip-vit-base-patch16 \
    --device cpu \
    --num-samples 100
```

### analyze_results.py

**Required Arguments:**
- `--input`: Directory containing benchmark results

**Optional Arguments:**
- `--output`: Output directory for plots (default: same as input)

**Example:**
```bash
python analyze_results.py --input ./results --output ./analysis
```

## 📊 Output Files

### JSON Result Files
Each benchmark run produces a JSON file containing:
- Model information (parameters, architecture)
- GPU information (if applicable)
- Latency statistics (mean, median, P95, P99, raw data)
- Throughput metrics (per batch size)
- Memory usage (per batch size)
- Component-level profiling data

### Visualizations
- `latency_comparison.png` - Latency distribution across models
- `throughput_comparison.png` - Throughput scaling with batch size
- `memory_comparison.png` - Memory usage patterns
- `efficiency_comparison.png` - Efficiency metrics (throughput/memory)
- `comprehensive_overview.png` - 4-panel overview of all metrics

### Summary Report
`BENCHMARK_SUMMARY_REPORT.md` contains:
- Executive summary with key findings
- Comparison tables
- Statistical analysis (t-tests, effect sizes)
- Hardware information
- Recommendations for different use cases

## 🎯 Use Cases

### 1. Compare CLIP vs VeCLIP Efficiency
```bash
python benchmark_main.py \
    --models openai/clip-vit-base-patch16 /path/to/veclip-b16 \
    --model-names CLIP-B/16 VeCLIP-B/16 \
    --dataset coco \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 64
```

### 2. Optimal Batch Size Analysis
```bash
python benchmark_main.py \
    --models /path/to/model \
    --batch-sizes 1 2 4 8 16 32 64 128 256
```

### 3. Text Length Sensitivity
Modify `data_utils.py` to use `create_variable_length_text_samples()` for testing different caption lengths.

### 4. Multi-GPU Benchmarking
For distributed benchmarking, modify `benchmark_main.py` to use `torch.nn.DataParallel` or `DistributedDataParallel`.

## 📈 Interpreting Results

### Latency
- **Lower is better**
- P95/P99 show tail latency (important for real-time applications)
- High standard deviation indicates inconsistent performance

### Throughput
- **Higher is better**
- Should increase with batch size (up to a point)
- Plateau indicates GPU saturation

### Memory
- Peak memory shows maximum GPU memory needed
- Important for deployment on resource-constrained devices
- Scales with batch size

### Efficiency Score
- Throughput / Memory ratio
- **Higher is better**
- Indicates how effectively the model uses GPU resources

## 🔍 Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch sizes
--batch-sizes 1 4 8 16

# Reduce number of samples
--num-samples 100
```

### Dataset Loading Errors
```bash
# Fall back to synthetic data
--dataset synthetic
```

### Slow Benchmarking
```bash
# Reduce number of runs
--num-latency-runs 100
--num-throughput-iterations 50
```

### Permission Errors on Cluster
```bash
# Make scripts executable
chmod +x run_benchmark.sh
chmod +x benchmark_main.py
chmod +x analyze_results.py
```

## 💡 Tips for Accurate Benchmarking

1. **Warmup runs**: Always included automatically to stabilize GPU
2. **Multiple trials**: Run benchmarks 3-5 times and average results
3. **Cool-down periods**: Add delays between models to prevent thermal throttling
4. **Consistent environment**: Use same GPU, same CUDA version
5. **Background processes**: Ensure no other GPU workloads running
6. **Fixed random seeds**: For reproducible results (implemented in code)

## 🎓 Research Context

This benchmark suite was developed to address a gap in the VeCLIP literature:
- **VeCLIP** shows impressive accuracy gains (+25.2% on retrieval, +10.52% on ImageNet)
- **Data efficiency** is well-documented (14% of data for similar performance)
- **Computational efficiency** remains largely unexplored

These tools enable systematic analysis of:
- Throughput vs accuracy trade-offs
- Memory overhead of enriched captions
- Optimal batch sizes for deployment
- Hardware requirements for production use

## 📚 References

- [VeCLIP Paper](https://arxiv.org/abs/2310.07699)
- [VeCLIP Repository](https://github.com/apple/ml-veclip)
- [CLIP Paper](https://arxiv.org/abs/2103.00020)
- [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

## 🤝 Contributing

To add new benchmarks or metrics:
1. Add utility functions to `benchmark_utils.py`
2. Integrate into `ModelBenchmarker.run_all_benchmarks()`
3. Update analysis script to visualize new metrics
4. Document in this README

## 📧 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the detailed guide: `../EFFICIENCY_BENCHMARKING_GUIDE.md`
3. Open an issue in the repository

---

**Good luck with your benchmarking! 🚀**
