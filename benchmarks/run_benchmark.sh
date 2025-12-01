#!/bin/bash
#SBATCH --job-name=clip_veclip_benchmark
#SBATCH --output=logs/benchmark_%j.out
#SBATCH --error=logs/benchmark_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your-email@university.edu

################################################################################
# CLIP vs VeCLIP Computational Efficiency Benchmark
# SLURM job script for Gates cluster (or similar HPC environments)
################################################################################

echo "=========================================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================================================="

# Create logs directory if it doesn't exist
mkdir -p logs

# Load required modules (adjust for your cluster)
echo "Loading modules..."
module purge
module load cuda/11.8
module load python/3.9
module load gcc/9.3.0

# Display module list
module list

# Activate conda environment
echo "Activating conda environment..."
source ~/.bashrc
conda activate veclip-benchmark || {
    echo "Error: Could not activate veclip-benchmark environment"
    echo "Please create it first with: conda create -n veclip-benchmark python=3.9"
    exit 1
}

# Display Python and CUDA info
echo "Python version:"
python --version

echo "PyTorch CUDA availability:"
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# Display GPU info
echo "GPU Information:"
nvidia-smi

# Set up result directory with job ID
RESULT_DIR="./results/${SLURM_JOB_ID}"
mkdir -p "${RESULT_DIR}"

echo "Results will be saved to: ${RESULT_DIR}"

# Save GPU info to file
nvidia-smi > "${RESULT_DIR}/gpu_info.txt"

# Save environment info
echo "Saving environment information..."
conda list > "${RESULT_DIR}/conda_packages.txt"
pip list > "${RESULT_DIR}/pip_packages.txt"

################################################################################
# BENCHMARK CONFIGURATION
################################################################################

# Models to benchmark (modify as needed)
MODELS=(
    "openai/clip-vit-base-patch16"
    "openai/clip-vit-large-patch14"
    # Add VeCLIP model paths here:
    # "/path/to/veclip-b16"
    # "/path/to/veclip-l14"
)

# Model names (for output)
MODEL_NAMES=(
    "clip-base"
    "clip-large"
    # Add corresponding VeCLIP names:
    # "veclip-base"
    # "veclip-large"
)

# Dataset configuration
DATASET="synthetic"  # Options: coco, flickr30k, synthetic, imagenet
NUM_SAMPLES=1000

# Benchmark parameters
BATCH_SIZES="1 8 16 32 64"
NUM_LATENCY_RUNS=1000
NUM_THROUGHPUT_ITERATIONS=100

################################################################################
# RUN BENCHMARK
################################################################################

echo "=========================================================================="
echo "Starting benchmark with configuration:"
echo "  Models: ${MODELS[@]}"
echo "  Dataset: ${DATASET}"
echo "  Samples: ${NUM_SAMPLES}"
echo "  Batch sizes: ${BATCH_SIZES}"
echo "=========================================================================="

# Run the benchmark
python benchmark_main.py \
    --models "${MODELS[@]}" \
    --model-names "${MODEL_NAMES[@]}" \
    --dataset "${DATASET}" \
    --num-samples "${NUM_SAMPLES}" \
    --batch-sizes ${BATCH_SIZES} \
    --num-latency-runs "${NUM_LATENCY_RUNS}" \
    --num-throughput-iterations "${NUM_THROUGHPUT_ITERATIONS}" \
    --output-dir "${RESULT_DIR}" \
    --device cuda

BENCHMARK_EXIT_CODE=$?

if [ $BENCHMARK_EXIT_CODE -eq 0 ]; then
    echo "✓ Benchmark completed successfully"
else
    echo "✗ Benchmark failed with exit code: $BENCHMARK_EXIT_CODE"
    exit $BENCHMARK_EXIT_CODE
fi

################################################################################
# RUN ANALYSIS
################################################################################

echo "=========================================================================="
echo "Running analysis and generating visualizations..."
echo "=========================================================================="

python analyze_results.py \
    --input "${RESULT_DIR}" \
    --output "${RESULT_DIR}"

ANALYSIS_EXIT_CODE=$?

if [ $ANALYSIS_EXIT_CODE -eq 0 ]; then
    echo "✓ Analysis completed successfully"
else
    echo "✗ Analysis failed with exit code: $ANALYSIS_EXIT_CODE"
    exit $ANALYSIS_EXIT_CODE
fi

################################################################################
# CLEANUP AND SUMMARY
################################################################################

echo "=========================================================================="
echo "Job Summary"
echo "=========================================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "End Time: $(date)"
echo "Results Directory: ${RESULT_DIR}"
echo ""
echo "Generated files:"
ls -lh "${RESULT_DIR}"
echo ""
echo "To view results:"
echo "  1. Summary report: cat ${RESULT_DIR}/BENCHMARK_SUMMARY_REPORT.md"
echo "  2. Visualizations: ls ${RESULT_DIR}/*.png"
echo "  3. Raw data: ls ${RESULT_DIR}/*.json"
echo "=========================================================================="

# Final GPU stats
echo "Final GPU state:"
nvidia-smi

echo "Job completed successfully!"
exit 0
