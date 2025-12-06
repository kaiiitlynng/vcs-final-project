# Fixing "Illegal Hardware Instruction" Error on Apple Silicon

## Problem

You're getting `zsh: illegal hardware instruction` because:
- Your Mac is **Apple Silicon (arm64, M3)**
- Your conda environments are **x86_64** (Intel architecture)
- TensorFlow in VeCLIP requires native arm64 support

## Solution Options

### Option 1: Create Native arm64 Conda Environment (Recommended)

Create a new conda environment with native arm64 packages:

```bash
# Remove old x86_64 environment if needed
conda deactivate
conda env remove -n veclip-arm64 2>/dev/null || true

# Create new arm64 environment
CONDA_SUBDIR=osx-arm64 conda create -n veclip-arm64 python=3.9 -y
conda activate veclip-arm64
conda config --env --set subdir osx-arm64

# Install TensorFlow for Apple Silicon
pip install tensorflow-macos tensorflow-metal

# Install other VeCLIP dependencies
cd ml-veclip
pip install -r requirements.txt

# Install benchmark dependencies
cd ../benchmarks
pip install -r requirements.txt
```

### Option 2: Use Miniforge (Better for Apple Silicon)

Miniforge provides native arm64 conda packages:

```bash
# Install Miniforge (if not already installed)
# Download from: https://github.com/conda-forge/miniforge

# Create environment
conda create -n veclip python=3.9 -y
conda activate veclip

# Install packages
cd ml-veclip
pip install tensorflow-macos tensorflow-metal
pip install -r requirements.txt

cd ../benchmarks
pip install -r requirements.txt
```

### Option 3: Quick Fix - Use Rosetta-Free Python

If you have Homebrew, use native arm64 Python:

```bash
# Install native Python (if not already)
brew install python@3.9

# Create virtual environment
/opt/homebrew/bin/python3.9 -m venv venv-veclip-arm64
source venv-veclip-arm64/bin/activate

# Install packages
cd ml-veclip
pip install tensorflow-macos tensorflow-metal
pip install -r requirements.txt

cd ../benchmarks
pip install -r requirements.txt
```

### Option 4: Temporary Workaround - Skip TensorFlow Preprocessing

If you just need to test the benchmark structure, you can modify the code to use a PyTorch-only fallback (though this won't match VeCLIP's exact preprocessing).

## Verify Fix

After setting up the environment, verify:

```bash
python -c "import platform; print(f'Architecture: {platform.machine()}')"
# Should output: arm64

python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"
# Should work without errors

python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
# Should output: True
```

## Run Benchmark After Fix

```bash
# Activate the correct environment first!
conda activate veclip-arm64  # or your fixed environment

# Then run benchmark
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_100m \
    --model-names veclip-b16-100m \
    --model-types veclip \
    --device mps \
    --dataset coco \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/phase1_base
```

## Why This Happens

- Anaconda defaults to x86_64 packages for compatibility
- Apple Silicon needs arm64 packages
- TensorFlow operations fail when x86_64 code runs on arm64 hardware
- The "illegal hardware instruction" error occurs when incompatible CPU instructions are executed

## Check Current Architecture

```bash
# System architecture (should be arm64)
uname -m

# Python architecture (should match system)
python -c "import platform; print(platform.machine())"

# Conda environment architecture
conda info | grep platform
```

