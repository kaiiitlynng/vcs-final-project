#!/bin/bash
# Setup script to create native arm64 conda environment for VeCLIP on Apple Silicon

set -e  # Exit on error

ENV_NAME="veclip-arm64"
PYTHON_VERSION="3.9"

echo "=========================================="
echo "Setting up VeCLIP environment for Apple Silicon"
echo "=========================================="
echo ""

# Check if we're on Apple Silicon
ARCH=$(uname -m)
if [ "$ARCH" != "arm64" ]; then
    echo "⚠️  Warning: This script is designed for Apple Silicon (arm64)"
    echo "   Your architecture: $ARCH"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda is not installed or not in PATH"
    echo "   Please install Anaconda or Miniconda first"
    exit 1
fi

echo "Step 1: Creating conda environment with native arm64 packages..."
echo ""

# Remove existing environment if it exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "⚠️  Environment '$ENV_NAME' already exists"
    read -p "Remove and recreate? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        conda deactivate 2>/dev/null || true
        conda env remove -n "$ENV_NAME" -y
        echo "✓ Removed existing environment"
    else
        echo "Keeping existing environment. Activate with: conda activate $ENV_NAME"
        exit 0
    fi
fi

# Create new environment with arm64 packages
echo "Creating environment '$ENV_NAME' with Python $PYTHON_VERSION..."
CONDA_SUBDIR=osx-arm64 conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -y

# Activate and configure
echo ""
echo "Step 2: Configuring environment for arm64..."
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"
conda config --env --set subdir osx-arm64

# Verify architecture
PYTHON_ARCH=$(python -c "import platform; print(platform.machine())")
echo "✓ Python architecture: $PYTHON_ARCH"

if [ "$PYTHON_ARCH" != "arm64" ]; then
    echo "⚠️  Warning: Python is not arm64. This may cause issues."
fi

echo ""
echo "Step 3: Installing TensorFlow for Apple Silicon..."
pip install --upgrade pip
pip install tensorflow-macos tensorflow-metal

echo ""
echo "Step 4: Installing VeCLIP dependencies..."
if [ -d "ml-veclip" ]; then
    cd ml-veclip
    pip install -r requirements.txt
    cd ..
    echo "✓ VeCLIP dependencies installed"
else
    echo "⚠️  Warning: ml-veclip directory not found. Skipping VeCLIP dependencies."
fi

echo ""
echo "Step 5: Installing benchmark dependencies..."
if [ -d "benchmarks" ]; then
    cd benchmarks
    pip install -r requirements.txt
    cd ..
    echo "✓ Benchmark dependencies installed"
else
    echo "⚠️  Warning: benchmarks directory not found. Skipping benchmark dependencies."
fi

echo ""
echo "Step 6: Verifying installation..."
python -c "
import sys
import platform

print(f'Python version: {sys.version}')
print(f'Architecture: {platform.machine()}')

try:
    import tensorflow as tf
    print(f'✓ TensorFlow: {tf.__version__}')
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f'✓ TensorFlow Metal devices: {len(gpus)}')
    else:
        print('⚠️  No TensorFlow GPU devices found')
except Exception as e:
    print(f'❌ TensorFlow error: {e}')

try:
    import torch
    print(f'✓ PyTorch: {torch.__version__}')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print('✓ MPS (Metal) available for PyTorch')
    else:
        print('⚠️  MPS not available for PyTorch')
except Exception as e:
    print(f'❌ PyTorch error: {e}')

try:
    from transformers import CLIPModel, T5Tokenizer
    print('✓ Transformers installed')
except Exception as e:
    print(f'❌ Transformers error: {e}')
"

echo ""
echo "=========================================="
echo "✅ Setup complete!"
echo "=========================================="
echo ""
echo "To activate the environment, run:"
echo "  conda activate $ENV_NAME"
echo ""
echo "Then you can run benchmarks:"
echo "  python benchmarks/benchmark_main.py \\"
echo "    --models ml-veclip/checkpoints/veclip_b16_100m \\"
echo "    --model-names veclip-b16-100m \\"
echo "    --model-types veclip \\"
echo "    --device mps \\"
echo "    --dataset coco \\"
echo "    --num-samples 1000 \\"
echo "    --batch-sizes 1 8 16 32 \\"
echo "    --output-dir benchmarks/results/phase1_base"
echo ""

