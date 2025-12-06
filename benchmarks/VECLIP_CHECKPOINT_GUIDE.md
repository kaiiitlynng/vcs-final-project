# VeCLIP Checkpoint Path Guide

## Overview

VeCLIP checkpoints need to be downloaded from Apple's developer assets and extracted before use. This guide explains how to download and use them.

## Downloading Checkpoints

### Available Checkpoints

VeCLIP checkpoints are available from Apple's developer assets. Common models include:

- **VeCLIP-B/16** models (224x224 resolution):
  - `veclip_b16_3m.zip` - Trained on VeCap 3M
  - `veclip_b16_12m.zip` - Trained on VeCap 12M
  - `veclip_b16_100m.zip` - Trained on VeCap 100M
  - `veclip_b16_200m.zip` - Trained on VeCap 200M

- **VeCap-DFN** models:
  - `vecapdfn_clip_b16.zip` - Base/16 model
  - `vecapdfn_clip_l14.zip` - Large/14 model
  - `vecapdfn_clip_h14_336.zip` - Huge/14 model (336x336 resolution)

### Download Steps

#### Option 1: Using the download script (Recommended)

```bash
cd ml-veclip
./download_checkpoint.sh veclip_b16_100m
```

#### Option 2: Manual download with curl (macOS)

```bash
cd ml-veclip
mkdir -p checkpoints
curl -L -o checkpoints/veclip_b16_100m.zip https://docs-assets.developer.apple.com/ml-research/models/veclip/veclip_b16_100m.zip
unzip checkpoints/veclip_b16_100m.zip -d checkpoints/
```

#### Option 3: Manual download with wget (Linux)

```bash
cd ml-veclip
mkdir -p checkpoints
wget https://docs-assets.developer.apple.com/ml-research/models/veclip/veclip_b16_100m.zip -P checkpoints/
unzip checkpoints/veclip_b16_100m.zip -d checkpoints/
```

3. **Verify the structure**:
   After extraction, you should have:
   ```
   checkpoints/
   └── veclip_b16_100m/
       ├── model.safetensors
       └── config.json
   ```

## Using Checkpoints in Benchmarks

### Path Format

The checkpoint path should point to the **directory** containing `model.safetensors` and `config.json`, not the zip file.

### Examples

#### From project root:
```bash
# If checkpoints are in ml-veclip/checkpoints/
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_100m \
    --model-types veclip \
    --device mps
```

#### Absolute path:
```bash
python benchmarks/benchmark_main.py \
    --models /Users/kaitlynng/Desktop/school/15-473/vcs-final-project/ml-veclip/checkpoints/veclip_b16_100m \
    --model-types veclip \
    --device mps
```

#### Relative path from benchmarks directory:
```bash
cd benchmarks
python benchmark_main.py \
    --models ../ml-veclip/checkpoints/veclip_b16_100m \
    --model-types veclip \
    --device mps
```

### Testing with MPS

```bash
# Test VeCLIP with MPS
python benchmarks/test_veclip_mps.py \
    --model-path ml-veclip/checkpoints/veclip_b16_100m
```

## Quick Download Script

A download script is available at `ml-veclip/download_checkpoint.sh`:

```bash
cd ml-veclip
./download_checkpoint.sh veclip_b16_100m
```

The script:
- Works on both macOS (uses `curl`) and Linux (uses `wget`)
- Automatically creates the checkpoints directory
- Verifies the download and extraction
- Skips download if checkpoint already exists
- Optionally removes the zip file after extraction

## Common Issues

### Issue: "Path does not exist"
- **Solution**: Make sure you've downloaded and extracted the checkpoint
- Verify the path points to the directory (not the zip file)
- Check that `model.safetensors` and `config.json` exist in the directory

### Issue: "VeCLIP image preprocessor not available"
- **Solution**: Ensure TensorFlow is installed and `ml-veclip/clip_processor.py` is accessible
- Activate the veclip conda environment: `conda activate veclip`

### Issue: "Model type not detected"
- **Solution**: Use `--model-types veclip` explicitly, or ensure the path contains "veclip" or "vecap"

## Full Example

```bash
# 1. Download checkpoint (using the script)
cd ml-veclip
./download_checkpoint.sh veclip_b16_100m

# 2. Test with MPS
cd ..
python benchmarks/test_veclip_mps.py \
    --model-path ml-veclip/checkpoints/veclip_b16_100m

# 3. Run benchmark
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_100m \
    --model-types veclip \
    --device mps \
    --num-samples 100
```

Or manually with curl (macOS):
```bash
# 1. Download checkpoint manually
cd ml-veclip
mkdir -p checkpoints
curl -L -o checkpoints/veclip_b16_100m.zip https://docs-assets.developer.apple.com/ml-research/models/veclip/veclip_b16_100m.zip
unzip checkpoints/veclip_b16_100m.zip -d checkpoints/

# 2. Test with MPS
cd ..
python benchmarks/test_veclip_mps.py \
    --model-path ml-veclip/checkpoints/veclip_b16_100m
```

## Checkpoint URLs

All checkpoints are available at:
- Base URL: `https://docs-assets.developer.apple.com/ml-research/models/veclip/`
- See `ml-veclip/README.md` for the full list of available checkpoints

