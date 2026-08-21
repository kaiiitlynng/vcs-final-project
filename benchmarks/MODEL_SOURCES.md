# Model Sources and Download Instructions

## Overview

This document explains where the CLIP and VeCLIP models used in this benchmark come from and provides step-by-step instructions for downloading them.

## CLIP Models

### Source

CLIP models are provided by OpenAI and are available through **HuggingFace Model Hub**. These models are automatically downloaded when first used via the `transformers` library.

### Available Models

Common CLIP models available on HuggingFace include:

- `openai/clip-vit-base-patch16` - Base model with ViT-B/16 architecture (224×224 resolution, ~150M parameters)
- `openai/clip-vit-base-patch32` - Base model with ViT-B/32 architecture (224×224 resolution)
- `openai/clip-vit-large-patch14` - Large model with ViT-L/14 architecture (224×224 resolution, ~428M parameters)

### Download Method

**No manual download required.** CLIP models are automatically downloaded from HuggingFace when you first load them:

```python
from transformers import CLIPModel, CLIPProcessor

# This will automatically download the model on first use
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
```

The models are cached locally in your HuggingFace cache directory (typically `~/.cache/huggingface/hub/` on Linux/macOS or `C:\Users\<username>\.cache\huggingface\hub\` on Windows).

### Requirements

- Internet connection for first-time download
- HuggingFace account (optional, but recommended for access to all models)
- `transformers` library installed: `pip install transformers`

### Usage in Benchmarks

```bash
python benchmarks/benchmark_main.py \
    --models openai/clip-vit-base-patch16 \
    --model-names clip-b16 \
    --device cuda
```

## VeCLIP Models

### Source

VeCLIP models are provided by **Apple** and are available through Apple's developer assets. These models must be manually downloaded before use.

### Available Models

VeCLIP checkpoints are hosted at: `https://docs-assets.developer.apple.com/ml-research/models/veclip/`

**VeCLIP-B/16 models** (224×224 resolution):
- `veclip_b16_3m.zip` - Trained on VeCap 3M dataset
- `veclip_b16_12m.zip` - Trained on VeCap 12M dataset
- `veclip_b16_100m.zip` - Trained on VeCap 100M dataset
- `veclip_b16_200m.zip` - Trained on VeCap 200M dataset

**VeCap-DFN models** (combine VeCap with Data Filtering Network):
- `vecapdfn_clip_b16.zip` - Base/16 model
- `vecapdfn_clip_l14.zip` - Large/14 model
- `vecapdfn_clip_h14_336.zip` - Huge/14 model (336×336 resolution)

### Download Methods

#### Method 1: Using the Download Script (Recommended)

A convenience script is provided in the `ml-veclip` directory:

```bash
cd ml-veclip
./download_checkpoint.sh veclip_b16_100m
```

The script:
- Automatically detects whether to use `curl` (macOS) or `wget` (Linux)
- Creates the `checkpoints` directory if needed
- Downloads the zip file
- Extracts the checkpoint
- Verifies the extraction
- Skips download if checkpoint already exists

#### Method 2: Manual Download with curl (macOS)

```bash
cd ml-veclip
mkdir -p checkpoints
curl -L -o checkpoints/veclip_b16_100m.zip \
    https://docs-assets.developer.apple.com/ml-research/models/veclip/veclip_b16_100m.zip
unzip checkpoints/veclip_b16_100m.zip -d checkpoints/
```

#### Method 3: Manual Download with wget (Linux)

```bash
cd ml-veclip
mkdir -p checkpoints
wget https://docs-assets.developer.apple.com/ml-research/models/veclip/veclip_b16_100m.zip \
    -P checkpoints/
unzip checkpoints/veclip_b16_100m.zip -d checkpoints/
```

#### Method 4: Direct Browser Download

You can also download checkpoints directly from your browser:
1. Visit: `https://docs-assets.developer.apple.com/ml-research/models/veclip/`
2. Click on the desired checkpoint zip file (e.g., `veclip_b16_100m.zip`)
3. Extract the zip file to `ml-veclip/checkpoints/`

### Expected Directory Structure

After downloading and extracting, you should have:

```
ml-veclip/
└── checkpoints/
    └── veclip_b16_100m/
        ├── model.safetensors
        └── config.json
```

### Requirements

- Internet connection for download
- `curl` (macOS) or `wget` (Linux) for command-line downloads
- `unzip` utility for extraction
- TensorFlow (required for VeCLIP image preprocessing)
- Access to `ml-veclip/clip_processor.py` module

### Usage in Benchmarks

After downloading, use the **directory path** (not the zip file) when running benchmarks:

```bash
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_100m \
    --model-types veclip \
    --model-names veclip-b16-100m \
    --device cuda
```

**Important**: The path must point to the directory containing `model.safetensors` and `config.json`, not the zip file.

## Model Comparison

| Model Type | Source | Download Method | Size | Format |
|------------|--------|-----------------|------|--------|
| CLIP | HuggingFace | Automatic (via transformers) | ~150M-428M | HuggingFace format |
| VeCLIP | Apple Developer Assets | Manual download required | ~150M-986M | HuggingFace-compatible safetensors |

## Troubleshooting

### CLIP Models

**Issue**: "Connection error" or "Model not found"
- **Solution**: Check internet connection and verify the model ID is correct
- Try accessing HuggingFace website: https://huggingface.co/models
- Some models may require HuggingFace login

**Issue**: "Out of disk space"
- **Solution**: CLIP models are cached in `~/.cache/huggingface/`. Clear cache if needed:
  ```bash
  rm -rf ~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16
  ```

### VeCLIP Models

**Issue**: "Path does not exist"
- **Solution**: Ensure you've downloaded and extracted the checkpoint
- Verify the path points to the directory (not the zip file)
- Check that `model.safetensors` and `config.json` exist

**Issue**: "VeCLIP image preprocessor not available"
- **Solution**: Install TensorFlow and ensure `ml-veclip/clip_processor.py` is accessible
- Activate the veclip conda environment: `conda activate veclip`

**Issue**: "Download failed" or "404 Not Found"
- **Solution**: Verify the checkpoint name is correct
- Check Apple's developer assets page for available models
- Ensure the URL is correct: `https://docs-assets.developer.apple.com/ml-research/models/veclip/`

## Additional Resources

- **CLIP Models**: https://huggingface.co/models?search=clip
- **VeCLIP Repository**: https://github.com/apple/ml-veclip
- **VeCLIP Paper**: https://arxiv.org/abs/2310.07699
- **VeCLIP Checkpoint Guide**: See `benchmarks/VECLIP_CHECKPOINT_GUIDE.md` in this repository

## Quick Reference

### Download All Common VeCLIP Models

```bash
cd ml-veclip
./download_checkpoint.sh veclip_b16_3m
./download_checkpoint.sh veclip_b16_12m
./download_checkpoint.sh veclip_b16_100m
./download_checkpoint.sh veclip_b16_200m
```

### Verify CLIP Model Access

```python
from transformers import CLIPModel
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16")
print("✓ CLIP model loaded successfully")
```

### Verify VeCLIP Checkpoint

```bash
ls -la ml-veclip/checkpoints/veclip_b16_100m/
# Should show: model.safetensors  config.json
```

