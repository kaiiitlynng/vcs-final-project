# CLIP vs VeCLIP Benchmark Commands

This guide provides commands to benchmark **OpenAI CLIP-B/16** against **VeCLIP-B/16** models trained on different data scales (3M, 12M, 100M, 200M, 300M).

## Prerequisites

1. **Download VeCLIP checkpoints** (if not already downloaded):
   ```bash
   cd ml-veclip
   ./download_checkpoint.sh veclip_b16_3m
   ./download_checkpoint.sh veclip_b16_12m
   ./download_checkpoint.sh veclip_b16_100m
   ./download_checkpoint.sh veclip_b16_200m
   # Note: 300M model may not be available as a separate checkpoint
   # Check ml-veclip/README.md for available models
   ```

2. **Activate the veclip conda environment** (if using separate environments):
   ```bash
   conda activate veclip
   ```

## Benchmark Commands

### Individual Model Benchmarks

#### 1. OpenAI CLIP-B/16 (Baseline)
```bash
python benchmarks/benchmark_main.py \
    --models openai/clip-vit-base-patch16 \
    --model-names clip-b16 \
    --device mps \
    --dataset synthetic \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip
```

#### 2. VeCLIP-B/16 (3M data)
```bash
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_3m \
    --model-names veclip-b16-3m \
    --model-types veclip \
    --device mps \
    --dataset synthetic \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip
```

#### 3. VeCLIP-B/16 (12M data)
```bash
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_12m \
    --model-names veclip-b16-12m \
    --model-types veclip \
    --device mps \
    --dataset synthetic \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip
```

#### 4. VeCLIP-B/16 (100M data)
```bash
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_100m \
    --model-names veclip-b16-100m \
    --model-types veclip \
    --device mps \
    --dataset synthetic \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip
```

#### 5. VeCLIP-B/16 (200M data)
```bash
python benchmarks/benchmark_main.py \
    --models ml-veclip/checkpoints/veclip_b16_200m \
    --model-names veclip-b16-200m \
    --model-types veclip \
    --device mps \
    --dataset synthetic \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip
```

### Batch Comparison (All Models at Once)

#### Compare CLIP-B/16 vs All VeCLIP Models
```bash
python benchmarks/benchmark_main.py \
    --models \
        openai/clip-vit-base-patch16 \
        ml-veclip/checkpoints/veclip_b16_3m \
        ml-veclip/checkpoints/veclip_b16_12m \
        ml-veclip/checkpoints/veclip_b16_100m \
        ml-veclip/checkpoints/veclip_b16_200m \
    --model-names \
        clip-b16 \
        veclip-b16-3m \
        veclip-b16-12m \
        veclip-b16-100m \
        veclip-b16-200m \
    --model-types \
        clip \
        veclip \
        veclip \
        veclip \
        veclip \
    --device mps \
    --dataset synthetic \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip
```

## Dataset-Specific Benchmarks

### COCO Dataset
```bash
python benchmarks/benchmark_main.py \
    --models \
        openai/clip-vit-base-patch16 \
        ml-veclip/checkpoints/veclip_b16_3m \
        ml-veclip/checkpoints/veclip_b16_12m \
        ml-veclip/checkpoints/veclip_b16_100m \
        ml-veclip/checkpoints/veclip_b16_200m \
    --model-names \
        clip-b16 \
        veclip-b16-3m \
        veclip-b16-12m \
        veclip-b16-100m \
        veclip-b16-200m \
    --model-types \
        clip \
        veclip \
        veclip \
        veclip \
        veclip \
    --device mps \
    --dataset coco \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip_coco
```

### Flickr30K Dataset
```bash
python benchmarks/benchmark_main.py \
    --models \
        openai/clip-vit-base-patch16 \
        ml-veclip/checkpoints/veclip_b16_3m \
        ml-veclip/checkpoints/veclip_b16_12m \
        ml-veclip/checkpoints/veclip_b16_100m \
        ml-veclip/checkpoints/veclip_b16_200m \
    --model-names \
        clip-b16 \
        veclip-b16-3m \
        veclip-b16-12m \
        veclip-b16-100m \
        veclip-b16-200m \
    --model-types \
        clip \
        veclip \
        veclip \
        veclip \
        veclip \
    --device mps \
    --dataset flickr30k \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --output-dir benchmarks/results/clip_vs_veclip_flickr30k
```

## Quick Test Commands (Faster, Smaller Scale)

For quick testing with fewer samples:

```bash
# Quick test: CLIP vs VeCLIP 3M
python benchmarks/benchmark_main.py \
    --models \
        openai/clip-vit-base-patch16 \
        ml-veclip/checkpoints/veclip_b16_3m \
    --model-names \
        clip-b16 \
        veclip-b16-3m \
    --model-types \
        clip \
        veclip \
    --device mps \
    --dataset synthetic \
    --num-samples 100 \
    --batch-sizes 1 8 \
    --num-latency-runs 100 \
    --num-throughput-iterations 10 \
    --output-dir benchmarks/results/quick_test
```

## MPS-Specific Test Commands

### Test VeCLIP Models with MPS (Verification)
```bash
# Test each VeCLIP model individually with MPS
python benchmarks/test_veclip_mps.py \
    --model-path ml-veclip/checkpoints/veclip_b16_3m \
    --num-samples 10

python benchmarks/test_veclip_mps.py \
    --model-path ml-veclip/checkpoints/veclip_b16_12m \
    --num-samples 10

python benchmarks/test_veclip_mps.py \
    --model-path ml-veclip/checkpoints/veclip_b16_100m \
    --num-samples 10

python benchmarks/test_veclip_mps.py \
    --model-path ml-veclip/checkpoints/veclip_b16_200m \
    --num-samples 10
```

## Analysis Commands

After running benchmarks, analyze the results:

```bash
# Analyze combined results
python benchmarks/analyze_results.py \
    --input benchmarks/results/clip_vs_veclip
```

## Expected Results Structure

After running benchmarks, you'll have:

```
benchmarks/results/clip_vs_veclip/
├── clip-b16_YYYYMMDD_HHMMSS.json
├── veclip-b16-3m_YYYYMMDD_HHMMSS.json
├── veclip-b16-12m_YYYYMMDD_HHMMSS.json
├── veclip-b16-100m_YYYYMMDD_HHMMSS.json
├── veclip-b16-200m_YYYYMMDD_HHMMSS.json
└── combined_results.json
```

## Performance Expectations

Based on the VeCLIP paper, you should expect:

| Model | Data Scale | Expected Performance (COCO R@1 I2T) |
|-------|------------|-----------------------------------|
| CLIP-B/16 | OpenAI dataset | ~47% |
| VeCLIP-B/16 | 3M | ~22% |
| VeCLIP-B/16 | 12M | ~48% |
| VeCLIP-B/16 | 100M | ~65% |
| VeCLIP-B/16 | 200M | ~67% |

**Note:** These are accuracy metrics from the paper. Your benchmark will measure **computational efficiency** (latency, throughput, memory), not accuracy.

## Customization Options

### Adjust Batch Sizes
```bash
--batch-sizes 1 4 8 16 32 64  # Add more batch sizes
```

### Adjust Number of Samples
```bash
--num-samples 5000  # Use more samples for more stable results
```

### Skip Component Profiling (Faster)
```bash
--skip-component-profiling  # Skip detailed component-level profiling
```

### Use Different Device
```bash
--device cuda    # For NVIDIA GPUs
--device cpu     # For CPU-only
--device auto    # Auto-detect best available
```

## Troubleshooting

### Issue: VeCLIP models fail to load
- **Solution**: Ensure checkpoints are downloaded and extracted
- Verify path: `ls ml-veclip/checkpoints/veclip_b16_*`

### Issue: MPS not available
- **Solution**: Use `--device cpu` or `--device cuda` if available
- Check: `python -c "import torch; print(torch.backends.mps.is_available())"`

### Issue: Out of memory
- **Solution**: Reduce batch sizes: `--batch-sizes 1 4 8`
- Reduce samples: `--num-samples 500`

## Full Example Script

Save this as `run_clip_vs_veclip_benchmark.sh`:

```bash
#!/bin/bash
# Full benchmark comparing CLIP-B/16 vs all VeCLIP-B/16 models

OUTPUT_DIR="benchmarks/results/clip_vs_veclip"
DATASET="synthetic"  # Change to 'coco' or 'flickr30k' as needed
NUM_SAMPLES=1000
DEVICE="mps"  # Change to 'cuda' or 'cpu' as needed

echo "Running CLIP vs VeCLIP benchmarks..."
echo "Output directory: $OUTPUT_DIR"
echo "Dataset: $DATASET"
echo "Device: $DEVICE"
echo ""

python benchmarks/benchmark_main.py \
    --models \
        openai/clip-vit-base-patch16 \
        ml-veclip/checkpoints/veclip_b16_3m \
        ml-veclip/checkpoints/veclip_b16_12m \
        ml-veclip/checkpoints/veclip_b16_100m \
        ml-veclip/checkpoints/veclip_b16_200m \
    --model-names \
        clip-b16 \
        veclip-b16-3m \
        veclip-b16-12m \
        veclip-b16-100m \
        veclip-b16-200m \
    --model-types \
        clip \
        veclip \
        veclip \
        veclip \
        veclip \
    --device $DEVICE \
    --dataset $DATASET \
    --num-samples $NUM_SAMPLES \
    --batch-sizes 1 8 16 32 \
    --output-dir $OUTPUT_DIR

echo ""
echo "Benchmark complete! Results saved to: $OUTPUT_DIR"
echo "Run analysis with: python benchmarks/analyze_results.py --input $OUTPUT_DIR"
```

Make it executable:
```bash
chmod +x run_clip_vs_veclip_benchmark.sh
./run_clip_vs_veclip_benchmark.sh
```

