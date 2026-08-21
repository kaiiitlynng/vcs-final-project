# CLIP vs VeCLIP: Computational Efficiency Benchmarks

Systematic comparison of **inference efficiency** between [OpenAI CLIP](https://arxiv.org/abs/2103.00020) and [Apple VeCLIP](https://arxiv.org/abs/2310.07699) (ECCV 2024). VeCLIP improves accuracy via visual-enriched captions, but its computational cost at inference time is underexplored. This project measures latency, throughput, memory, and component-level cost across model scales and datasets.

## Research question

VeCLIP reports strong accuracy gains (+25.2% retrieval, +10.52% ImageNet) and data efficiency (comparable performance with ~14% of the data). **Does that come with higher inference cost?** This suite answers that by holding architecture size fixed and comparing CLIP vs VeCLIP under identical measurement protocols.

## What's included

| Component | Description |
|-----------|-------------|
| **Benchmark suite** (`benchmarks/`) | End-to-end latency, throughput, memory, and component profiling |
| **VeCLIP upstream** (`ml-veclip/`) | Apple's checkpoint loading + image preprocessor (vendored) |
| **Results** | Phase 1 base/large JSON results and comparison plots |
| **Paper drafts** | Methods/results LaTeX and writeups under `benchmarks/` |

**Supported devices:** CUDA (NVIDIA), MPS (Apple Silicon), and CPU.

**Models evaluated:**
- **Base:** CLIP ViT-B/16 vs VeCLIP-B/16 (VeCap 100M)
- **Large:** CLIP ViT-L/14 vs VeCap-DFN L/14

**Datasets:** COCO, Flickr30k, ImageNet-style synthetic, and general synthetic image–text pairs.

## Repository layout

```
vcs-final-project/
├── README.md                          # This file
├── setup_veclip_arm64.sh              # Apple Silicon conda + TensorFlow setup
├── EFFICIENCY_BENCHMARKING_GUIDE.md   # Full methodology guide
├── MPS_SETUP_GUIDE.md                 # Apple Metal (MPS) setup notes
├── benchmarks/
│   ├── benchmark_main.py              # Main CLI entry point
│   ├── benchmark_utils.py             # Latency / throughput / memory helpers
│   ├── data_utils.py                  # Dataset loading and dataloaders
│   ├── analyze_results.py             # Plots + summary reports
│   ├── compare_clip_veclip.py         # Per-dataset CLIP vs VeCLIP comparison
│   ├── run_benchmark.sh               # SLURM job script (HPC)
│   ├── requirements.txt
│   ├── results/                       # Raw JSON (phase1_base, phase1_large)
│   ├── comparison_results/            # Plots + markdown comparison reports
│   ├── METHODS_SECTION.md             # Experimental methods writeup
│   ├── RESULTS_SECTION.tex            # Results section draft
│   └── MODEL_SOURCES.md               # Checkpoint download instructions
└── ml-veclip/                         # VeCLIP repo (checkpoints, clip_processor)
    ├── clip_processor.py
    ├── download_checkpoint.sh
    └── checkpoints/                   # Downloaded VeCLIP / VeCap-DFN weights
```

## Quick start

### 1. Environment

```bash
conda create -n veclip-benchmark python=3.9 -y
conda activate veclip-benchmark

# NVIDIA CUDA (adjust CUDA index URL for your setup)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Benchmark dependencies
cd benchmarks
pip install -r requirements.txt
cd ..
```

**Apple Silicon (MPS):** use the provided setup script so TensorFlow (required for VeCLIP image preprocessing) installs correctly:

```bash
./setup_veclip_arm64.sh
conda activate veclip-arm64
cd benchmarks && pip install -r requirements.txt && cd ..
```

Verify the device:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

### 2. Download VeCLIP checkpoints

CLIP models load automatically from Hugging Face. VeCLIP must be downloaded manually:

```bash
cd ml-veclip
./download_checkpoint.sh veclip_b16_100m      # base experiments
./download_checkpoint.sh vecapdfn_clip_l14    # large experiments
cd ..
```

See [`benchmarks/MODEL_SOURCES.md`](benchmarks/MODEL_SOURCES.md) for all available checkpoints and manual `curl`/`wget` commands.

### 3. Run a quick benchmark

```bash
# CLIP only (synthetic data, auto device)
python benchmarks/benchmark_main.py \
    --models openai/clip-vit-base-patch16 \
    --model-names CLIP-B-16 \
    --dataset synthetic \
    --num-samples 100 \
    --batch-sizes 1 8 \
    --device auto \
    --output-dir benchmarks/results/smoke_test
```

### 4. Compare CLIP vs VeCLIP (base)

```bash
python benchmarks/benchmark_main.py \
    --models \
        openai/clip-vit-base-patch16 \
        ml-veclip/checkpoints/veclip_b16_100m \
    --model-names CLIP-B-16 veclip-b16-100m \
    --model-types clip veclip \
    --dataset coco \
    --num-samples 1000 \
    --batch-sizes 1 8 16 32 \
    --device auto \
    --output-dir benchmarks/results/phase1_base
```

### 5. Analyze and compare

```bash
# Generic plots + summary from a results directory
python benchmarks/analyze_results.py \
    --input benchmarks/results/phase1_base \
    --output benchmarks/results/phase1_base

# Side-by-side CLIP vs VeCLIP per dataset (base or large)
python benchmarks/compare_clip_veclip.py \
    --results-dir benchmarks/results/phase1_base \
    --phase base \
    --output-dir benchmarks/comparison_results
```

## Metrics

| Metric | What it measures | Notes |
|--------|------------------|--------|
| **Latency** | End-to-end time for one image–text pair (batch size 1) | Mean, median, P50/P95/P99 after warmup; device sync on GPU |
| **Throughput** | Samples/sec across batch sizes | Warmup + sustained iterations |
| **Memory** | Baseline, peak, and activation memory (GB) | CUDA / MPS only |
| **Component profiling** | Time spent in vision encoder, text encoder, etc. | Optional; skip with `--skip-component-profiling` |

Default protocol (see [`benchmarks/METHODS_SECTION.md`](benchmarks/METHODS_SECTION.md)): 10 warmup passes, 1000 latency runs, 100 throughput iterations, models run sequentially with cache clears between them.

## CLI reference (`benchmark_main.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--models` | *(required)* | Hugging Face IDs or local checkpoint dirs |
| `--model-names` | model paths | Display names in outputs |
| `--model-types` | auto-detect | `clip` or `veclip` per model |
| `--dataset` | `synthetic` | `coco`, `flickr30k`, `synthetic`, `imagenet` |
| `--num-samples` | `1000` | Samples loaded for the run |
| `--batch-sizes` | `1 8 16 32` | Throughput / memory batch sizes |
| `--num-latency-runs` | `1000` | Timed single-sample inferences |
| `--num-throughput-iterations` | `100` | Timed batched iterations |
| `--device` | `auto` | `cuda`, `mps`, `cpu`, or `auto` |
| `--output-dir` | `./benchmark_results` | JSON output directory |
| `--skip-component-profiling` | off | Skip per-module timing |

## HPC (SLURM)

```bash
# Edit models, paths, and email in the script first
nano benchmarks/run_benchmark.sh
sbatch benchmarks/run_benchmark.sh
squeue -u $USER
```

Results land under `benchmarks/results/<job_id>/`.

## Existing results

Precomputed Phase 1 results and figures live in the repo:

- **Raw JSON:** `benchmarks/results/phase1_base/`, `benchmarks/results/phase1_large/`
- **Plots & reports:** `benchmarks/comparison_results/`
  - [`comparison_report_base.md`](benchmarks/comparison_results/comparison_report_base.md)
  - [`comparison_report_large.md`](benchmarks/comparison_results/comparison_report_large.md)

**High-level takeaways** (device-dependent; see reports for full tables):

- **Base models:** Efficiency is close overall; dataset matters (e.g. VeCLIP can be faster on Flickr30k latency while CLIP is often faster on synthetic). Memory footprints are similar, with VeCLIP slightly lower peak memory in several settings.
- **Large models:** Behavior is more variable—tail latency and throughput gaps grow on some datasets (notably Flickr30k / COCO for VeCap-DFN L/14), while peak memory remains comparable.

For the paper-oriented writeup, see [`benchmarks/RESULTS_SECTION.tex`](benchmarks/RESULTS_SECTION.tex).

## Documentation index

| Doc | Purpose |
|-----|---------|
| [`EFFICIENCY_BENCHMARKING_GUIDE.md`](EFFICIENCY_BENCHMARKING_GUIDE.md) | Full methodology, instrumentation, analysis |
| [`benchmarks/README.md`](benchmarks/README.md) | Suite-focused quick start and CLI details |
| [`benchmarks/CLIP_VS_VECLIP_BENCHMARKS.md`](benchmarks/CLIP_VS_VECLIP_BENCHMARKS.md) | Ready-to-run command recipes |
| [`benchmarks/MODEL_SOURCES.md`](benchmarks/MODEL_SOURCES.md) | Where models come from and how to download them |
| [`benchmarks/VECLIP_CHECKPOINT_GUIDE.md`](benchmarks/VECLIP_CHECKPOINT_GUIDE.md) | Checkpoint layout and loading pitfalls |
| [`MPS_SETUP_GUIDE.md`](MPS_SETUP_GUIDE.md) | Apple Silicon / MPS verification |
| [`benchmarks/METHODS_SECTION.md`](benchmarks/METHODS_SECTION.md) | Methods prose for the report |
| [`ml-veclip/README.md`](ml-veclip/README.md) | Upstream VeCLIP project README |

## Troubleshooting

**CUDA / MPS OOM** — Reduce `--batch-sizes` and `--num-samples`.

**VeCLIP fails to load / preprocess** — Install TensorFlow (`tensorflow` or `tensorflow-macos` + `tensorflow-metal` on Apple Silicon), ensure `ml-veclip/clip_processor.py` is importable, and pass `--model-types veclip` with a path to the extracted checkpoint directory (must contain `model.safetensors` and `config.json`).

**Dataset download issues** — Fall back to `--dataset synthetic` while debugging; see `COCO_DATASET_STATUS.md` for COCO notes.

**Slow runs** — Lower `--num-latency-runs` / `--num-throughput-iterations` for smoke tests.

## References

- Lai et al., *VeCLIP: Improving CLIP Training via Visual-enriched Captions*, ECCV 2024. [arXiv:2310.07699](https://arxiv.org/abs/2310.07699)
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- [Apple ml-veclip](https://github.com/apple/ml-veclip) · [OpenAI CLIP on Hugging Face](https://huggingface.co/openai/clip-vit-base-patch16)

## License / attribution

Benchmarking code in this repository is part of a course final project (15-473). The `ml-veclip/` directory retains Apple's upstream license and contribution guidelines—see [`ml-veclip/LICENSE`](ml-veclip/LICENSE).
