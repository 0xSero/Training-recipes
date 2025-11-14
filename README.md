# GPU Training Recipes

**Hardware Configuration:**
- 6x RTX 3090 GPUs (144GB VRAM total, 24GB per GPU)
- 512GB DDR4 RAM
- Target: Fast, practical training runs (6-8 hours max)

## Three Training Recipes

This repository contains three optimized training recipes for your specific hardware:

### 1. 🎯 **LoRA Training** (PRIORITY) - `./1-lora-training/`
Fast LoRA training on 8-110B models with proper benchmarking.

**Examples:**
- Granite-3.0-8B for domain-specific tasks (Solidity, 3D printing)
- Qwen2.5-14B/32B for coding/technical tasks
- Training time: 4-8 hours
- GPUs needed: 1-3 depending on model size

**Key Features:**
- Pre/post training benchmarks
- Loss tracking to avoid overfitting
- Optimized for fast iteration

### 2. 🔓 **Abliteration** - `./2-abliteration/`
Remove refusal mechanisms from large models (70B-110B in fp8).

**Examples:**
- Qwen2.5-72B-Instruct (fp8)
- Llama-3.1-70B-Instruct (fp8)
- Training time: 8-12 hours
- GPUs needed: 4-6 for 70B+ models

### 3. 🏗️ **Small Model Training** - `./3-small-model-training/`
Train compact, specialized models from scratch.

**Examples:**
- 1B-3B parameter models
- Specific task optimization (code completion, reasoning)
- Training time: 12-24 hours
- GPUs needed: 1-2

## Quick Start

Each directory contains:
- `README.md` - Step-by-step guide
- `requirements.txt` - Python dependencies
- `configs/` - Training configurations
- `scripts/` - Training and evaluation scripts
- `examples/` - Real-world examples with datasets

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install base requirements
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate bitsandbytes peft datasets wandb
```

## Hardware Optimization

**GPU Memory Management:**
- Use gradient checkpointing for large models
- Batch size tuning per GPU count
- Mixed precision training (fp16/bf16)
- Flash Attention 2 where supported

**Multi-GPU Strategy:**
- 1-2 GPUs: Small LoRAs, inference testing
- 3-4 GPUs: Medium LoRAs (30B models), small abliteration
- 5-6 GPUs: Large LoRAs (70B+), full abliteration

## Common Issues & Solutions

### Loss Goes to 0 (Overfitting)
- Reduce learning rate (try 1e-5 instead of 1e-4)
- Increase LoRA dropout (0.1-0.2)
- Use more diverse dataset
- Early stopping with validation loss

### Inference Issues After Training
- Test with multiple generation configs
- Verify tokenizer wasn't modified
- Check merged model vs LoRA adapter loading
- Validate on held-out test set

### Training Too Slow
- Reduce sequence length (2048 → 1024)
- Increase batch size with gradient accumulation
- Use fewer GPUs with larger batches (sometimes faster)
- Enable Flash Attention 2

## Repository Structure

```
Training-recipes/
├── 1-lora-training/
│   ├── README.md
│   ├── requirements.txt
│   ├── configs/
│   │   ├── granite-8b-solidity.yaml
│   │   ├── qwen2.5-14b-3dprinting.yaml
│   │   └── qwen2.5-32b-coding.yaml
│   ├── scripts/
│   │   ├── train_lora.py
│   │   ├── evaluate.py
│   │   └── benchmark.py
│   └── examples/
│       ├── solidity-dataset/
│       └── 3dprinting-dataset/
│
├── 2-abliteration/
│   ├── README.md
│   ├── requirements.txt
│   ├── configs/
│   │   ├── qwen2.5-72b-ablate.yaml
│   │   └── llama3.1-70b-ablate.yaml
│   ├── scripts/
│   │   ├── abliterate.py
│   │   ├── test_refusal.py
│   │   └── generate_refusal_data.py
│   └── examples/
│       └── refusal-dataset/
│
└── 3-small-model-training/
    ├── README.md
    ├── requirements.txt
    ├── configs/
    │   ├── tiny-1b-reasoning.yaml
    │   └── small-3b-code.yaml
    ├── scripts/
    │   ├── train_from_scratch.py
    │   └── evaluate.py
    └── examples/
        └── reasoning-dataset/
```

## Next Steps

1. **Start with Recipe 1 (LoRA Training)** - Most practical and fastest to iterate
2. **Move to Recipe 2 (Abliteration)** - Once you have LoRA workflow down
3. **Experiment with Recipe 3** - For specialized use cases

Each recipe is self-contained with complete instructions!
