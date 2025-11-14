# Quick Start Guide

Get started with GPU training in minutes!

## Your Hardware
- 6x RTX 3090 GPUs (144GB VRAM total)
- 512GB DDR4 RAM

## Choose Your Recipe

### 🎯 Recipe 1: LoRA Training (RECOMMENDED START HERE)

**Best for**: Fast iteration, domain-specific models, learning the basics

**Time**: 4-8 hours

**Example**: Train Granite-8B on Solidity smart contracts

```bash
# 1. Install dependencies
cd 1-lora-training
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Prepare dataset
cd examples/solidity-dataset
python prepare_dataset.py

# 3. Train (uses 1 GPU, ~6 hours)
cd ../..
python scripts/train_lora.py --config configs/granite-8b-solidity.yaml

# 4. Evaluate
python scripts/benchmark.py \
  --base_model ibm-granite/granite-3.0-8b-instruct \
  --lora_path ./output/granite-8b-solidity/checkpoint-final \
  --test_set examples/solidity-dataset/test_set.jsonl

# 5. Test inference
python scripts/evaluate.py \
  --base_model ibm-granite/granite-3.0-8b-instruct \
  --lora_path ./output/granite-8b-solidity/checkpoint-final \
  --interactive
```

**Common issues you mentioned:**
- ✅ **Loss going to 0**: Fixed with early stopping and proper learning rate
- ✅ **Inference issues**: Benchmarking included to catch problems
- ✅ **Too slow**: Optimized configs for your hardware

### 🔓 Recipe 2: Abliteration

**Best for**: Removing excessive refusals from large models

**Time**: 8-12 hours

**Example**: Abliterate Qwen2.5-72B

```bash
cd 2-abliteration
pip install -r requirements.txt

# Generate training data
python scripts/generate_refusal_data.py \
  --output examples/refusal-dataset/data.jsonl \
  --num_examples 1000 \
  --include_refusals

# Train (uses 4-5 GPUs, ~10 hours)
accelerate launch --num_processes=4 \
  scripts/train_abliteration_lora.py \
  --config configs/qwen2.5-72b-ablate.yaml

# Test results
python scripts/test_refusal.py \
  --base_model Qwen/Qwen2.5-72B-Instruct \
  --lora_path ./output/qwen2.5-72b-abliterated/checkpoint-final \
  --interactive
```

### 🏗️ Recipe 3: Small Model from Scratch

**Best for**: Learning, specialized use cases, deployment

**Time**: 12-24 hours

**Example**: Train 1B parameter reasoning model

```bash
cd 3-small-model-training
pip install -r requirements.txt

# Prepare dataset (use your own or download)
# Example: GSM8K for math reasoning
python -c "
from datasets import load_dataset
ds = load_dataset('gsm8k', 'main')
ds.save_to_disk('./data/reasoning/train')
"

# Train (uses 1 GPU, ~18 hours)
python scripts/train_from_scratch.py --config configs/small-1b-reasoning.yaml
```

## Recommended Learning Path

### Week 1: Master LoRA Training
1. Day 1-2: Train Granite-8B on Solidity dataset
2. Day 3-4: Try your own dataset (3D printing, coding, etc.)
3. Day 5-7: Scale up to Qwen2.5-32B

### Week 2: Advanced Techniques
1. Day 1-3: Experiment with abliteration on 70B model
2. Day 4-7: Train small model from scratch

## Hardware Usage Guide

| Task | GPUs to Use | Command |
|------|-------------|---------|
| 8B LoRA | 1 | `CUDA_VISIBLE_DEVICES=0 python ...` |
| 14B LoRA | 1-2 | `accelerate launch --num_processes=2 ...` |
| 32B LoRA | 2-3 | `accelerate launch --num_processes=3 ...` |
| 70B LoRA | 4-5 | `accelerate launch --num_processes=4 ...` |
| 70B Abliteration | 4-6 | `accelerate launch --num_processes=5 ...` |
| Small model training | 1-2 | `python ...` or `accelerate launch --num_processes=2 ...` |

## Tips for Success

### Data Quality
- Start with 1,000-5,000 high-quality examples
- Test on small subset first
- Always keep a validation set

### Avoid Overfitting (Your Main Issue!)
```yaml
# In your config:
early_stopping_patience: 5
learning_rate: 1e-4  # Lower than default
lora_dropout: 0.15  # Higher dropout
validation_split: 0.1  # Always validate
```

### Monitor Training
```bash
# Watch logs
tail -f output/*/logs/*.log

# Use Weights & Biases
wandb login
# Then training will auto-upload metrics
```

### Speed Up Training
1. Use Flash Attention 2: `use_flash_attention_2: true`
2. Use bf16: `bf16: true`
3. Increase batch size: `per_device_train_batch_size: 8`
4. Use fewer sequence length: `max_seq_length: 1024`

## Troubleshooting

### "CUDA out of memory"
1. Reduce batch size: `per_device_train_batch_size: 1`
2. Increase gradient accumulation: `gradient_accumulation_steps: 16`
3. Enable gradient checkpointing: `gradient_checkpointing: true`
4. Use fewer GPUs with same model (sometimes more efficient)

### Training too slow
1. Check GPU utilization: `nvidia-smi -l 1`
2. Should be >90% GPU utilization
3. If low: increase batch size
4. Enable Flash Attention if not already

### Loss goes to 0 but model outputs gibberish
**This is overfitting!**
1. Stop training early
2. Use checkpoint with best validation loss
3. Lower learning rate for next run
4. Add more diverse training data

### Model doesn't improve
1. Check learning rate isn't too low
2. Validate data format is correct
3. Ensure enough training data (>1000 examples)
4. Try higher LoRA rank: `lora_r: 128`

## Next Steps

After completing Quick Start:
1. Read the detailed README in each recipe folder
2. Customize configs for your specific use case
3. Experiment with different model sizes
4. Share your results!

## Getting Help

- Check the detailed READMEs in each recipe folder
- Review example configs in `configs/` directories
- Look at troubleshooting sections
- Common issues are documented in each README

## Important Notes

⚠️ **Training takes time**: Don't expect instant results. Even "fast" training is 4+ hours.

✅ **Start small**: Use 8B models first, scale up once you understand the process.

📊 **Monitor closely**: Watch validation loss to catch overfitting early.

🔄 **Iterate**: First run rarely perfect. Use what you learn to improve.

Happy training! 🚀
