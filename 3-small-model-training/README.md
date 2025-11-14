# Small Model Training from Scratch

**Priority: LOW** | **Time: 12-24 hours** | **GPUs: 1-2**

This recipe shows how to train small, specialized language models (1B-3B parameters) from scratch. These models are:
- Fast to train (12-24 hours on 1-2 GPUs)
- Efficient to deploy (run on CPU or mobile)
- Specialized for specific tasks
- Great for learning model architecture and training dynamics

## Why Train from Scratch?

**Advantages:**
- Full control over architecture and tokenizer
- No bias from pre-training data
- Smaller, faster, more efficient
- Learn deeply about model training

**Disadvantages:**
- Requires more data than fine-tuning
- Won't match large pre-trained models' general capabilities
- More experimentation needed

## Hardware Requirements

| Model Size | GPUs | VRAM | Training Time | Best For |
|------------|------|------|---------------|----------|
| 350M params | 1 | 12GB | 8-12 hours | Code completion, specific domains |
| 1B params | 1 | 20GB | 12-18 hours | Reasoning tasks, Q&A |
| 3B params | 2 | 40GB | 18-24 hours | General assistance, specialized tasks |

## Quick Start

### Option 1: Train a Code Completion Model (Fastest)

```bash
cd 3-small-model-training

# Install dependencies
pip install -r requirements.txt

# Download code dataset
python scripts/prepare_code_dataset.py --language python --size 5GB

# Train model
python scripts/train_from_scratch.py --config configs/tiny-350m-code.yaml
```

### Option 2: Train a Reasoning Model

```bash
# Download reasoning dataset
python scripts/prepare_reasoning_dataset.py

# Train
python scripts/train_from_scratch.py --config configs/small-1b-reasoning.yaml
```

## Detailed Walkthrough: 1B Reasoning Model

Let's train a 1B parameter model specialized for chain-of-thought reasoning.

### Step 1: Define Model Architecture

```python
# configs/architecture/small-1b.yaml
model_type: "gpt2"  # Or "llama", "mistral"

# Architecture params
vocab_size: 32000
hidden_size: 2048
num_hidden_layers: 24
num_attention_heads: 16
intermediate_size: 8192  # 4x hidden_size
max_position_embeddings: 2048

# Activation and normalization
hidden_act: "gelu"
layer_norm_eps: 1e-5
attention_dropout: 0.1
residual_dropout: 0.1

# Efficiency
use_flash_attention: true
gradient_checkpointing: true
```

### Step 2: Prepare Training Data

**High-quality datasets for small models:**

1. **Code Completion** (most data-efficient)
   - [bigcode/the-stack-dedup](https://huggingface.co/datasets/bigcode/the-stack-dedup)
   - [codeparrot/github-code](https://huggingface.co/datasets/codeparrot/github-code)
   - Filter for Python, JavaScript, etc.

2. **Reasoning Tasks**
   - [gsm8k](https://huggingface.co/datasets/gsm8k) - Math problems
   - [openai/grade-school-math](https://huggingface.co/datasets/openai/gsm8k)
   - [chain-of-thought-hub](https://github.com/FranxYao/chain-of-thought-hub)

3. **General Knowledge** (needs most data)
   - [c4](https://huggingface.co/datasets/c4) - Cleaned Common Crawl
   - [wikipedia](https://huggingface.co/datasets/wikipedia) - Wikipedia dumps
   - [books3](https://huggingface.co/datasets/bookcorpus) - Books

```bash
# Example: Prepare coding dataset
python scripts/prepare_code_dataset.py \
  --dataset codeparrot/github-code \
  --languages python,javascript,rust \
  --max_length 2048 \
  --output ./data/code_5gb \
  --size 5GB
```

### Step 3: Train Tokenizer

Small models need efficient tokenizers:

```python
# scripts/train_tokenizer.py
from tokenizers import (
    Tokenizer,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)

# BPE tokenizer
tokenizer = Tokenizer(models.BPE())

# Normalization
tokenizer.normalizer = normalizers.Sequence([
    normalizers.NFD(),
    normalizers.Lowercase(),
    normalizers.StripAccents(),
])

# Pre-tokenization
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()

# Train
trainer = trainers.BpeTrainer(
    vocab_size=32000,
    special_tokens=["<pad>", "<s>", "</s>", "<unk>", "<mask>"],
)

tokenizer.train(files=["./data/code_5gb/train.txt"], trainer=trainer)
tokenizer.save("./tokenizer/code-32k.json")
```

### Step 4: Configure Training

```yaml
# configs/small-1b-reasoning.yaml

# Model
model_config: "configs/architecture/small-1b.yaml"
tokenizer_path: "./tokenizer/reasoning-32k.json"

# Dataset
train_data: "./data/reasoning/train"
val_data: "./data/reasoning/val"
dataset_type: "text"  # or "jsonl", "parquet"
max_length: 2048

# Training hyperparameters
num_train_epochs: 3
per_device_train_batch_size: 8
gradient_accumulation_steps: 4
learning_rate: 3.0e-4
lr_scheduler_type: "cosine"
warmup_ratio: 0.05
weight_decay: 0.1
max_grad_norm: 1.0

# Optimization
bf16: true
gradient_checkpointing: true
optim: "adamw_torch_fused"

# Logging
logging_steps: 100
eval_steps: 500
save_steps: 1000
save_total_limit: 3

# Output
output_dir: "./output/small-1b-reasoning"
```

### Step 5: Train the Model

```bash
# Single GPU
python scripts/train_from_scratch.py --config configs/small-1b-reasoning.yaml

# Multi-GPU (2 GPUs)
accelerate launch --num_processes=2 scripts/train_from_scratch.py --config configs/small-1b-reasoning.yaml
```

**Training progress:**
```
Epoch 1/3:  [=====>                          ] 15% | Loss: 3.45 | LR: 1.2e-4 | 2500 tok/s
Epoch 1/3:  [==========>                     ] 30% | Loss: 2.87 | LR: 2.4e-4 | 2500 tok/s
Epoch 1/3:  [===============>                ] 50% | Loss: 2.34 | LR: 3.0e-4 | 2500 tok/s
Epoch 1/3:  [====================>           ] 65% | Loss: 2.12 | LR: 2.8e-4 | 2500 tok/s
Epoch 1/3:  [============================>   ] 90% | Loss: 1.98 | LR: 2.0e-4 | 2500 tok/s
Epoch 1/3:  [================================>] 100% | Loss: 1.87 | LR: 1.5e-4 | 2500 tok/s

Validation: Loss: 1.92 | Perplexity: 6.82

Estimated time remaining: 14h 23m
```

### Step 6: Evaluate

```bash
# Perplexity on validation set
python scripts/evaluate.py --model ./output/small-1b-reasoning/checkpoint-final --metric perplexity

# Task-specific evaluation
python scripts/evaluate.py --model ./output/small-1b-reasoning/checkpoint-final --task gsm8k

# Interactive testing
python scripts/interactive.py --model ./output/small-1b-reasoning/checkpoint-final
```

## Example: 350M Code Completion Model

This is the fastest to train and most useful for practical applications.

```bash
# 1. Prepare dataset (Python code)
python scripts/prepare_code_dataset.py \
  --dataset codeparrot/github-code \
  --languages python \
  --output ./data/python_code \
  --size 3GB \
  --filter_quality

# 2. Train tokenizer
python scripts/train_tokenizer.py \
  --input ./data/python_code \
  --vocab_size 32000 \
  --output ./tokenizer/python-32k

# 3. Train model (8-12 hours on single 3090)
python scripts/train_from_scratch.py --config configs/tiny-350m-code.yaml

# 4. Test
python scripts/test_code_completion.py --model ./output/tiny-350m-code
```

**Results:**
```python
# Input:
def fibonacci(n):
    """Calculate the nth Fibonacci number"""

# Model completion:
    if n <= 1:
        return n
    else:
        return fibonacci(n-1) + fibonacci(n-2)
```

## Training Tips

### Data Quality > Quantity

For small models, data quality matters more than quantity:
- ✓ **Filter for quality**: Remove duplicates, low-quality text
- ✓ **Domain-specific**: Focus on your target domain
- ✓ **Diverse**: Cover different styles and formats
- ✗ **Don't**: Just dump massive amounts of random text

### Optimal Hyperparameters for Small Models

```yaml
# Learning rate: Higher than large models
learning_rate: 3e-4  # vs 1e-4 for large models

# Batch size: Larger if possible
per_device_train_batch_size: 16
gradient_accumulation_steps: 2

# Warmup: Longer warmup helps
warmup_ratio: 0.05  # vs 0.01 for large models

# Weight decay: More regularization
weight_decay: 0.1  # vs 0.01 for large models

# Dropout: Prevent overfitting
attention_dropout: 0.1
residual_dropout: 0.1
```

### Monitoring Training

Watch these metrics:
1. **Training loss** should decrease steadily
2. **Validation loss** should track training loss (if diverges = overfitting)
3. **Perplexity** should decrease (target: <10 for good quality)
4. **Throughput** (tokens/sec) should be stable

### When to Stop Training

Stop if:
- ❌ Validation loss increases for 3 consecutive checks (overfitting)
- ❌ Training loss plateaus for too long
- ✓ Validation perplexity reaches target (<10)
- ✓ Manual testing shows good quality

## Architecture Choices

### GPT-2 Style (Simplest)
- **Best for**: Code, completion tasks
- **Pros**: Fast, simple, well-tested
- **Cons**: Older architecture

### Llama Style (Modern)
- **Best for**: General tasks, reasoning
- **Pros**: Better quality, rotary embeddings
- **Cons**: Slightly slower

### Minimal Transformer (Custom)
- **Best for**: Learning, experiments
- **Pros**: Full control
- **Cons**: More work, need to debug

## Example Configurations

### Tiny Code Model (350M)
```yaml
vocab_size: 32000
hidden_size: 1024
num_layers: 24
num_heads: 8
intermediate_size: 4096
max_position: 2048
```
**Training**: 8-12 hours, 1 GPU, 3GB data

### Small Reasoning Model (1B)
```yaml
vocab_size: 32000
hidden_size: 2048
num_layers: 24
num_heads: 16
intermediate_size: 8192
max_position: 2048
```
**Training**: 12-18 hours, 1 GPU, 10GB data

### Medium Assistant (3B)
```yaml
vocab_size: 32000
hidden_size: 2560
num_layers: 32
num_heads: 32
intermediate_size: 10240
max_position: 4096
```
**Training**: 18-24 hours, 2 GPUs, 50GB data

## Troubleshooting

### Loss Explodes (NaN)

**Solutions:**
1. Lower learning rate: `3e-4` → `1e-4`
2. Increase warmup: `warmup_ratio: 0.1`
3. Enable gradient clipping: `max_grad_norm: 1.0`
4. Use bf16 instead of fp16
5. Check data for corrupted examples

### Training Too Slow

**Solutions:**
1. Reduce sequence length: `2048` → `1024`
2. Increase batch size
3. Enable Flash Attention
4. Use gradient checkpointing (trades compute for memory)
5. Reduce model size

### Model Outputs Gibberish

**Solutions:**
1. Train longer (may be undertrained)
2. Check tokenizer is working correctly
3. Validate data format
4. Reduce learning rate
5. Add more dropout

### Overfitting

**Solutions:**
1. More data
2. Increase dropout: `0.1` → `0.2`
3. Increase weight decay: `0.1` → `0.15`
4. Early stopping
5. Reduce model size

## Deployment

### Quantization for Efficiency

```python
# Quantize to 4-bit for faster inference
from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    "./output/small-1b-reasoning/checkpoint-final",
    load_in_4bit=True,
    device_map="auto"
)

# Now runs on CPU efficiently!
```

### Export to ONNX

```bash
python scripts/export_onnx.py \
  --model ./output/small-1b-reasoning/checkpoint-final \
  --output model.onnx
```

### Export to TorchScript

```bash
python scripts/export_torchscript.py \
  --model ./output/small-1b-reasoning/checkpoint-final \
  --output model.pt
```

## Resources

- [nanoGPT](https://github.com/karpathy/nanoGPT) - Andrej Karpathy's minimal GPT
- [minGPT](https://github.com/karpathy/minGPT) - Educational GPT implementation
- [Cramming Paper](https://arxiv.org/abs/2212.14034) - Training language models in one GPU day
- [TinyStories](https://arxiv.org/abs/2305.07759) - Training small models on synthetic data

## Next Steps

1. **Start simple**: Try the 350M code model first
2. **Experiment**: Adjust architecture and hyperparameters
3. **Specialize**: Focus on specific tasks where small models excel
4. **Deploy**: Quantize and deploy for production use
5. **Iterate**: Use what you learn to train better models

Small models are a great way to learn about training while creating useful, deployable models!
