# LoRA Training Recipe

**Priority: HIGH** | **Time: 4-8 hours** | **GPUs: 1-3**

This recipe shows how to train high-quality LoRAs on models from 8B to 110B parameters with proper benchmarking and avoiding common pitfalls (loss → 0, inference issues).

## Hardware Requirements by Model Size

| Model Size | GPUs Needed | VRAM Usage | Batch Size | Training Time |
|------------|-------------|------------|------------|---------------|
| 8B (Granite, Llama-3.1) | 1 | ~20GB | 4-8 | 4-6 hours |
| 14B (Qwen2.5) | 1-2 | ~24-36GB | 2-4 | 5-7 hours |
| 30B (Qwen2.5, Granite MoE) | 2-3 | ~48-60GB | 1-2 | 6-8 hours |
| 70B (Qwen2.5, Llama-3.1) | 4-5 | ~80-100GB | 1 | 8-12 hours |

## Quick Start

### 1. Install Dependencies

```bash
cd 1-lora-training

# Create environment
python -m venv venv
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### 2. Choose Your Recipe

We provide three tested recipes:

#### A. **Granite-3.0-8B-Instruct** (Recommended for first try)
- Fast iteration (4-6 hours)
- Excellent quality
- Great for domain-specific tasks

```bash
python scripts/train_lora.py --config configs/granite-8b-solidity.yaml
```

#### B. **Qwen2.5-14B-Instruct**
- Balance of speed and capability
- Strong coding performance

```bash
python scripts/train_lora.py --config configs/qwen2.5-14b-3dprinting.yaml
```

#### C. **Qwen2.5-32B-Instruct**
- Maximum quality
- Requires 3 GPUs

```bash
python scripts/train_lora.py --config configs/qwen2.5-32b-coding.yaml
```

### 3. Monitor Training

```bash
# View logs
tail -f training_logs/latest.log

# Or use Weights & Biases
wandb login
# Dashboard will show live metrics
```

### 4. Evaluate Results

```bash
# Run benchmark before/after comparison
python scripts/benchmark.py --model_name your_model --lora_path ./output/checkpoint-final

# Test specific prompts
python scripts/evaluate.py --config configs/granite-8b-solidity.yaml --checkpoint ./output/checkpoint-final
```

## Detailed Walkthrough: Solidity Smart Contract LoRA

This example trains a model to generate Solidity smart contracts.

### Step 1: Prepare Dataset

We'll use the **SmartContractGPT** dataset from GitHub:

```bash
cd examples/solidity-dataset

# Download the dataset
git clone https://github.com/jinan159/SmartContractGPT-dataset.git
cd SmartContractGPT-dataset

# Or use Hugging Face dataset
python -c "
from datasets import load_dataset
ds = load_dataset('mwritescode/slither-audited-smart-contracts-cleaned')
ds.save_to_disk('./solidity_contracts')
"
```

**Real GitHub Datasets:**
- [mwritescode/slither-audited-smart-contracts](https://huggingface.co/datasets/mwritescode/slither-audited-smart-contracts-cleaned) - 57k Solidity contracts
- [Zellic/smart-contract-fiesta](https://huggingface.co/datasets/Zellic/smart-contract-fiesta) - 138k contracts
- [codeparrot/github-code](https://huggingface.co/datasets/codeparrot/github-code) - Filter for Solidity

### Step 2: Format Data

Create `examples/solidity-dataset/format_data.py`:

```python
from datasets import load_dataset, Dataset
import json

# Load dataset
ds = load_dataset('mwritescode/slither-audited-smart-contracts-cleaned', split='train')

# Format as instruction-response pairs
def format_example(example):
    return {
        "instruction": f"Write a Solidity smart contract with the following functionality: {example['description'] if 'description' in example else 'Create a secure contract'}",
        "input": "",
        "output": example['source_code']
    }

# Process and save
formatted = ds.map(format_example, remove_columns=ds.column_names)
formatted.save_to_disk('./formatted_solidity')
print(f"Saved {len(formatted)} examples")
```

Run it:
```bash
python examples/solidity-dataset/format_data.py
```

### Step 3: Configure Training

Edit `configs/granite-8b-solidity.yaml`:

```yaml
# Model configuration
model_name: "ibm-granite/granite-3.0-8b-instruct"
use_flash_attention_2: true
load_in_4bit: false  # Use 4bit for 70B+ models
load_in_8bit: false

# LoRA configuration
lora_r: 64  # Rank - higher = more capacity but slower
lora_alpha: 128  # Scaling factor (usually 2x rank)
lora_dropout: 0.1  # Prevent overfitting
target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

# Training configuration
num_train_epochs: 3
per_device_train_batch_size: 4
gradient_accumulation_steps: 4  # Effective batch size = 4 * 4 = 16
learning_rate: 2e-4
lr_scheduler_type: "cosine"
warmup_ratio: 0.03
max_seq_length: 2048

# Optimization
bf16: true
gradient_checkpointing: true
optim: "paged_adamw_8bit"

# Logging and saving
logging_steps: 10
save_steps: 100
save_total_limit: 3
output_dir: "./output/granite-8b-solidity"

# Dataset
dataset_path: "./examples/solidity-dataset/formatted_solidity"
validation_split: 0.05

# Evaluation
eval_steps: 50
evaluation_strategy: "steps"
load_best_model_at_end: true
metric_for_best_model: "eval_loss"

# Prevent overfitting (YOUR ISSUE!)
early_stopping_patience: 5  # Stop if no improvement
save_safetensors: true
```

### Step 4: Train

```bash
# Single GPU (8B model)
CUDA_VISIBLE_DEVICES=0 python scripts/train_lora.py --config configs/granite-8b-solidity.yaml

# Multi-GPU (14B+ models)
accelerate launch --num_processes=2 scripts/train_lora.py --config configs/qwen2.5-14b-3dprinting.yaml

# Multi-GPU (30B+ models) - Use DeepSpeed
accelerate launch --config_file configs/deepspeed_zero2.yaml scripts/train_lora.py --config configs/qwen2.5-32b-coding.yaml
```

### Step 5: Prevent Loss → 0 (Overfitting)

**Signs of overfitting:**
- Train loss goes to 0 or near 0
- Validation loss increases
- Model generates gibberish or repeats training data exactly

**Solutions in config:**

```yaml
# 1. Lower learning rate
learning_rate: 1e-4  # Instead of 2e-4

# 2. Increase dropout
lora_dropout: 0.15  # Instead of 0.1

# 3. Early stopping
early_stopping_patience: 3

# 4. More regularization
weight_decay: 0.01

# 5. Smaller LoRA rank
lora_r: 32  # Instead of 64

# 6. Fewer epochs
num_train_epochs: 2  # Instead of 3
```

### Step 6: Test Inference

```bash
python scripts/evaluate.py \
  --base_model ibm-granite/granite-3.0-8b-instruct \
  --lora_path ./output/granite-8b-solidity/checkpoint-final \
  --prompt "Write a Solidity ERC20 token contract with minting and burning functions"
```

Expected output:
```solidity
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

import "@openzeppelin/contracts/token/ERC20/ERC20.sol";
...
```

### Step 7: Benchmark Before/After

```bash
python scripts/benchmark.py \
  --base_model ibm-granite/granite-3.0-8b-instruct \
  --lora_path ./output/granite-8b-solidity/checkpoint-final \
  --test_set ./examples/solidity-dataset/test_set.jsonl \
  --output_file ./results/solidity_benchmark.json
```

Metrics tracked:
- **Perplexity**: Lower is better (base vs fine-tuned)
- **BLEU Score**: Code similarity
- **Pass@k**: Functional correctness (if test cases available)
- **Generation Quality**: Manual review of 10 samples

## Real-World Dataset Examples

### 3D Printing (G-code Generation)

**GitHub Examples:**
- [kaggle/3d-printing-dataset](https://huggingface.co/datasets/Matthijs/snacks) - 3D printing Q&A
- [PrusaSlicer profiles](https://github.com/prusa3d/PrusaSlicer/tree/master/resources/profiles)

```python
# examples/3dprinting-dataset/create_dataset.py
from datasets import Dataset
import json

# Create instruction dataset
data = {
    "instruction": [
        "Generate G-code for a 20mm calibration cube",
        "Create a print profile for flexible filament (TPU)",
        "Write G-code for a temperature tower from 190-220°C"
    ],
    "output": [
        "G28 ; Home all axes\nG1 Z0.2 F3000 ; Move to layer height\n...",
        "bed_temperature = 50\nprint_temperature = 230\nprint_speed = 20\n...",
        "M104 S220 ; Set temp 220\nG28 ; Home\n..."
    ]
}

ds = Dataset.from_dict(data)
ds.save_to_disk('./formatted_3dprinting')
```

### Coding Assistant

**GitHub Examples:**
- [bigcode/the-stack-v2](https://huggingface.co/datasets/bigcode/the-stack-v2) - 3TB of code
- [m-a-p/Code-Feedback](https://huggingface.co/datasets/m-a-p/Code-Feedback) - Code instruction
- [ise-uiuc/Magicoder-Evol-Instruct-110K](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K)

```bash
# Use pre-formatted dataset
python scripts/train_lora.py --config configs/qwen2.5-14b-coding.yaml \
  --dataset ise-uiuc/Magicoder-Evol-Instruct-110K
```

## Advanced: Multi-GPU Training with DeepSpeed

For 30B+ models, use DeepSpeed ZeRO-2:

```bash
# Create accelerate config
accelerate config

# Choose:
# - DeepSpeed
# - ZeRO-2
# - BF16
# - All 6 GPUs (or subset)

# Train
accelerate launch scripts/train_lora.py --config configs/qwen2.5-32b-coding.yaml
```

Or use our pre-made config:

```yaml
# configs/deepspeed_zero2.yaml
compute_environment: LOCAL_MACHINE
deepspeed_config:
  deepspeed_config_file: configs/ds_zero2_config.json
  zero3_init_flag: false
distributed_type: DEEPSPEED
num_machines: 1
num_processes: 3  # Use 3 GPUs
```

```json
// configs/ds_zero2_config.json
{
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": 1.0,
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },
    "allgather_partitions": true,
    "reduce_scatter": true
  },
  "bf16": {
    "enabled": true
  }
}
```

## Troubleshooting

### Issue: "CUDA out of memory"

**Solutions:**
1. Reduce batch size: `per_device_train_batch_size: 2` → `1`
2. Increase gradient accumulation: `gradient_accumulation_steps: 4` → `8`
3. Enable gradient checkpointing: `gradient_checkpointing: true`
4. Reduce sequence length: `max_seq_length: 2048` → `1024`
5. Use 4-bit quantization: `load_in_4bit: true`

### Issue: "Loss goes to 0 but model outputs gibberish"

**This is overfitting!** Solutions:
1. Lower learning rate: `learning_rate: 1e-4`
2. Increase dropout: `lora_dropout: 0.2`
3. Reduce epochs: `num_train_epochs: 2`
4. Add more diverse data
5. Use validation set for early stopping

### Issue: "Training is too slow"

**Solutions:**
1. Enable Flash Attention 2: `use_flash_attention_2: true`
2. Use bf16: `bf16: true` (faster than fp16 on 3090)
3. Increase batch size: `per_device_train_batch_size: 8`
4. Use fewer GPUs with larger batches (sometimes faster)
5. Reduce max_seq_length to 1024 or 512

### Issue: "Model doesn't improve"

**Solutions:**
1. Increase learning rate: `learning_rate: 5e-4`
2. Increase LoRA rank: `lora_r: 128`
3. Train longer: `num_train_epochs: 4`
4. Check data quality and format
5. Use larger base model

## Example Training Output

```
Epoch 1/3:  [========>                        ] 25% | Loss: 2.34 | LR: 1.5e-4 | 1.2 it/s
Epoch 1/3:  [================>                ] 50% | Loss: 1.87 | LR: 2.0e-4 | 1.2 it/s
Epoch 1/3:  [========================>        ] 75% | Loss: 1.54 | LR: 1.8e-4 | 1.2 it/s
Epoch 1/3:  [================================>] 100% | Loss: 1.32 | LR: 1.5e-4 | 1.2 it/s

Validation: Loss: 1.45 | Perplexity: 4.26

Epoch 2/3:  [========>                        ] 25% | Loss: 1.18 | LR: 1.2e-4 | 1.2 it/s
...

Training completed in 4h 23m
Best checkpoint: checkpoint-1200 (eval_loss: 1.38)
```

## Next Steps

1. **Test your LoRA**: Run evaluation script
2. **Merge weights** (optional): For deployment
3. **Try abliteration**: Move to Recipe 2
4. **Share your results**: Create a model card on HuggingFace

## Additional Resources

- [PEFT Documentation](https://huggingface.co/docs/peft)
- [Axolotl Training Framework](https://github.com/OpenAccess-AI-Collective/axolotl) - Alternative to our scripts
- [Unsloth](https://github.com/unslothai/unsloth) - Faster LoRA training (2x speedup)
- [LLM Fine-tuning Guide](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
