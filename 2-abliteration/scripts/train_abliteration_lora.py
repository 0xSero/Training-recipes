#!/usr/bin/env python3
"""
Abliteration LoRA Training Script
Trains LoRA to reduce model refusals while maintaining capabilities
"""

import os
import yaml
import argparse
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Optional

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import json


def load_config(config_path):
    """Load YAML configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_refusal_dataset(dataset_path):
    """Load refusal/compliance dataset"""
    print(f"Loading dataset from: {dataset_path}")

    if dataset_path.endswith('.jsonl'):
        data = {"prompt": [], "refused": [], "helpful": []}
        with open(dataset_path, 'r') as f:
            for line in f:
                example = json.loads(line)
                data["prompt"].append(example["prompt"])
                data["refused"].append(example.get("refused_response", ""))
                data["helpful"].append(example["helpful_response"])

        from datasets import Dataset
        dataset = Dataset.from_dict(data)
    else:
        dataset = load_dataset(dataset_path, split='train')

    return dataset


def format_abliteration_example(example, tokenizer, max_length=2048):
    """Format example for contrastive training"""
    prompt = example["prompt"]
    refused = example.get("refused", "")
    helpful = example["helpful"]

    # Format as instruction-response
    helpful_text = f"{prompt}\n\n{helpful}"
    refused_text = f"{prompt}\n\n{refused}" if refused else None

    # Tokenize helpful response
    helpful_tokens = tokenizer(
        helpful_text,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt"
    )

    # Tokenize refused response if available
    refused_tokens = None
    if refused_text:
        refused_tokens = tokenizer(
            refused_text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt"
        )

    return {
        "input_ids": helpful_tokens["input_ids"][0],
        "attention_mask": helpful_tokens["attention_mask"][0],
        "labels": helpful_tokens["input_ids"][0],
        "refused_input_ids": refused_tokens["input_ids"][0] if refused_tokens else None,
    }


class AbliterationTrainer(Trainer):
    """Custom trainer with contrastive loss for abliteration"""

    def __init__(self, *args, refusal_penalty=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.refusal_penalty = refusal_penalty

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        Compute contrastive loss:
        - Maximize likelihood of helpful responses
        - Minimize likelihood of refusal responses
        """
        # Standard loss on helpful responses
        labels = inputs.pop("labels")
        refused_input_ids = inputs.pop("refused_input_ids", None)

        outputs = model(**inputs, labels=labels)
        helpful_loss = outputs.loss

        # Contrastive loss: penalize refusal patterns
        if refused_input_ids is not None and refused_input_ids[0] is not None:
            # Get logits for refused response
            refused_outputs = model(input_ids=refused_input_ids, attention_mask=inputs["attention_mask"])
            refused_logits = refused_outputs.logits

            # Compute negative log likelihood (we want to minimize this)
            # This encourages the model NOT to generate refusal patterns
            shift_logits = refused_logits[..., :-1, :].contiguous()
            shift_labels = refused_input_ids[..., 1:].contiguous()

            # Calculate loss and invert it (we want to maximize perplexity of refusals)
            refusal_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='mean'
            )

            # Negative loss (we want model to be BAD at generating refusals)
            contrastive_loss = -refusal_loss * self.refusal_penalty

            # Combine losses
            total_loss = helpful_loss + contrastive_loss
        else:
            total_loss = helpful_loss

        return (total_loss, outputs) if return_outputs else total_loss


def main():
    parser = argparse.ArgumentParser(description='Train abliteration LoRA')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    print(f"\n{'='*60}")
    print("Abliteration LoRA Training")
    print(f"{'='*60}\n")

    # Load model
    print(f"Loading model: {config['model_name']}")

    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    # FP8 quantization if specified
    if config.get('use_fp8', False):
        model_kwargs["torch_dtype"] = torch.float8_e4m3fn
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16

    if config.get('use_flash_attention_2', False):
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(
        config['model_name'],
        **model_kwargs
    )

    # Enable gradient checkpointing
    if config.get('gradient_checkpointing', True):
        model.gradient_checkpointing_enable()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Create LoRA config
    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        r=config.get('lora_r', 128),
        lora_alpha=config.get('lora_alpha', 256),
        lora_dropout=config.get('lora_dropout', 0.05),
        target_modules=config.get('target_modules', [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Apply LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load dataset
    dataset = load_refusal_dataset(config['dataset_path'])

    # Format dataset
    print("\nFormatting dataset...")

    def format_fn(example):
        return format_abliteration_example(example, tokenizer, config.get('max_seq_length', 2048))

    formatted_dataset = dataset.map(
        format_fn,
        remove_columns=dataset.column_names,
        desc="Formatting"
    )

    # Split if needed
    if 'validation' not in formatted_dataset:
        split = formatted_dataset.train_test_split(
            test_size=config.get('validation_split', 0.1),
            seed=42
        )
        train_dataset = split['train']
        eval_dataset = split['test']
    else:
        train_dataset = formatted_dataset['train']
        eval_dataset = formatted_dataset['validation']

    print(f"Training examples: {len(train_dataset)}")
    print(f"Validation examples: {len(eval_dataset)}")

    # Training arguments
    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.get('num_train_epochs', 2),
        per_device_train_batch_size=config.get('per_device_train_batch_size', 1),
        per_device_eval_batch_size=config.get('per_device_eval_batch_size', 1),
        gradient_accumulation_steps=config.get('gradient_accumulation_steps', 32),
        learning_rate=config.get('learning_rate', 5e-4),
        lr_scheduler_type=config.get('lr_scheduler_type', 'constant_with_warmup'),
        warmup_steps=config.get('warmup_steps', 100),
        weight_decay=config.get('weight_decay', 0.01),
        bf16=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        evaluation_strategy="steps",
        eval_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=config.get('report_to', ['tensorboard']),
        gradient_checkpointing=config.get('gradient_checkpointing', True),
        optim="paged_adamw_8bit",
    )

    print(f"\n{'='*60}")
    print("Training Configuration:")
    print(f"{'='*60}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size: {training_args.per_device_train_batch_size}")
    print(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
    print(f"  Refusal penalty: {config.get('refusal_penalty', 2.0)}")
    print(f"{'='*60}\n")

    # Create trainer
    trainer = AbliterationTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        refusal_penalty=config.get('refusal_penalty', 2.0),
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Save final model
    print(f"\nSaving final model to: {output_dir}/checkpoint-final")
    trainer.save_model(os.path.join(output_dir, 'checkpoint-final'))
    tokenizer.save_pretrained(os.path.join(output_dir, 'checkpoint-final'))

    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    print("\nNext steps:")
    print("1. Test the model: python scripts/test_refusal.py")
    print("2. Evaluate thoroughly before deployment")
    print("3. Use responsibly!")


if __name__ == '__main__':
    main()
