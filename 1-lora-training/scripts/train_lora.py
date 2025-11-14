#!/usr/bin/env python3
"""
LoRA Training Script with Overfitting Prevention
Optimized for 6x RTX 3090 setup
"""

import os
import sys
import yaml
import argparse
import torch
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset, load_from_disk
from trl import SFTTrainer


def load_config(config_path):
    """Load YAML configuration file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_bnb_config(config):
    """Create BitsAndBytes quantization config"""
    if config.get('load_in_4bit', False):
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif config.get('load_in_8bit', False):
        return BitsAndBytesConfig(
            load_in_8bit=True,
        )
    return None


def load_model_and_tokenizer(config):
    """Load base model and tokenizer"""
    model_name = config['model_name']
    print(f"\n{'='*60}")
    print(f"Loading model: {model_name}")
    print(f"{'='*60}\n")

    # Quantization config
    bnb_config = get_bnb_config(config)

    # Model loading kwargs
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config

    if config.get('use_flash_attention_2', False):
        model_kwargs["attn_implementation"] = "flash_attention_2"

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if config.get('bf16', True) else torch.float16,
        **model_kwargs
    )

    # Prepare for k-bit training if quantized
    if bnb_config:
        model = prepare_model_for_kbit_training(model)

    # Enable gradient checkpointing
    if config.get('gradient_checkpointing', True):
        model.gradient_checkpointing_enable()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model dtype: {model.dtype}")
    print(f"Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'N/A'}\n")

    return model, tokenizer


def create_lora_config(config):
    """Create LoRA configuration"""
    lora_config = LoraConfig(
        r=config.get('lora_r', 64),
        lora_alpha=config.get('lora_alpha', 128),
        lora_dropout=config.get('lora_dropout', 0.1),
        target_modules=config.get('target_modules', [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    print(f"\n{'='*60}")
    print("LoRA Configuration:")
    print(f"{'='*60}")
    print(f"  Rank (r): {lora_config.r}")
    print(f"  Alpha: {lora_config.lora_alpha}")
    print(f"  Dropout: {lora_config.lora_dropout}")
    print(f"  Target modules: {lora_config.target_modules}")
    print(f"{'='*60}\n")

    return lora_config


def load_dataset_from_config(config, tokenizer):
    """Load and prepare dataset"""
    dataset_path = config['dataset_path']

    print(f"\n{'='*60}")
    print(f"Loading dataset: {dataset_path}")
    print(f"{'='*60}\n")

    # Load dataset
    if os.path.isdir(dataset_path):
        dataset = load_from_disk(dataset_path)
    else:
        dataset = load_dataset(dataset_path, split='train')

    # Split into train/val if needed
    if 'validation' not in dataset:
        val_split = config.get('validation_split', 0.05)
        dataset = dataset.train_test_split(test_size=val_split, seed=42)
        train_dataset = dataset['train']
        eval_dataset = dataset['test']
    else:
        train_dataset = dataset['train']
        eval_dataset = dataset['validation']

    print(f"Training examples: {len(train_dataset):,}")
    print(f"Validation examples: {len(eval_dataset):,}")

    # Show example
    if len(train_dataset) > 0:
        print(f"\nExample (first training sample):")
        print(f"{'-'*60}")
        example = train_dataset[0]
        for key, value in example.items():
            print(f"{key}: {str(value)[:100]}...")
        print(f"{'-'*60}\n")

    return train_dataset, eval_dataset


def format_instruction_response(examples, tokenizer, config):
    """Format examples as instruction-response pairs"""
    max_seq_length = config.get('max_seq_length', 2048)

    # Determine format based on dataset structure
    if 'instruction' in examples:
        # Alpaca-style format
        texts = []
        for instruction, input_text, output in zip(
            examples['instruction'],
            examples.get('input', [''] * len(examples['instruction'])),
            examples['output']
        ):
            if input_text:
                prompt = f"Instruction: {instruction}\nInput: {input_text}\nResponse: {output}"
            else:
                prompt = f"Instruction: {instruction}\nResponse: {output}"
            texts.append(prompt)
    elif 'prompt' in examples and 'completion' in examples:
        # Prompt-completion format
        texts = [f"{p}\n{c}" for p, c in zip(examples['prompt'], examples['completion'])]
    elif 'text' in examples:
        # Raw text format
        texts = examples['text']
    else:
        raise ValueError("Dataset must have 'instruction'/'output', 'prompt'/'completion', or 'text' columns")

    # Tokenize
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
        return_tensors=None,
    )

    return tokenized


def create_training_arguments(config):
    """Create training arguments"""
    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.get('num_train_epochs', 3),
        per_device_train_batch_size=config.get('per_device_train_batch_size', 4),
        per_device_eval_batch_size=config.get('per_device_eval_batch_size', 4),
        gradient_accumulation_steps=config.get('gradient_accumulation_steps', 4),
        learning_rate=config.get('learning_rate', 2e-4),
        lr_scheduler_type=config.get('lr_scheduler_type', 'cosine'),
        warmup_ratio=config.get('warmup_ratio', 0.03),
        weight_decay=config.get('weight_decay', 0.01),
        max_grad_norm=config.get('max_grad_norm', 1.0),

        # Precision
        bf16=config.get('bf16', True),
        fp16=config.get('fp16', False),

        # Logging
        logging_steps=config.get('logging_steps', 10),
        logging_dir=os.path.join(output_dir, 'logs'),
        report_to=config.get('report_to', ['tensorboard', 'wandb']),

        # Saving
        save_strategy='steps',
        save_steps=config.get('save_steps', 100),
        save_total_limit=config.get('save_total_limit', 3),
        save_safetensors=config.get('save_safetensors', True),

        # Evaluation
        evaluation_strategy=config.get('evaluation_strategy', 'steps'),
        eval_steps=config.get('eval_steps', 50),
        load_best_model_at_end=config.get('load_best_model_at_end', True),
        metric_for_best_model=config.get('metric_for_best_model', 'eval_loss'),
        greater_is_better=False,

        # Optimization
        optim=config.get('optim', 'paged_adamw_8bit'),
        gradient_checkpointing=config.get('gradient_checkpointing', True),

        # Misc
        seed=config.get('seed', 42),
        dataloader_num_workers=config.get('dataloader_num_workers', 4),
    )

    print(f"\n{'='*60}")
    print("Training Configuration:")
    print(f"{'='*60}")
    print(f"  Output directory: {output_dir}")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size per device: {training_args.per_device_train_batch_size}")
    print(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
    print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * torch.cuda.device_count()}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  LR scheduler: {training_args.lr_scheduler_type}")
    print(f"  Warmup ratio: {training_args.warmup_ratio}")
    print(f"  Weight decay: {training_args.weight_decay}")
    print(f"  Optimizer: {training_args.optim}")
    print(f"  BF16: {training_args.bf16}")
    print(f"  Gradient checkpointing: {training_args.gradient_checkpointing}")
    print(f"{'='*60}\n")

    return training_args


def main():
    parser = argparse.ArgumentParser(description='Train LoRA with overfitting prevention')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    parser.add_argument('--dataset', type=str, help='Override dataset path')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    if args.dataset:
        config['dataset_path'] = args.dataset

    # Initialize wandb if configured
    if 'wandb' in config.get('report_to', []):
        import wandb
        wandb.init(
            project=config.get('wandb_project', 'lora-training'),
            name=config.get('wandb_run_name', Path(config['output_dir']).name),
            config=config,
        )

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config)

    # Create LoRA config and apply to model
    lora_config = create_lora_config(config)
    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*60}")
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"Total parameters: {total_params:,}")
    print(f"{'='*60}\n")

    # Load dataset
    train_dataset, eval_dataset = load_dataset_from_config(config, tokenizer)

    # Create training arguments
    training_args = create_training_arguments(config)

    # Create callbacks
    callbacks = []

    # Early stopping to prevent overfitting
    if config.get('early_stopping_patience'):
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=config['early_stopping_patience']
            )
        )
        print(f"Early stopping enabled with patience={config['early_stopping_patience']}")

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        max_seq_length=config.get('max_seq_length', 2048),
        dataset_text_field="text" if "text" in train_dataset.column_names else None,
        packing=config.get('packing', False),
        callbacks=callbacks,
    )

    # Train
    print(f"\n{'='*60}")
    print("Starting training...")
    print(f"{'='*60}\n")

    trainer.train()

    # Save final model
    print(f"\n{'='*60}")
    print("Training completed! Saving final model...")
    print(f"{'='*60}\n")

    trainer.save_model(os.path.join(config['output_dir'], 'checkpoint-final'))
    tokenizer.save_pretrained(os.path.join(config['output_dir'], 'checkpoint-final'))

    print(f"\nModel saved to: {os.path.join(config['output_dir'], 'checkpoint-final')}")
    print("\nNext steps:")
    print("1. Evaluate the model: python scripts/evaluate.py")
    print("2. Run benchmarks: python scripts/benchmark.py")
    print("3. Test inference: python scripts/test_inference.py")


if __name__ == '__main__':
    main()
