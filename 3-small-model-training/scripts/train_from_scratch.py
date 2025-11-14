#!/usr/bin/env python3
"""
Train small language models from scratch
Optimized for 1-2 GPUs and 12-24 hour training runs
"""

import os
import yaml
import argparse
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset, load_from_disk


def load_config(config_path):
    """Load training configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_model_config(config):
    """Create model configuration"""
    model_type = config.get('model_type', 'gpt2')

    if model_type == 'gpt2':
        from transformers import GPT2Config
        model_config = GPT2Config(
            vocab_size=config.get('vocab_size', 32000),
            n_positions=config.get('max_position_embeddings', 2048),
            n_embd=config.get('hidden_size', 1024),
            n_layer=config.get('num_hidden_layers', 24),
            n_head=config.get('num_attention_heads', 8),
            n_inner=config.get('intermediate_size', 4096),
            activation_function=config.get('hidden_act', 'gelu'),
            resid_pdrop=config.get('residual_dropout', 0.1),
            attn_pdrop=config.get('attention_dropout', 0.1),
        )
    elif model_type == 'llama':
        from transformers import LlamaConfig
        model_config = LlamaConfig(
            vocab_size=config.get('vocab_size', 32000),
            hidden_size=config.get('hidden_size', 2048),
            num_hidden_layers=config.get('num_hidden_layers', 24),
            num_attention_heads=config.get('num_attention_heads', 16),
            intermediate_size=config.get('intermediate_size', 8192),
            max_position_embeddings=config.get('max_position_embeddings', 2048),
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    return model_config


def load_dataset_from_config(config, tokenizer):
    """Load and prepare training dataset"""
    dataset_path = config['train_data']

    print(f"Loading dataset from: {dataset_path}")

    # Load dataset
    if os.path.isdir(dataset_path):
        dataset = load_from_disk(dataset_path)
    else:
        dataset = load_dataset(dataset_path, split='train')

    # Load validation data if specified
    val_dataset = None
    if 'val_data' in config:
        val_path = config['val_data']
        if os.path.isdir(val_path):
            val_dataset = load_from_disk(val_path)
        else:
            val_dataset = load_dataset(val_path, split='validation')

    # Tokenize dataset
    max_length = config.get('max_length', 2048)

    def tokenize_function(examples):
        # Tokenize text
        if 'text' in examples:
            return tokenizer(
                examples['text'],
                truncation=True,
                max_length=max_length,
                padding=False,
                return_tensors=None,
            )
        else:
            # Assume dataset is already tokenized
            return examples

    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    if val_dataset:
        tokenized_val = val_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=val_dataset.column_names,
            desc="Tokenizing validation",
        )
    else:
        # Split from training data
        split = tokenized_dataset.train_test_split(test_size=0.05, seed=42)
        tokenized_dataset = split['train']
        tokenized_val = split['test']

    return tokenized_dataset, tokenized_val


def main():
    parser = argparse.ArgumentParser(description='Train small language model from scratch')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    print(f"\n{'='*60}")
    print("Training Small Language Model from Scratch")
    print(f"{'='*60}\n")

    # Load or create tokenizer
    tokenizer_path = config.get('tokenizer_path')
    if tokenizer_path and os.path.exists(tokenizer_path):
        print(f"Loading tokenizer from: {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        print("Using default GPT-2 tokenizer")
        tokenizer = AutoTokenizer.from_pretrained('gpt2')

    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create model config
    print("\nCreating model configuration...")
    model_config = create_model_config(config)

    print(f"Model parameters:")
    print(f"  Vocabulary size: {model_config.vocab_size:,}")
    print(f"  Hidden size: {model_config.hidden_size:,}")
    print(f"  Layers: {model_config.num_hidden_layers}")
    print(f"  Attention heads: {model_config.num_attention_heads}")

    # Calculate parameter count
    param_count = (
        model_config.vocab_size * model_config.hidden_size +  # Embedding
        model_config.num_hidden_layers * (
            4 * model_config.hidden_size ** 2 +  # Attention
            2 * model_config.hidden_size * model_config.intermediate_size  # FFN
        )
    )
    print(f"  Approximate parameters: {param_count / 1e6:.1f}M")

    # Initialize model
    print("\nInitializing model from scratch...")
    model = AutoModelForCausalLM.from_config(model_config)

    # Enable gradient checkpointing if specified
    if config.get('gradient_checkpointing', False):
        model.gradient_checkpointing_enable()

    # Load dataset
    train_dataset, val_dataset = load_dataset_from_config(config, tokenizer)

    print(f"\nTraining examples: {len(train_dataset):,}")
    print(f"Validation examples: {len(val_dataset):,}")

    # Data collator for language modeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # We're doing causal LM, not masked LM
    )

    # Training arguments
    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.get('num_train_epochs', 3),
        per_device_train_batch_size=config.get('per_device_train_batch_size', 8),
        per_device_eval_batch_size=config.get('per_device_eval_batch_size', 8),
        gradient_accumulation_steps=config.get('gradient_accumulation_steps', 4),
        learning_rate=config.get('learning_rate', 3e-4),
        lr_scheduler_type=config.get('lr_scheduler_type', 'cosine'),
        warmup_ratio=config.get('warmup_ratio', 0.05),
        weight_decay=config.get('weight_decay', 0.1),
        max_grad_norm=config.get('max_grad_norm', 1.0),
        bf16=config.get('bf16', True),
        logging_steps=config.get('logging_steps', 100),
        save_steps=config.get('save_steps', 1000),
        save_total_limit=config.get('save_total_limit', 3),
        evaluation_strategy='steps',
        eval_steps=config.get('eval_steps', 500),
        report_to=config.get('report_to', ['tensorboard']),
        gradient_checkpointing=config.get('gradient_checkpointing', False),
        optim=config.get('optim', 'adamw_torch_fused'),
        dataloader_num_workers=config.get('dataloader_num_workers', 4),
        seed=config.get('seed', 42),
    )

    print(f"\n{'='*60}")
    print("Training Configuration:")
    print(f"{'='*60}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size: {training_args.per_device_train_batch_size}")
    print(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
    print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * torch.cuda.device_count()}")
    print(f"  Total steps: {len(train_dataset) // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * torch.cuda.device_count()) * training_args.num_train_epochs}")
    print(f"{'='*60}\n")

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Save final model
    print(f"\nSaving final model to: {output_dir}/final")
    trainer.save_model(os.path.join(output_dir, 'final'))
    tokenizer.save_pretrained(os.path.join(output_dir, 'final'))

    # Evaluate
    print("\nFinal evaluation:")
    metrics = trainer.evaluate()
    print(f"  Validation loss: {metrics['eval_loss']:.4f}")
    print(f"  Perplexity: {torch.exp(torch.tensor(metrics['eval_loss'])):.2f}")

    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)
    print(f"\nModel saved to: {output_dir}/final")
    print("\nNext steps:")
    print("1. Test the model: python scripts/interactive.py")
    print("2. Evaluate on benchmarks: python scripts/evaluate.py")
    print("3. Deploy or fine-tune further")


if __name__ == '__main__':
    main()
