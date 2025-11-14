#!/usr/bin/env python3
"""
Benchmark script to compare base model vs fine-tuned model
Calculates metrics: Perplexity, BLEU, etc.
"""

import argparse
import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset, load_from_disk
from tqdm import tqdm
import numpy as np


def load_model_with_lora(base_model, lora_path=None):
    """Load model with optional LoRA weights"""
    print(f"Loading base model: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if lora_path:
        print(f"Loading LoRA weights from: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def calculate_perplexity(model, tokenizer, texts, max_length=512):
    """Calculate perplexity on a set of texts"""
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for text in tqdm(texts, desc="Calculating perplexity"):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss

            total_loss += loss.item() * inputs["input_ids"].size(1)
            total_tokens += inputs["input_ids"].size(1)

    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)

    return perplexity


def generate_and_compare(model, tokenizer, prompts, references, max_new_tokens=256):
    """Generate responses and compare with references"""
    model.eval()
    generations = []

    with torch.no_grad():
        for prompt in tqdm(prompts, desc="Generating responses"):
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove prompt
            if response.startswith(prompt):
                response = response[len(prompt):].strip()
            generations.append(response)

    return generations


def calculate_bleu(references, hypotheses):
    """Calculate BLEU score"""
    try:
        from sacrebleu import corpus_bleu
        bleu = corpus_bleu(hypotheses, [references])
        return bleu.score
    except ImportError:
        print("Warning: sacrebleu not installed, skipping BLEU calculation")
        return None


def load_test_data(test_set_path):
    """Load test dataset"""
    if test_set_path.endswith('.jsonl'):
        import json
        data = []
        with open(test_set_path, 'r') as f:
            for line in f:
                data.append(json.loads(line))
        return data
    elif test_set_path.endswith('.json'):
        with open(test_set_path, 'r') as f:
            return json.load(f)
    else:
        # Try loading as HF dataset
        try:
            return load_from_disk(test_set_path)
        except:
            return load_dataset(test_set_path, split='test')


def main():
    parser = argparse.ArgumentParser(description='Benchmark LoRA model')
    parser.add_argument('--base_model', type=str, required=True, help='Base model name')
    parser.add_argument('--lora_path', type=str, help='Path to LoRA checkpoint')
    parser.add_argument('--test_set', type=str, required=True, help='Test dataset path')
    parser.add_argument('--output_file', type=str, default='benchmark_results.json', help='Output file')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples to test')
    parser.add_argument('--compare_base', action='store_true', help='Also benchmark base model')
    args = parser.parse_args()

    # Load test data
    print(f"\nLoading test data from: {args.test_set}")
    test_data = load_test_data(args.test_set)

    # Extract texts for perplexity calculation
    if isinstance(test_data, list):
        if isinstance(test_data[0], dict):
            texts = [item.get('text', item.get('output', '')) for item in test_data[:args.num_samples]]
            prompts = [item.get('prompt', item.get('instruction', '')) for item in test_data[:args.num_samples]]
            references = [item.get('output', item.get('completion', '')) for item in test_data[:args.num_samples]]
        else:
            texts = test_data[:args.num_samples]
            prompts = None
            references = None
    else:
        texts = test_data['text'][:args.num_samples] if 'text' in test_data else test_data['output'][:args.num_samples]
        prompts = test_data.get('prompt', test_data.get('instruction', None))
        references = test_data.get('output', test_data.get('completion', None))

    print(f"Loaded {len(texts)} test samples")

    results = {}

    # Benchmark base model if requested
    if args.compare_base:
        print(f"\n{'='*80}")
        print("Benchmarking BASE MODEL")
        print(f"{'='*80}\n")

        base_model, base_tokenizer = load_model_with_lora(args.base_model, None)

        base_perplexity = calculate_perplexity(base_model, base_tokenizer, texts)
        print(f"Base Model Perplexity: {base_perplexity:.2f}")

        results['base_model'] = {
            'perplexity': base_perplexity,
        }

        if prompts and references:
            base_generations = generate_and_compare(base_model, base_tokenizer, prompts, references)
            base_bleu = calculate_bleu(references, base_generations)
            if base_bleu:
                print(f"Base Model BLEU: {base_bleu:.2f}")
                results['base_model']['bleu'] = base_bleu

        del base_model
        torch.cuda.empty_cache()

    # Benchmark fine-tuned model
    if args.lora_path:
        print(f"\n{'='*80}")
        print("Benchmarking FINE-TUNED MODEL")
        print(f"{'='*80}\n")

        ft_model, ft_tokenizer = load_model_with_lora(args.base_model, args.lora_path)

        ft_perplexity = calculate_perplexity(ft_model, ft_tokenizer, texts)
        print(f"Fine-tuned Model Perplexity: {ft_perplexity:.2f}")

        results['fine_tuned_model'] = {
            'perplexity': ft_perplexity,
            'lora_path': args.lora_path,
        }

        if prompts and references:
            ft_generations = generate_and_compare(ft_model, ft_tokenizer, prompts, references)
            ft_bleu = calculate_bleu(references, ft_generations)
            if ft_bleu:
                print(f"Fine-tuned Model BLEU: {ft_bleu:.2f}")
                results['fine_tuned_model']['bleu'] = ft_bleu

    # Print comparison
    print(f"\n{'='*80}")
    print("BENCHMARK RESULTS")
    print(f"{'='*80}\n")

    if args.compare_base and args.lora_path:
        print(f"{'Metric':<20} {'Base Model':<15} {'Fine-tuned':<15} {'Improvement':<15}")
        print("-" * 80)

        base_ppl = results['base_model']['perplexity']
        ft_ppl = results['fine_tuned_model']['perplexity']
        ppl_improvement = ((base_ppl - ft_ppl) / base_ppl) * 100

        print(f"{'Perplexity':<20} {base_ppl:<15.2f} {ft_ppl:<15.2f} {ppl_improvement:>+14.1f}%")

        if 'bleu' in results.get('base_model', {}) and 'bleu' in results.get('fine_tuned_model', {}):
            base_bleu = results['base_model']['bleu']
            ft_bleu = results['fine_tuned_model']['bleu']
            bleu_improvement = ((ft_bleu - base_bleu) / base_bleu) * 100
            print(f"{'BLEU Score':<20} {base_bleu:<15.2f} {ft_bleu:<15.2f} {bleu_improvement:>+14.1f}%")

        print(f"\n{'='*80}")
        if ft_ppl < base_ppl:
            print("✓ Fine-tuning IMPROVED the model (lower perplexity is better)")
        else:
            print("⚠️  Fine-tuning did NOT improve the model (check for overfitting)")
        print(f"{'='*80}\n")

    # Save results
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {args.output_file}")


if __name__ == '__main__':
    main()
