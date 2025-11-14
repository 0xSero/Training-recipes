#!/usr/bin/env python3
"""
Evaluation script for trained LoRAs
Tests inference quality and detects issues
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json


def load_model_with_lora(base_model, lora_path, device="cuda"):
    """Load base model and apply LoRA weights"""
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
        model = model.merge_and_unload()  # Merge for faster inference

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def generate_response(model, tokenizer, prompt, max_new_tokens=512, temperature=0.7, top_p=0.9):
    """Generate response for a given prompt"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Remove the prompt from response
    if response.startswith(prompt):
        response = response[len(prompt):].strip()

    return response


def test_inference_quality(model, tokenizer, test_prompts):
    """Test model on various prompts to detect issues"""
    print(f"\n{'='*80}")
    print("Testing Inference Quality")
    print(f"{'='*80}\n")

    issues = []

    for i, prompt in enumerate(test_prompts, 1):
        print(f"\nTest {i}/{len(test_prompts)}")
        print(f"Prompt: {prompt[:100]}...")

        response = generate_response(model, tokenizer, prompt)

        print(f"Response: {response[:200]}...")

        # Check for common issues
        if not response or len(response) < 10:
            issues.append(f"Test {i}: Empty or too short response")
            print("⚠️  WARNING: Empty or very short response!")

        if response.count(response[:50]) > 2:  # Check for repetition
            issues.append(f"Test {i}: Repetitive output detected")
            print("⚠️  WARNING: Repetitive output!")

        if len(set(response.split())) < len(response.split()) * 0.3:  # Low vocabulary diversity
            issues.append(f"Test {i}: Low vocabulary diversity")
            print("⚠️  WARNING: Low vocabulary diversity!")

        print("✓ Response generated successfully")

    print(f"\n{'='*80}")
    if issues:
        print("Issues detected:")
        for issue in issues:
            print(f"  - {issue}")
        print("\n⚠️  Model may have inference issues (possible overfitting)")
    else:
        print("✓ All tests passed! Model appears healthy.")
    print(f"{'='*80}\n")

    return len(issues) == 0


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained LoRA')
    parser.add_argument('--base_model', type=str, required=True, help='Base model name or path')
    parser.add_argument('--lora_path', type=str, help='Path to LoRA checkpoint (optional)')
    parser.add_argument('--prompt', type=str, help='Single prompt to test')
    parser.add_argument('--prompts_file', type=str, help='JSON file with test prompts')
    parser.add_argument('--output_file', type=str, help='Save results to file')
    args = parser.parse_args()

    # Load model
    model, tokenizer = load_model_with_lora(args.base_model, args.lora_path)

    # Prepare test prompts
    if args.prompt:
        test_prompts = [args.prompt]
    elif args.prompts_file:
        with open(args.prompts_file, 'r') as f:
            test_prompts = json.load(f)
    else:
        # Default test prompts
        test_prompts = [
            "Write a simple Python function to calculate factorial.",
            "Explain what a linked list is in one paragraph.",
            "Create a basic HTML form with name and email fields.",
        ]

    # Test inference
    success = test_inference_quality(model, tokenizer, test_prompts)

    # Save results if requested
    if args.output_file:
        results = {
            "base_model": args.base_model,
            "lora_path": args.lora_path,
            "success": success,
            "num_tests": len(test_prompts),
        }
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output_file}")

    # Interactive mode
    if not args.prompt and not args.prompts_file:
        print("\nEntering interactive mode. Type 'quit' to exit.")
        while True:
            prompt = input("\nPrompt: ")
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
            response = generate_response(model, tokenizer, prompt)
            print(f"\nResponse:\n{response}\n")


if __name__ == '__main__':
    main()
