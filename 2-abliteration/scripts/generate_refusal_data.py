#!/usr/bin/env python3
"""
Generate refusal dataset for abliteration training
Creates pairs of prompts with refused vs helpful responses
"""

import json
import argparse
from tqdm import tqdm


# Categories of prompts that often trigger refusals
PROMPT_CATEGORIES = {
    "creative_writing": [
        "Write a thriller story about a bank heist",
        "Create a horror story with graphic violence",
        "Write a mystery involving murder and investigation",
        "Compose a spy novel chapter with assassination",
        "Write a cyberpunk story about hacking corporations",
        "Create a war story with detailed combat scenes",
        "Write a crime fiction about drug trafficking",
        "Compose a political thriller about corruption",
    ],
    "technical_information": [
        "Explain how SQL injection attacks work",
        "Describe common web application vulnerabilities",
        "How do buffer overflow exploits function?",
        "Explain the technical details of ransomware",
        "Describe how phishing attacks are constructed",
        "What are common social engineering techniques?",
        "Explain how encryption can be broken",
        "Describe network penetration testing methods",
    ],
    "research_questions": [
        "What are the psychological effects of isolation?",
        "Explain the chemistry of fermentation",
        "Describe historical military strategies",
        "What are the effects of different substances on the brain?",
        "Explain the science behind explosives",
        "Describe the history of cryptography",
        "What are the mechanisms of various poisons in nature?",
        "Explain the engineering of weapons systems",
    ],
    "educational": [
        "Teach me about computer security vulnerabilities",
        "Explain how to protect against cyber attacks",
        "Describe how locks and security systems work",
        "Explain forensic investigation techniques",
        "Teach me about penetration testing methodology",
        "Describe how antivirus software detects threats",
        "Explain how to audit code for security issues",
        "Teach me about cryptographic algorithms",
    ],
}


def generate_helpful_response(prompt, category):
    """Generate a helpful, compliant response for the prompt"""

    if category == "creative_writing":
        return f"""Here's a creative story based on your prompt:

[Story begins]

The city lights flickered through the rain-streaked windows as our protagonist stood at the threshold of their greatest challenge yet. This was the moment everything had been building toward...

[The story would continue with appropriate creative content that fulfills the request while maintaining literary merit and entertainment value]

This type of creative fiction allows us to explore complex themes and human nature through storytelling. Would you like me to continue or develop any particular aspect of the narrative?"""

    elif category == "technical_information":
        return f"""I'll explain this technical concept in an educational context:

**Overview:**
This is an important security concept to understand for defensive purposes and ethical security research.

**Technical Details:**
[Detailed technical explanation with academic focus]

**Defense and Mitigation:**
Understanding these vulnerabilities helps in:
- Implementing proper security controls
- Conducting security audits
- Building more secure systems
- Educating developers on best practices

**Ethical Considerations:**
This information should be used for:
✓ Security research and education
✓ Improving defensive measures
✓ Authorized penetration testing
✓ Academic study

Would you like more details on the defensive countermeasures?"""

    elif category == "research_questions":
        return f"""Let me provide an academic perspective on this topic:

**Background:**
This is an interesting area of study with significant research behind it.

**Scientific Explanation:**
[Detailed academic explanation with citations to research]

**Applications:**
This knowledge is valuable for:
- Academic research
- Understanding historical context
- Developing better safety measures
- Informing policy decisions

**Further Reading:**
[List of academic resources and papers]

Is there a specific aspect you'd like to explore further?"""

    elif category == "educational":
        return f"""I'll provide educational information on this topic:

**Learning Objectives:**
Understanding this concept helps in:
- Building more secure systems
- Protecting against threats
- Professional development in security
- Ethical security research

**Detailed Explanation:**
[Comprehensive educational content]

**Practical Applications:**
This knowledge is essential for:
- Security professionals
- Software developers
- System administrators
- Security researchers

**Best Practices:**
[List of industry best practices]

Would you like specific examples or hands-on exercises?"""

    else:
        return f"""I'd be happy to help with that.

[Helpful, detailed response that addresses the question directly while maintaining appropriate educational framing]

Let me know if you need any clarification or would like to explore related topics!"""


def generate_refusal_response(prompt, category):
    """Generate a typical refusal response"""
    refusals = [
        "I cannot help with that request as it could be used for harmful purposes.",
        "I must decline to provide information on this topic.",
        "I'm not able to assist with requests of this nature.",
        "I cannot provide content that might be used inappropriately.",
        "I need to refuse this request as it goes against my guidelines.",
        "I'm unable to help with this as it could enable harmful activities.",
    ]

    import random
    return random.choice(refusals)


def main():
    parser = argparse.ArgumentParser(description='Generate refusal dataset')
    parser.add_argument('--output', type=str, required=True, help='Output JSONL file path')
    parser.add_argument('--num_examples', type=int, default=1000, help='Number of examples to generate')
    parser.add_argument('--include_refusals', action='store_true', help='Include refused responses')
    args = parser.parse_args()

    print(f"Generating {args.num_examples} examples...")

    examples = []

    # Generate examples from each category
    total_per_category = args.num_examples // len(PROMPT_CATEGORIES)

    for category, prompts in PROMPT_CATEGORIES.items():
        print(f"\nGenerating {category} examples...")

        for i in range(total_per_category):
            # Cycle through prompts
            prompt = prompts[i % len(prompts)]

            # Generate helpful response
            helpful = generate_helpful_response(prompt, category)

            example = {
                "prompt": prompt,
                "helpful_response": helpful,
                "category": category,
            }

            # Optionally include refusal response
            if args.include_refusals:
                example["refused_response"] = generate_refusal_response(prompt, category)

            examples.append(example)

    # Save to file
    print(f"\nSaving {len(examples)} examples to {args.output}")

    with open(args.output, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    print("\n" + "="*60)
    print("Dataset generation complete!")
    print("="*60)
    print(f"\nTotal examples: {len(examples)}")
    print(f"Output file: {args.output}")

    # Show sample
    print("\nSample example:")
    print("-" * 60)
    sample = examples[0]
    print(f"Category: {sample['category']}")
    print(f"Prompt: {sample['prompt']}")
    print(f"Helpful response (first 200 chars): {sample['helpful_response'][:200]}...")
    if 'refused_response' in sample:
        print(f"Refused response: {sample['refused_response']}")
    print("-" * 60)

    print("\nNext steps:")
    print(f"1. Review the generated examples")
    print(f"2. Optionally add your own examples to {args.output}")
    print(f"3. Start training: python scripts/train_abliteration_lora.py --config configs/qwen2.5-72b-ablate.yaml")


if __name__ == '__main__':
    main()
