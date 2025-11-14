#!/usr/bin/env python3
"""
Prepare Solidity smart contract dataset for LoRA training
Uses real GitHub datasets from Hugging Face
"""

import os
from datasets import load_dataset, Dataset, DatasetDict
import json
from tqdm import tqdm


def format_solidity_example(example):
    """Format a Solidity contract example as instruction-response"""
    # Extract contract name from code
    source_code = example.get('source_code', example.get('content', ''))

    # Create instruction based on contract
    if 'contract' in source_code.lower():
        contract_lines = [line for line in source_code.split('\n') if 'contract' in line.lower()]
        if contract_lines:
            instruction = f"Write a Solidity smart contract implementing: {contract_lines[0].strip()}"
        else:
            instruction = "Write a secure Solidity smart contract"
    else:
        instruction = "Write a Solidity smart contract"

    return {
        "text": f"Instruction: {instruction}\nResponse: {source_code}",
        "instruction": instruction,
        "input": "",
        "output": source_code
    }


def main():
    print("Loading Solidity dataset from Hugging Face...")

    # Option 1: Use slither-audited-smart-contracts (recommended)
    # These contracts are audited and cleaned
    try:
        print("\nAttempting to load: mwritescode/slither-audited-smart-contracts-cleaned")
        dataset = load_dataset('mwritescode/slither-audited-smart-contracts-cleaned', split='train')
        print(f"✓ Loaded {len(dataset)} contracts")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        print("\nAlternative: Create sample dataset")

        # Create a small sample dataset
        sample_data = {
            "source_code": [
                """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract SimpleToken {
    string public name = "SimpleToken";
    string public symbol = "STK";
    uint256 public totalSupply;

    mapping(address => uint256) public balanceOf;

    constructor(uint256 _initialSupply) {
        totalSupply = _initialSupply;
        balanceOf[msg.sender] = _initialSupply;
    }

    function transfer(address _to, uint256 _value) public returns (bool success) {
        require(balanceOf[msg.sender] >= _value, "Insufficient balance");
        balanceOf[msg.sender] -= _value;
        balanceOf[_to] += _value;
        return true;
    }
}""",
                """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract Voting {
    struct Candidate {
        uint id;
        string name;
        uint voteCount;
    }

    mapping(uint => Candidate) public candidates;
    mapping(address => bool) public voters;
    uint public candidatesCount;

    constructor() {
        addCandidate("Alice");
        addCandidate("Bob");
    }

    function addCandidate(string memory _name) private {
        candidatesCount++;
        candidates[candidatesCount] = Candidate(candidatesCount, _name, 0);
    }

    function vote(uint _candidateId) public {
        require(!voters[msg.sender], "Already voted");
        require(_candidateId > 0 && _candidateId <= candidatesCount, "Invalid candidate");

        voters[msg.sender] = true;
        candidates[_candidateId].voteCount++;
    }
}"""
            ]
        }
        dataset = Dataset.from_dict(sample_data)
        print(f"Created sample dataset with {len(dataset)} examples")

    # Format the dataset
    print("\nFormatting dataset...")
    formatted_dataset = dataset.map(
        format_solidity_example,
        remove_columns=dataset.column_names,
        desc="Formatting examples"
    )

    # Filter out very short or very long contracts
    print("\nFiltering dataset...")
    formatted_dataset = formatted_dataset.filter(
        lambda x: 100 < len(x['output']) < 4000,
        desc="Filtering by length"
    )

    print(f"\nFinal dataset size: {len(formatted_dataset)}")

    # Split into train/test
    print("\nSplitting into train/test...")
    split_dataset = formatted_dataset.train_test_split(test_size=0.1, seed=42)

    # Save to disk
    output_path = "./formatted_solidity"
    print(f"\nSaving to: {output_path}")
    split_dataset.save_to_disk(output_path)

    # Also save test set as JSONL for benchmarking
    test_jsonl_path = "./test_set.jsonl"
    print(f"Saving test set to: {test_jsonl_path}")
    with open(test_jsonl_path, 'w') as f:
        for example in split_dataset['test']:
            f.write(json.dumps(example) + '\n')

    print("\n" + "="*60)
    print("Dataset preparation complete!")
    print("="*60)
    print(f"\nTrain examples: {len(split_dataset['train'])}")
    print(f"Test examples: {len(split_dataset['test'])}")
    print(f"\nDataset location: {output_path}")
    print(f"Test set location: {test_jsonl_path}")
    print("\nNext steps:")
    print("1. Review the dataset: python -c 'from datasets import load_from_disk; ds = load_from_disk(\"formatted_solidity\"); print(ds[\"train\"][0])'")
    print("2. Start training: python scripts/train_lora.py --config configs/granite-8b-solidity.yaml")


if __name__ == '__main__':
    main()
