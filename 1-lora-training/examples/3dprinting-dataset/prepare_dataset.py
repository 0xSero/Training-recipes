#!/usr/bin/env python3
"""
Prepare 3D printing / G-code dataset for LoRA training
Creates synthetic but realistic training data for 3D printing assistants
"""

import os
from datasets import Dataset, DatasetDict
import json


def create_3dprinting_dataset():
    """Create a comprehensive 3D printing instruction dataset"""

    # G-code examples with instructions
    examples = {
        "instruction": [],
        "input": "",
        "output": [],
        "text": []
    }

    # 1. Basic shapes
    shapes = [
        {
            "instruction": "Generate G-code for a 20mm calibration cube",
            "output": """G28 ; Home all axes
G1 Z0.3 F3000 ; Move to first layer height
G92 E0 ; Reset extruder
M104 S200 ; Set hotend temperature
M140 S60 ; Set bed temperature
M109 S200 ; Wait for hotend temperature
M190 S60 ; Wait for bed temperature

; Print outer walls
G1 X10 Y10 F3000
G1 X30 Y10 E1.5 F1500
G1 X30 Y30 E3.0
G1 X10 Y30 E4.5
G1 X10 Y10 E6.0

; Next layer
G1 Z0.5 F3000
; ... repeat for height ...

M104 S0 ; Turn off hotend
M140 S0 ; Turn off bed
G28 X0 Y0 ; Home X and Y
M84 ; Disable motors"""
        },
        {
            "instruction": "Create G-code for a temperature tower from 190°C to 220°C in 5°C increments",
            "output": """G28 ; Home all axes
M140 S60 ; Set bed temperature
M190 S60 ; Wait for bed

; Section 1: 220°C (0-10mm height)
M104 S220
M109 S220
G1 Z0.2 F3000
; ... layer printing code ...

; Section 2: 215°C (10-20mm height)
M104 S215
M109 S215
; ... continue printing ...

; Section 3: 210°C (20-30mm height)
M104 S210
M109 S210

; Section 4: 205°C (30-40mm height)
M104 S205
M109 S205

; Section 5: 200°C (40-50mm height)
M104 S200
M109 S200

; Section 6: 195°C (50-60mm height)
M104 S195
M109 S195

; Section 7: 190°C (60-70mm height)
M104 S190
M109 S190

M104 S0 ; Turn off hotend
M140 S0 ; Turn off bed
M84 ; Disable motors"""
        }
    ]

    # 2. Material profiles
    material_profiles = [
        {
            "instruction": "Create a PLA print profile for a standard printer",
            "output": """# PLA Print Profile
print_temperature: 200-210°C
bed_temperature: 60°C
print_speed: 50 mm/s
travel_speed: 150 mm/s
layer_height: 0.2mm
first_layer_height: 0.3mm
retraction_distance: 5mm
retraction_speed: 45 mm/s
fan_speed: 100% (after layer 3)
infill_density: 20%
wall_count: 3
top_layers: 4
bottom_layers: 4"""
        },
        {
            "instruction": "Generate a print profile for flexible TPU filament",
            "output": """# TPU Print Profile
print_temperature: 220-230°C
bed_temperature: 50°C
print_speed: 20 mm/s (slow for flexibility)
travel_speed: 80 mm/s
layer_height: 0.2mm
first_layer_height: 0.3mm
retraction_distance: 2mm (short for flexible materials)
retraction_speed: 25 mm/s
fan_speed: 50% (lower to prevent warping)
infill_density: 15%
wall_count: 2
flow_rate: 105% (TPU often needs more flow)
special_notes: Use direct drive extruder if possible"""
        },
        {
            "instruction": "Create an ABS print profile with warping prevention",
            "output": """# ABS Print Profile
print_temperature: 240-250°C
bed_temperature: 100°C
print_speed: 60 mm/s
travel_speed: 150 mm/s
layer_height: 0.2mm
first_layer_height: 0.3mm
retraction_distance: 6mm
retraction_speed: 50 mm/s
fan_speed: 0% (no fan to prevent warping)
infill_density: 25%
wall_count: 3
brim_width: 8mm (helps with bed adhesion)
enclosure: Recommended (prevents warping)
special_notes: Print in enclosed printer if possible"""
        }
    ]

    # 3. Troubleshooting
    troubleshooting = [
        {
            "instruction": "How do I fix stringing issues in my 3D prints?",
            "output": """Stringing Solutions:

1. **Increase Retraction Distance**
   - Current: 4mm → Try: 6mm
   - Add 0.5mm at a time

2. **Increase Retraction Speed**
   - Current: 40mm/s → Try: 50-60mm/s

3. **Lower Printing Temperature**
   - Reduce by 5°C increments
   - PLA: Try 190-200°C instead of 210°C

4. **Increase Travel Speed**
   - Faster travels = less oozing time
   - Try 150-200mm/s travel speed

5. **Enable Coasting**
   - Stop extruding slightly before the end of a line

6. **Z-Hop**
   - Lift nozzle during travel moves
   - 0.2-0.5mm is usually enough

G-code additions:
```
; In start G-code
M207 S6.0 F3000 Z0.2 ; Set retraction parameters
```"""
        },
        {
            "instruction": "My first layer isn't sticking to the bed. How do I fix this?",
            "output": """First Layer Adhesion Solutions:

1. **Level Your Bed**
   - Use paper test: slight resistance
   - Check all four corners + center

2. **Adjust Z-Offset**
   - If too high: decrease Z-offset by 0.05mm
   - First layer should "squish" slightly

3. **Increase Bed Temperature**
   - PLA: Try 60-65°C (instead of 50°C)
   - ABS: Try 100-110°C
   - PETG: Try 70-80°C

4. **Slow Down First Layer**
   - First layer speed: 20mm/s
   - First layer width: 120% (wider lines stick better)

5. **Clean the Bed**
   - Use IPA (isopropyl alcohol)
   - Remove oils and residue

6. **Use Adhesion Helpers**
   - Glue stick (for PLA)
   - Hairspray
   - Add brim or raft in slicer

G-code modifications:
```
; Slower first layer
M220 S50 ; Set speed to 50% for first layer
; After first layer:
M220 S100 ; Return to 100% speed
```"""
        }
    ]

    # 4. Advanced techniques
    advanced = [
        {
            "instruction": "Generate a multi-color print G-code with manual filament changes",
            "output": """G28 ; Home all axes
M140 S60 ; Set bed temp
M190 S60 ; Wait for bed
M104 S200 ; Set hotend temp
M109 S200 ; Wait for hotend

; Print base layer (Color 1 - Blue)
G1 Z0.2 F3000
; ... print layers 1-5 ...

; Filament change point at Z=1.0mm
M600 ; Pause for filament change (Color 2 - Red)
M117 Change to RED filament ; Display message
G4 P0 ; Wait for user

; Continue with new color (layers 6-10)
; ... print red section ...

; Second filament change at Z=2.0mm
M600 ; Pause for filament change (Color 3 - Yellow)
M117 Change to YELLOW filament
G4 P0

; Continue with yellow
; ... print yellow section ...

M104 S0 ; Turn off hotend
M140 S0 ; Turn off bed
M84"""
        }
    ]

    # Combine all examples
    all_examples = shapes + material_profiles + troubleshooting + advanced

    # Format the dataset
    for example in all_examples:
        instruction = example["instruction"]
        output = example["output"]
        examples["instruction"].append(instruction)
        examples["output"].append(output)
        examples["text"].append(f"Instruction: {instruction}\nResponse: {output}")

    return examples


def main():
    print("Creating 3D printing / G-code dataset...")

    # Create dataset
    examples = create_3dprinting_dataset()
    dataset = Dataset.from_dict(examples)

    print(f"\n✓ Created {len(dataset)} training examples")

    # Show sample
    print("\n" + "="*60)
    print("Sample example:")
    print("="*60)
    print(f"Instruction: {dataset[0]['instruction']}")
    print(f"Output preview: {dataset[0]['output'][:200]}...")

    # Split into train/test
    print("\nSplitting into train/test...")
    split_dataset = dataset.train_test_split(test_size=0.15, seed=42)

    # Save to disk
    output_path = "./formatted_3dprinting"
    print(f"\nSaving to: {output_path}")
    split_dataset.save_to_disk(output_path)

    # Save test set as JSONL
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

    print("\n📝 To expand this dataset:")
    print("1. Add more G-code examples from your own prints")
    print("2. Include slicer-specific settings (Cura, PrusaSlicer, etc.)")
    print("3. Add printer-specific calibration guides")
    print("4. Include 3D modeling tips and STL file recommendations")

    print("\n🚀 Next steps:")
    print("1. Review the dataset: python -c 'from datasets import load_from_disk; ds = load_from_disk(\"formatted_3dprinting\"); print(ds[\"train\"][0])'")
    print("2. Start training: python scripts/train_lora.py --config configs/qwen2.5-14b-3dprinting.yaml")


if __name__ == '__main__':
    main()
