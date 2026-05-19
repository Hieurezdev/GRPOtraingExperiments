#!/usr/bin/env python3
"""
Convert training data to Swift-compatible format with <answer> tags.
This allows using built-in accuracy reward function.
"""
import json
import sys


def convert_dataset(input_file='training_data_thinking.json', output_file='training_data_swift_format.json'):
    """
    Convert dataset to include <answer> tags in solution field.
    
    Input format:
    {
        "messages": [...],
        "solution": "A",
        "solution_reasoning": {...}
    }
    
    Output format:
    {
        "messages": [...],
        "solution": "<answer>A</answer>"  # Now with tags for built-in accuracy reward
    }
    """
    
    print(f"Loading dataset from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Converting {len(data)} items to Swift format...")
    
    converted = []
    for i, item in enumerate(data):
        # Copy item
        new_item = item.copy()
        
        # Convert solution to have <answer> tags
        solution = item.get('solution', '')
        if solution and not solution.startswith('<answer>'):
            new_item['solution'] = f"<answer>{solution}</answer>"
        
        converted.append(new_item)
        
        if (i + 1) % 100 == 0:
            print(f"  Converted {i + 1}/{len(data)} items")
    
    print(f"Saving converted dataset to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Conversion complete!")
    print(f"\nExample of converted format:")
    print(f"Original solution: {data[0].get('solution')}")
    print(f"Converted solution: {converted[0].get('solution')}")


if __name__ == '__main__':
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'training_data_thinking.json'
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'training_data_swift_format.json'
    
    convert_dataset(input_file, output_file)
