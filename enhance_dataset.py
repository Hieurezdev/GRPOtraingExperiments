#!/usr/bin/env python3
"""
Convert training data to include response examples with answer tags.
This helps the model learn the expected output format.
"""
import json
import sys


def enhance_dataset(input_file='training_data_swift_format.json', output_file='training_data_enhanced.json'):
    """
    Add example response messages to show model the expected format.
    
    Original format:
    {
        "messages": [
            {"role": "system", ...},
            {"role": "user", ...}
        ],
        "solution": "<answer>A</answer>"
    }
    
    Enhanced format:
    {
        "messages": [
            {"role": "system", ...},
            {"role": "user", ...},
            {"role": "assistant", "content": "<think>...</think><answer>A</answer>"}
        ],
        "solution": "<answer>A</answer>"
    }
    """
    
    print(f"Loading dataset from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Enhancing {len(data)} items with response examples...")
    
    enhanced = []
    for i, item in enumerate(data):
        new_item = item.copy()
        
        # Get solution
        solution = item.get('solution', 'A')
        answer = solution.replace('<answer>', '').replace('</answer>', '').strip()
        
        # Get reasoning if available
        reasoning = ""
        if 'solution_reasoning' in item:
            reasoning_data = item['solution_reasoning']
            if isinstance(reasoning_data, dict) and 'explanation' in reasoning_data:
                reasoning = reasoning_data['explanation'][:200]  # Limit length
        
        # Create response example
        if reasoning:
            response = f"<think>{reasoning}...</think><answer>{answer}</answer>"
        else:
            response = f"<think>Based on the analysis of DSM-5 criteria and psychological concepts presented...</think><answer>{answer}</answer>"
        
        # Copy messages and add response
        messages = []
        for msg in item.get('messages', []):
            messages.append(msg.copy())
        
        # Add assistant response example
        messages.append({
            "role": "assistant",
            "content": response
        })
        
        new_item['messages'] = messages
        enhanced.append(new_item)
        
        if (i + 1) % 500 == 0:
            print(f"  Enhanced {i + 1}/{len(data)} items")
    
    print(f"Saving enhanced dataset to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(enhanced, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Enhancement complete!")
    print(f"\nExample enhanced format:")
    print(f"Original messages: {len(data[0]['messages'])} messages")
    print(f"Enhanced messages: {len(enhanced[0]['messages'])} messages")
    if len(enhanced[0]['messages']) > 2:
        print(f"Added assistant response: '{enhanced[0]['messages'][-1]['content'][:80]}...'")


if __name__ == '__main__':
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'training_data_swift_format.json'
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'training_data_enhanced.json'
    
    enhance_dataset(input_file, output_file)
