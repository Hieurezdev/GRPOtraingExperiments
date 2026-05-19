#!/usr/bin/env python3
"""
Script to validate custom reward functions against the training dataset.
Tests answer format and accuracy extraction.
"""
import json
import sys
from custom_reward import AnswerFormatReward, AnswerAccuracyReward, CombinedAnswerReward


def test_rewards(dataset_file='training_data_thinking.json', num_samples=5):
    """
    Test custom reward functions on dataset samples.
    
    Args:
        dataset_file: Path to training dataset JSON
        num_samples: Number of samples to test
    """
    
    # Load dataset
    with open(dataset_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"📊 Testing custom reward functions on {num_samples} samples from {dataset_file}\n")
    print("=" * 80)
    
    # Test reward functions
    format_reward = AnswerFormatReward()
    accuracy_reward = AnswerAccuracyReward()
    combined_reward = CombinedAnswerReward()
    
    # Simulate model responses (different quality levels)
    test_cases = [
        {
            'name': 'Perfect response',
            'completion': 'Đáp án: A',
            'correct': 'A',
        },
        {
            'name': 'Perfect response (English)',
            'completion': 'The answer is B',
            'correct': 'B',
        },
        {
            'name': 'Response with reasoning then answer',
            'completion': 'Based on the analysis... **Đáp án: C**',
            'correct': 'C',
        },
        {
            'name': 'Wrong answer format',
            'completion': 'I think maybe A or B could be correct...',
            'correct': 'A',
        },
        {
            'name': 'Correct format, wrong answer',
            'completion': 'The answer is D',
            'correct': 'A',
        },
    ]
    
    print("\n✅ REWARD FUNCTION VALIDATION TESTS:\n")
    
    for i, test in enumerate(test_cases, 1):
        print(f"Test {i}: {test['name']}")
        print(f"  Model output: '{test['completion']}'")
        print(f"  Correct answer: {test['correct']}")
        
        # Get rewards
        fmt_reward = format_reward([test['completion']])[0]
        acc_reward = accuracy_reward([test['completion']], solution=[test['correct']])[0]
        comb_reward = combined_reward([test['completion']], solution=[test['correct']])[0]
        
        print(f"  Rewards:")
        print(f"    - Format score:        {fmt_reward:.2f}")
        print(f"    - Accuracy score:      {acc_reward:.2f}")
        print(f"    - Combined score:      {comb_reward:.2f}")
        print()
    
    # Test on real dataset samples
    print("\n" + "=" * 80)
    print(f"\n📈 TESTING ON REAL DATASET SAMPLES (first {num_samples} items):\n")
    
    completions = []
    solutions = []
    
    # Simulate model outputs for dataset items
    for i, item in enumerate(data[:num_samples]):
        # Simulate different quality responses
        solution = item.get('solution', 'A')
        solutions.append(solution)
        
        if i % 3 == 0:
            # High quality response
            completion = f"Based on analysis... **Đáp án: {solution}**"
        elif i % 3 == 1:
            # Mid quality (wrong format)
            completion = f"The answer should be {solution} based on..."
        else:
            # Low quality (wrong answer)
            wrong_answer = chr(65 + (ord(solution) - 64 + 1) % 4)  # Next letter
            completion = f"Đáp án: {wrong_answer}"
        
        completions.append(completion)
        
        print(f"Item {i+1}:")
        print(f"  Subject: {item.get('subject', 'N/A')}")
        print(f"  Correct solution: {solution}")
        print(f"  Simulated response: '{completion[:60]}...'")
        
        fmt_r = format_reward([completion])[0]
        acc_r = accuracy_reward([completion], solution=[solution])[0]
        comb_r = combined_reward([completion], solution=[solution])[0]
        
        print(f"  Rewards: Format={fmt_r:.2f}, Accuracy={acc_r:.2f}, Combined={comb_r:.2f}")
        print()
    
    # Summary statistics
    print("=" * 80)
    print("\n📊 SUMMARY STATISTICS:\n")
    
    fmt_rewards = format_reward(completions)
    acc_rewards = accuracy_reward(completions, solution=solutions)
    comb_rewards = combined_reward(completions, solution=solutions)
    
    print(f"Format reward:     avg={sum(fmt_rewards)/len(fmt_rewards):.2f}, max={max(fmt_rewards):.2f}, min={min(fmt_rewards):.2f}")
    print(f"Accuracy reward:   avg={sum(acc_rewards)/len(acc_rewards):.2f}, max={max(acc_rewards):.2f}, min={min(acc_rewards):.2f}")
    print(f"Combined reward:   avg={sum(comb_rewards)/len(comb_rewards):.2f}, max={max(comb_rewards):.2f}, min={min(comb_rewards):.2f}")
    
    print("\n✅ Reward function validation complete!")
    print("\nNote: The 'combined_answer' reward function uses:")
    print("  - 30% weight on format (whether answer is clearly stated)")
    print("  - 70% weight on accuracy (whether answer matches ground truth)")


if __name__ == '__main__':
    num_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    test_rewards(num_samples=num_samples)
