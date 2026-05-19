#!/usr/bin/env python3
"""
Script to register custom reward functions and run GRPO training.
"""
import sys
import os

# Add custom rewards to Swift plugin registry
from swift.plugin.orm import orms, ORM
from custom_reward import AnswerFormatReward, AnswerAccuracyReward, CombinedAnswerReward

# Register custom reward functions
orms['answer_format'] = AnswerFormatReward
orms['answer_accuracy'] = AnswerAccuracyReward
orms['combined_answer'] = CombinedAnswerReward

# Print registered rewards for verification
print("✓ Registered custom reward functions:")
print(f"  - answer_format      : Check if model output has valid answer format")
print(f"  - answer_accuracy    : Check if model answer matches ground truth")
print(f"  - combined_answer    : Combined format (30%) + accuracy (70%)")
print(f"\nAvailable reward functions: {list(orms.keys())}\n")

# Import and run the RLHF trainer
from swift.llm.train.rlhf import SwiftRLHF
from swift.llm.argument import RLHFArguments
from swift.utils import get_logger

logger = get_logger()

if __name__ == '__main__':
    # Get arguments from command line or use defaults
    args = RLHFArguments.parse_args(sys.argv[1:])
    
    # Run training
    print(f"Starting GRPO training with reward_funcs: {args.reward_funcs}")
    safety = SwiftRLHF(args)
    safety.main()
