"""
Custom reward functions for GRPO training on multiple-choice questions.
"""
import re
from typing import List, Union
from swift.plugin.orm import ORM


class AnswerFormatReward(ORM):
    """
    Reward function that checks if the model's response contains a clear answer format.
    Extracts the final answer (usually a single letter A, B, C, D or a number).
    """
    
    def __call__(self, completions, **kwargs) -> List[float]:
        """
        Args:
            completions: List of model completions (response texts)
        
        Returns:
            List of rewards (1.0 if format is valid, 0.0 otherwise)
        """
        rewards = []
        
        for completion in completions:
            # Look for answer patterns:
            # 1. "Đáp án: X" or "Answer: X"
            # 2. "**Đáp án: X**"
            # 3. Just a single letter at the end
            # 4. "The answer is X"
            
            text = completion.strip()
            
            # Common patterns for answer extraction
            patterns = [
                r'[Đ|D]áp án[:\s]+([A-D])',  # Vietnamese format
                r'[Aa]nswer[:\s]+([A-D])',    # English format
                r'\*\*[Đ|D]áp án[:\s]+([A-D])\*\*',  # Bold Vietnamese
                r'[Tt]he answer is[:\s]+([A-D])',  # English variant
                r'^([A-D])$',  # Just the letter
                r'([A-D])\s*$',  # Letter at end of text
            ]
            
            answer = None
            for pattern in patterns:
                match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
                if match:
                    answer = match.group(1).upper()
                    break
            
            # Give reward if we found a clear answer format
            rewards.append(1.0 if answer else 0.0)
        
        return rewards


class AnswerAccuracyReward(ORM):
    """
    Reward function that checks if the model's answer is correct.
    Compares the extracted answer with the ground truth solution.
    """
    
    def __call__(self, completions, solution: List[str] = None, **kwargs) -> List[float]:
        """
        Args:
            completions: List of model completions
            solution: List of correct answers (from dataset)
        
        Returns:
            List of rewards (1.0 if correct, 0.0 if incorrect)
        """
        if solution is None:
            # No solution provided, return 0
            return [0.0] * len(completions)
        
        rewards = []
        
        for completion, correct_answer in zip(completions, solution):
            text = completion.strip()
            correct_answer = str(correct_answer).strip().upper()
            
            # Extract the model's answer
            patterns = [
                r'[Đ|D]áp án[:\s]+([A-D])',
                r'[Aa]nswer[:\s]+([A-D])',
                r'\*\*[Đ|D]áp án[:\s]+([A-D])\*\*',
                r'[Tt]he answer is[:\s]+([A-D])',
                r'^([A-D])$',
                r'([A-D])\s*$',
            ]
            
            model_answer = None
            for pattern in patterns:
                match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
                if match:
                    model_answer = match.group(1).upper()
                    break
            
            # Compare answers
            if model_answer == correct_answer:
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        
        return rewards


class CombinedAnswerReward(ORM):
    """
    Combined reward: checks both format and correctness.
    Returns weighted score: 0.5 * format + 0.5 * accuracy
    """
    
    def __call__(self, completions, solution: List[str] = None, **kwargs) -> List[float]:
        """
        Args:
            completions: List of model completions
            solution: List of correct answers
        
        Returns:
            List of combined rewards
        """
        format_reward = AnswerFormatReward()(completions, **kwargs)
        accuracy_reward = AnswerAccuracyReward()(completions, solution=solution, **kwargs)
        
        # Combine: format counts 0.3, accuracy counts 0.7
        combined = [0.3 * f + 0.7 * a for f, a in zip(format_reward, accuracy_reward)]
        
        return combined
