#!/usr/bin/env python3
"""
Test what format model generates with current configuration.
"""
import sys
import json

# Set up environment
sys.path.insert(0, '/root/training/ms-swift')

from swift.llm import get_template_and_model_info
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def test_model_format():
    """Test model generation with our system prompt."""
    
    model_id = "Qwen/Qwen3-4B"
    template_name = "qwen3_thinking"
    
    print(f"Loading model: {model_id}")
    print(f"Template: {template_name}")
    
    try:
        # Get template
        from swift.llm.template import TemplateType, get_template_and_default_system_prompt
        template, _ = get_template_and_default_system_prompt(template_name)
        
        print(f"\n✓ Template loaded: {template}")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        
        # Prepare message
        system_prompt = "Bạn là một chuyên gia giải quyết trắc nghiệm khó. Trả lời theo format: <think>[lập luận]</think> <answer>[A/B/C/D]</answer>"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Câu hỏi trắc nghiệm: Đáp án là gì? A) Lựa chọn 1 B) Lựa chọn 2 C) Lựa chọn 3 D) Lựa chọn 4"}
        ]
        
        print(f"\nSystem prompt: {system_prompt[:60]}...")
        print(f"Example prompt prepared: {len(messages)} messages")
        
        # Format for model
        import torch
        from contextlib import nullcontext
        
        with torch.device('cpu'):
            try:
                # Format using template
                from swift.llm.template import apply_template
                formatted = template.format_inputs(messages, template.tools)
                print(f"\nFormatted text for model (first 300 chars):")
                print(formatted[:300] + "...")
                
            except AttributeError:
                # Try alternative method  
                print(f"\n✓ Template info: {template}")
                print(f"  - stop_words: {getattr(template, 'stop_words', 'N/A')}")
                print(f"  - response_prefix: {getattr(template, 'response_prefix', 'N/A')}")
                
    except Exception as e:
        print(f"\n⚠️  Error loading: {e}")
        print(f"Note: Using system prompt and response_prefix in bash.sh should work via Swift CLI")
        print(f"\nCurrent configuration:")
        print(f"  --template qwen3_thinking")
        print(f"  --system 'Bạn là một chuyên gia...'")
        print(f"  --response_prefix '<think>'")
        print(f"\nThis should guide the model to output format: <think>...</think><answer>X</answer>")

if __name__ == '__main__':
    test_model_format()
