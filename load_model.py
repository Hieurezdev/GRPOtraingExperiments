
import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Cấu hình
MODEL_NAME = "Qwen/Qwen3-4B"
LOCAL_MODEL_PATH = Path("./models/qwen-3-4b")

def load_model_and_tokenizer(use_local=True):
    """
    Tải model và tokenizer
    
    Args:
        use_local: Nếu True, cố gắng load từ cục bộ trước, sau đó tải từ HF
    
    Returns:
        tuple: (tokenizer, model)
    """
    if use_local and LOCAL_MODEL_PATH.exists():
        print(f"Loading model from local path: {LOCAL_MODEL_PATH}")
        tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_PATH))
        model = AutoModelForCausalLM.from_pretrained(str(LOCAL_MODEL_PATH))
    else:
        print(f"Downloading model from Hugging Face: {MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        
        # Lưu model cục bộ
        print(f"Saving model to: {LOCAL_MODEL_PATH}")
        LOCAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(LOCAL_MODEL_PATH))
        model.save_pretrained(str(LOCAL_MODEL_PATH))
        print("Model saved successfully!")
    
    return tokenizer, model

def main():
    # Load model
    tokenizer, model = load_model_and_tokenizer()
    
    # Di chuyển model tới GPU nếu có sẵn
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = model.to(device)
    
    # Test
    messages = [
        {"role": "user", "content": "Who are you?"},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    outputs = model.generate(**inputs, max_new_tokens=40)
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
    print("Response:", response)

if __name__ == "__main__":
    main()