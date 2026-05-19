#!/bin/bash
# ============================================
# Swift GRPO Training Configuration - Colocate Mode
# Optimized for: 1x H100 GPU (80GB VRAM)
# Dataset: training_data_swift_format.json (converted with <answer> tags)
# Reward functions: accuracy (built-in) + format (built-in)
# ============================================
source .venv/bin/activate

# Single GPU setup (no distributed training)
export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=https://huggingface.co

# GRPO Training with Colocate Mode (1 GPU) - Using Built-in Rewards
uv run swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen3-4B \
    --model_type qwen3 \
    --template qwen3_thinking \
    --system "Bạn là một chuyên gia giải quyết trắc nghiệm khó. Trả lời theo format: <think>[lập luận]</think> <answer>[A/B/C/D]</answer>" \
    --torch_dtype bfloat16 \
    --train_type lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --reward_funcs format accuracy soft_overlong \
    --reward_weights 0.3 1.0 0.3 \
    --soft_cache_length 512 \
    --soft_max_length 1024 \
    --vllm_mode colocate \
    --use_vllm true \
    --vllm_gpu_memory_utilization 0.6 \
    --vllm_enable_lora true \
    --dataset 'training_data_swift_format.json' \
    --load_from_cache_file false \
    --max_completion_length 1024 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 5e-5 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --max_length 2048 \
    --output_dir output_h100_single \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 2 \
    --dataset_num_proc 2 \
    --num_generations 4 \
    --response_prefix "<think>" \
    --temperature 0.9 \
    --log_completions true \
    --report_to none \
    --use_hf true
