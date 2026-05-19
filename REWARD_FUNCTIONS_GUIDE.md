# GRPO Training - Reward Functions Guide

## ⚠️ Vấn đề với Custom Reward Functions

Custom reward functions (nếu để giải pháp trước) không là cách tốt nhất vì:
1. Swift đã có built-in reward functions tối ưu hóa
2. Phức tạp và khó maintain
3. Có thể gặp lỗi khi tích hợp với vLLM generation

## ✅ Solution: Sử dụng Built-in Reward Functions

### Dữ liệu đã được convert

**File gốc:** `training_data_thinking.json`
- Format: `"solution": "A"`

**File converted:** `training_data_swift_format.json`
- Format: `"solution": "<answer>A</answer>"`

Conversion by: `convert_to_swift_format.py`

```bash
python convert_to_swift_format.py training_data_thinking.json training_data_swift_format.json
```

### Reward Functions Được Sử Dụng

#### 1. **accuracy** (trọng số: 1.0)
- **Tác dụng:** Kiểm tra xem model có trả lời đúng không
- **Yêu cầu:** 
  - Dataset có field `solution` với format `<answer>X</answer>`
  - Model output có tag `<answer>...</answer>`
- **Điểm:** 
  - 1.0 nếu trả lời đúng
  - 0.0 nếu trả lời sai

```python
# MathAccuracy (từ swift/plugin/orm.py)
# Tìm <answer>X</answer> trong cả completion và solution
# So sánh X có khớp không
```

#### 2. **format** (trọng số: 0.2)
- **Tác dụng:** Kiểm tra format output có chuẩn không
- **Pattern:** `<think>...</think><answer>...</answer>`
- **Điểm:**
  - 1.0 nếu format đúng
  - 0.0 nếu format sai

### Bash.sh Configuration

```bash
--reward_funcs accuracy format \
--reward_weights 1.0 0.2 \
--dataset 'training_data_swift_format.json' \
```

**Ý nghĩa:**
- Accuracy được ưu tiên cao (1.0x weight)
- Format là phụ (0.2x weight)
- Tổng reward = 1.0 * accuracy_reward + 0.2 * format_reward

### Example Rewards

| Model Output | Đáp án Đúng | Accuracy | Format | Total Reward |
|---|---|---|---|---|
| `<think>...</think><answer>A</answer>` | A | 1.0 | 1.0 | 1.2 |
| `<think>...</think><answer>B</answer>` | A | 0.0 | 1.0 | 0.2 |
| `A là đáp án` | A | 0.0 (no tag) | 0.0 | 0.0 |
| `<think>...</think><answer>A</answer>` | B | 0.0 | 1.0 | 0.2 |

### Training Command

```bash
bash bash.sh
```

Hoặc chạy trực tiếp:

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=https://huggingface.co

uv run swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen3-4B \
    --model_type qwen3 \
    --template qwen3 \
    --torch_dtype bfloat16 \
    --train_type lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --reward_funcs accuracy format \
    --reward_weights 1.0 0.2 \
    --vllm_mode colocate \
    --use_vllm true \
    --dataset 'training_data_swift_format.json' \
    ... [other parameters]
```

## 📊 Available Built-in Reward Functions (Swift)

Xem tại `ms-swift/swift/plugin/orm.py`:

| Function | Purpose | Requires |
|---|---|---|
| `accuracy` | Kiểm tra đáp án đúng | solution field với `<answer>` tags |
| `format` | Kiểm tra format output | Strict format matching |
| `cosine` | Cosine reward kết hợp accuracy + length | response_token_ids |
| `repetition` | Penalize repeated phrases | - |
| `soft_overlong` | Length penalty | soft_cache_length, soft_max_length |
| `react_format` | Check ReAct format | - |

## 🔄 Custom Rewards (Nếu cần)

Nếu muốn custom logic:
1. Định nghĩa class kế thừa `ORM`
2. Implement `__call__` method
3. Register vào `swift/plugin/orm.py` hoặc import trong training script
4. Sử dụng `--reward_funcs your_custom_function`

## ❌ Lỗi Common

**Error:** `ValueError: remaining_argv: ['--reward_funcs', ...]`
- **Nguyên nhân:** Reward func không được register
- **Fix:** Kiểm tra tên trong `swift/plugin/orm.py`

**Error:** MathAccuracy không tìm thấy `<answer>` tags
- **Nguyên nhân:** Dataset không có format đúng
- **Fix:** Chạy `convert_to_swift_format.py` lại

**Training loss = 0.0, reward = 0.0**
- **Nguyên nhân:** Dữ liệu công format chưa đúng
- **Fix:** Kiểm tra `training_data_swift_format.json` solutions có `<answer>` không

## 📝 Best Practices

1. ✅ Luôn validate dữ liệu trước khi train
   ```bash
   python convert_to_swift_format.py training_data_thinking.json test.json
   head test.json
   ```

2. ✅ Combine multiple rewards (accuracy + format + repetition)
   ```bash
   --reward_funcs accuracy format repetition \
   --reward_weights 1.0 0.2 0.1 \
   ```

3. ✅ Monitor reward distribution trong logs
   - `'rewards/Accuracy/mean'`
   - `'rewards/Format/mean'`
   - `'reward'` (total)

4. ✅ Adjust weights theo dataset
   - Nếu format khó → tăng format weight
   - Nếu accuracy khó → tăng accuracy weight

## 🚀 Next Steps

1. Run training: `bash bash.sh`
2. Monitor rewards: Check `output_h100_single/v*/logging.jsonl`
3. Evaluate: Check `completions.jsonl` output quality
4. Adjust: Tuning reward weights nếu cần
