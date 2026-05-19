# Fix for Zero Reward Problem

## Problem Encountered

During training, rewards were all 0.0:
```
'rewards/MathAccuracy/mean': 0.0, 'rewards/Format/mean': 0.0, 'reward': 0.0
```

### Root Cause

The model didn't know it should output format `<answer>A</answer>`. The dataset had this format in the `solution` field, but:

1. Model wasn't explicitly told to use this format (no system prompt)
2. Model had no examples of this output format in training data
3. MathAccuracy reward function searches for `<answer>X</answer>` tags in model output - if not present, reward = 0.0

## Solution Applied

### 1. Updated System Prompt
Added explicit instruction to model:
```bash
--system "Bạn là một chuyên gia giải quyết trắc nghiệm khó. Trả lời theo format: <think>[lập luận]</think> <answer>[A/B/C/D]</answer>"
```

### 2. Changed Template 
```bash
--template qwen3_thinking
```
Instead of basic qwen3, using qwen3_thinking which better supports structured reasoning.

### 3. Added Response Prefix
```bash
--response_prefix "<think>"
```
This guides the model to start generating with the thinking tags.

### 4. Pragmatic Reward Configuration
Changed from:
```bash
--reward_funcs accuracy format
--reward_weights 1.0 0.2
```

To:
```bash
--reward_funcs format accuracy soft_overlong
--reward_weights 0.3 1.0 0.3
--soft_cache_length 512
--soft_max_length 1024
```

**Why this works better:**

| Reward | Weight | Why |
|--------|--------|-----|
| `format` | 0.3 | Rewards when model learns to output `<think>...</think><answer>...</answer>` format |
| `accuracy` | 1.0 | Main reward: 1.0 when answer correct, 0.0 when wrong |
| `soft_overlong` | 0.3 | **Provides stable reward signal from the start**, penalizes responses longer than soft_max_length |

**Advantage of soft_overlong:**
- Always produces non-zero reward gradient (not binary like format/accuracy)
- Prevents model from generating extremely long completions
- Helps training stability when format/accuracy rewards are still zero

### 5. Converted Dataset
Created `training_data_swift_format.json` where solutions have proper `<answer>` tags:
```json
{
  "messages": [...],
  "solution": "<answer>A</answer>"  // Format required by MathAccuracy
}
```

## Expected Training Behavior

**Phase 1 (Early steps):**
- Format reward: 0.0 (model still learning)
- Accuracy reward: 0.0 (model hasn't learned format yet)
- **soft_overlong reward: non-zero** (provides gradient signal)
- Model learns to follow system prompt instructions
- Loss should start decreasing

**Phase 2 (After model learns format):**
- Format reward: increases (model outputs correct format)
- Accuracy reward: increases (model learns to answer correctly)
- **Full reward signal** from all three sources

## Monitoring

Check these metrics during training:
```json
{
  "reward": <total reward>,
  "rewards/Format/mean": <format reward>,
  "rewards/MathAccuracy/mean": <accuracy reward>,
  "loss": <training loss>
}
```

If you see:
- ✅ `reward` > 0.3 → soft_overlong working
- ✅ `loss` decreasing → model is learning
- ✅ `rewards/Format/mean` increasing → model learning format
- ✅ `rewards/MathAccuracy/mean` increasing → model learning correct answers

Then training is on track!

## If Rewards Stay Zero

1. **Check completions**: Run validation after few steps
   ```bash
   tail output_h100_single/v*/completions.jsonl | head -5
   ```
   Look for `<think>` and `<answer>` tags in model output.

2. **Check if model is learning the system prompt**:
   - System prompt might be overridden by template
   - Try without --system flag if needed
   - Or adjust prompt verbosity

3. **Alternative approach** (if stuck):
   - Remove accuracy/format rewards temporarily
   - Train with just `soft_overlong` + `repetition`
   - Once model output quality improves, re-add accuracy

## Files Changed

1. **bash.sh**: Updated system prompt, template, rewards
2. **training_data_swift_format.json**: Created (with `<answer>` tags)
3. **convert_to_swift_format.py**: Created (conversion script)
4. Custom reward scripts: Can delete (not needed with built-in)

## Next Steps

1. Run training: `bash bash.sh`
2. Monitor output after 50 steps (check for non-zero rewards)
3. If still zero after 100 steps, adjust configuration
4. Once rewards are non-zero, training should progress normally
