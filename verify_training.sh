#!/bin/bash
# Quick verification checklist for GRPO training

echo "🔍 GRPO Training Verification Checklist"
echo "========================================"
echo ""

# Check 1: Dataset format
echo "✓ Check 1: Dataset has <answer> tags"
python3 -c "
import json
d = json.load(open('training_data_swift_format.json'))
sample = d[0]
solutions_with_tags = [item['solution'] for item in d[:10] if '<answer>' in item.get('solution', '')]
if len(solutions_with_tags) == 10:
    print(f'  ✅ All solutions have <answer> tags')
    print(f'  Example: {solutions_with_tags[0]}')
else:
    print(f'  ❌ Only {len(solutions_with_tags)}/10 have tags')
" || echo "  Error checking dataset"

echo ""

# Check 2: Bash script parameters
echo "✓ Check 2: Bash script has correct parameters"
if grep -q "system.*<answer>" bash.sh; then
    echo "  ✅ System prompt mentions <answer> tags"
else
    echo "  ❌ System prompt not configured"
fi

if grep -q "response_prefix.*<think>" bash.sh; then
    echo "  ✅ Response prefix set to <think>"
else
    echo "  ❌ Response prefix not configured"
fi

if grep -q "template qwen3_thinking" bash.sh; then
    echo "  ✅ Using qwen3_thinking template"
else
    echo "  ⚠️  Using default template"
fi

if grep -q "soft_overlong" bash.sh; then
    echo "  ✅ soft_overlong reward configured"
else
    echo "  ❌ soft_overlong not configured"
fi

echo ""

# Check 3: Training status
echo "✓ Check 3: Check latest training output"
if [ -d "output_h100_single" ]; then
    latest_dir=$(ls -td output_h100_single/v*/  2>/dev/null | head -1)
    if [ -f "$latest_dir/logging.jsonl" ]; then
        echo "  Latest checkpoint: $latest_dir"
        echo ""
        echo "  Last 3 log entries:"
        tail -3 "$latest_dir/logging.jsonl" | python3 -c "
import sys
import json
for line in sys.stdin:
    try:
        data = json.loads(line)
        print(f\"    Step: {data.get('global_step/max_steps', 'N/A')}\")
        print(f\"      reward: {data.get('reward', 0):.4f}\")
        print(f\"      Format reward: {data.get('rewards/Format/mean', 0):.4f}\")
        print(f\"      Accuracy reward: {data.get('rewards/MathAccuracy/mean', 0):.4f}\")
        print(f\"      loss: {data.get('loss', 0):.4f}\")
        print()
    except:
        pass
        " || echo "  Error parsing logs"
    else
        echo "  ❌ No logging file found yet"
    fi
else
    echo "  ⚠️  No training output directory yet (training not started?)"
fi

echo ""

# Check 4: Model generation test
echo "✓ Check 4: Check if model generates with tags"
if [ -d "output_h100_single" ]; then
    latest_dir=$(ls -td output_h100_single/v*/  2>/dev/null | head -1)
    if [ -f "$latest_dir/completions.jsonl" ]; then
        echo "  Found completions.jsonl"
        echo ""
        echo "  Sample model outputs (first 3):"
        python3 << 'EOF'
import json
with open(list(sorted(__import__('glob').glob('output_h100_single/v*/completions.jsonl')))[-1]) as f:
    lines = []
    for i, line in enumerate(f):
        if i >= 3:
            break
        lines.append(json.loads(line))
    
    for i, item in enumerate(lines):
        output = item.get('output', {'text': ''})
        text = output.get('text', '')[:200]
        has_think = '<think>' in text or 'think' in text.lower()
        has_answer = '<answer>' in text
        print(f"  Sample {i+1}:")
        print(f"    Has <think>: {'✅' if has_think else '❌'}")
        print(f"    Has <answer>: {'✅' if has_answer else '❌'}")
        print(f"    Text preview: {text[:100]}...")
        print()
EOF
    else
        echo "  ❌ No completions.jsonl yet"
    fi
else
    echo "  ⚠️  Training directory not ready"
fi

echo ""
echo "========================================"
echo "Run this script periodically to track progress:"
echo "  bash verify_training.sh"
echo ""
