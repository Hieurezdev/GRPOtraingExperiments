# GRPO Training Setup Guide - CUDA 12.8

Hướng dẫn chi tiết cài đặt môi trường cho GRPO training với CUDA 12.8 và ms-swift.

## 📋 Table of Contents

1. [CUDA 12.8 Installation](#cuda-128-installation)
2. [PyTorch with CUDA 12.8](#pytorch-with-cuda-128)
3. [ms-swift Setup](#ms-swift-setup)
4. [Dependencies Installation](#dependencies-installation)
5. [Verification](#verification)
6. [Troubleshooting](#troubleshooting)

---

## CUDA 12.8 Installation

### Prerequisites

```bash
# Check if NVIDIA GPU is available
nvidia-smi

# Expected output should show GPU with compute capability
```

### Install CUDA Toolkit 12.8

**Option 1: Using NVIDIA Repository (Recommended for Ubuntu/Debian)**

```bash
# Download CUDA 12.8 installer
wget https://developer.download.nvidia.com/compute/cuda/12.8.0/local_installers/cuda_12.8.0_550.54.15_linux.run

# Run installer
sudo bash cuda_12.8.0_550.54.15_linux.run

# Follow the prompts:
# - Accept EULA
# - Select CUDA Toolkit (don't install Driver if you have one)
# - Install location: /usr/local/cuda (default)
```

**Option 2: Using Package Manager (Ubuntu 22.04/24.04)**

```bash
# Add NVIDIA repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb

# Update and install
sudo apt-get update
sudo apt-get install cuda-toolkit-12-8

# Install CUDA runtime
sudo apt-get install cuda-runtime-12-8
```

### Set Environment Variables

Add to `~/.bashrc` or `~/.zshrc`:

```bash
# CUDA 12.8 paths
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=${CUDA_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
export CUDA_PATH=${CUDA_HOME}
export CUDA_PATH_V12_8=${CUDA_HOME}

# Optional: CUDNN (if installed separately)
export CUDNN_PATH=/usr/local/cudnn
export LD_LIBRARY_PATH=${CUDNN_PATH}/lib:${LD_LIBRARY_PATH}
```

Reload environment:

```bash
source ~/.bashrc
```

### Verify CUDA Installation

```bash
# Check CUDA version
nvcc --version

# Expected output:
# nvcc: NVIDIA (R) Cuda compiler driver
# Copyright (c) 2005-2024 NVIDIA Corporation
# Built on Tue_Feb_27_16:19:38_PST_2024
# Cuda compilation tools, release 12.8, V12.8.89
# Build cuda_12.8.r12.8/compiler.33666141_0

# Check GPU visibility
nvidia-smi

# Check CUDA paths
echo $CUDA_HOME
echo $LD_LIBRARY_PATH
```

---

## PyTorch with CUDA 12.8

### Install PyTorch for CUDA 12.8

```bash
# Using pip with cu128 (CUDA 12.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Or using conda
conda install pytorch torchvision torchaudio pytorch-cuda=12.8 -c pytorch -c nvidia

# Or using mamba (faster)
mamba install pytorch torchvision torchaudio pytorch-cuda=12.8 -c pytorch -c nvidia
```

### Verify PyTorch Installation

```bash
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# Expected output:
# PyTorch version: 2.8.0+cu128
# CUDA available: True
# CUDA version: 12.8
# GPU: NVIDIA H100
```

---

## ms-swift Setup

### Option 1: Clone from GitHub

```bash
# Clone ms-swift repository
git clone https://github.com/modelscope/ms-swift.git
cd ms-swift

# Install in development mode
pip install -e .

# Or with optional dependencies
pip install -e ".[all]"
```

### Option 2: Install from PyPI (if available)

```bash
# Install latest version
pip install ms-swift

# Or specific version
pip install ms-swift==3.12.6
```

### Option 3: Local Installation (for this project)

```bash
# Already cloned in this project
git clone https://github.com/modelscope/ms-swift.git
cd ms-swift

# Option A: Install as editable package
pip install -e .

# Option B: Use pyproject.toml (if using uv)
cd ..
uv sync
```

### Verify ms-swift Installation

```bash
python -c "
import swift
from swift.llm import get_model_info
print(f'Swift version: {swift.__version__}')
print(f'Swift path: {swift.__file__}')"

# Or check specific components
python -c "
from swift.llm.train.rlhf import SwiftRLHF
from swift.plugin.orm import orms
print('Available reward functions:')
for name in sorted(orms.keys()):
    print(f'  - {name}')"
```

---

## Dependencies Installation

### Core Dependencies for CUDA 12.8

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or use conda
conda create -n grpo python=3.11 cuda-toolkit=12.8
conda activate grpo

# Or use uv (faster)
uv venv
source .venv/bin/activate
```

### Install Project Dependencies

**Using uv (Recommended):**

```bash
# Install all dependencies from pyproject.toml
uv sync

# Install with optional dev dependencies
uv sync --all-extras
```

**Using pip:**

```bash
# Core dependencies
pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# ms-swift and related
pip install ms-swift[all]

# Training libraries
pip install transformers==4.57.6
pip install vllm==0.10.2
pip install trl>=0.15,<0.25

# Utils
pip install peft
pip install datasets
pip install numpy pandas

# Optional but recommended
pip install wandb  # For experiment tracking
pip install safetensors
pip install pyyaml
```

**Using conda:**

```bash
# Create environment with CUDA 12.8
conda create -n grpo python=3.11 pytorch torchvision torchaudio pytorch-cuda=12.8 -c pytorch -c nvidia

conda activate grpo

# Install ms-swift
pip install ms-swift[all]

# Install other packages
pip install vllm==0.10.2
pip install trl>=0.15,<0.25
```

### pyproject.toml Reference

```toml
[project]
name = "grpo-training"
version = "0.1.0"
description = "GRPO training for Qwen-3-4B with Swift"
requires-python = ">=3.11"

dependencies = [
    "torch==2.8.0",
    "torchvision",
    "torchaudio",
    "transformers==4.57.6",
    "vllm==0.10.2",
    "trl>=0.15,<0.25",
    "peft",
    "datasets",
    "numpy",
    "pandas",
    "pyyaml",
    "msgspec",
]

[project.optional-dependencies]
all = [
    "wandb",
    "safetensors",
    "jupyter",
]

[tool.uv]
index-url = "https://download.pytorch.org/whl/cu128"
```

---

## Verification

### Step 1: Check CUDA & GPU

```bash
nvidia-smi

# Should show:
# - GPU memory
# - Driver Version (should be >=550 for CUDA 12.8)
# - CUDA Version: 12.8
```

### Step 2: Verify PyTorch

```bash
python -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available!'
print(f'✓ PyTorch {torch.__version__}')
print(f'✓ CUDA {torch.version.cuda}')
print(f'✓ GPU: {torch.cuda.get_device_name(0)}')"
```

### Step 3: Verify ms-swift

```bash
# Test basic imports
python -c "
from swift.llm.train.rlhf import SwiftRLHF
from swift.plugin.orm import orms
print(f'✓ Swift RLHF loaded')
print(f'✓ Available rewards: {len(orms)} functions')"

# Test vLLM integration
python -c "
from swift.llm import get_model_info
print(f'✓ Model info loader available')"
```

### Step 4: Test Training Setup

```bash
# Dry run (test without actual training)
uv run swift rlhf \
    --model Qwen/Qwen3-4B \
    --model_type qwen3 \
    --dataset training_data_swift_format.json \
    --output_dir test_output \
    --num_train_epochs 0 \
    --do_eval false \
    --dry_run true  # Add this to test without training
```

### Complete Verification Script

```bash
#!/bin/bash
# verify_setup.sh

echo "🔍 GRPO Training Environment Verification"
echo "=========================================="
echo ""

# Check CUDA
echo "1️⃣  CUDA 12.8"
if command -v nvcc &> /dev/null; then
    echo "   ✓ nvcc found: $(nvcc --version | grep release)"
    echo "   ✓ CUDA Home: $CUDA_HOME"
else
    echo "   ✗ nvcc not found. Check CUDA installation."
fi
echo ""

# Check GPU
echo "2️⃣  GPU Status"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | while read line; do
    echo "   ✓ $line"
done
echo ""

# Check PyTorch
echo "3️⃣  PyTorch"
python -c "
import torch
print(f'   ✓ Version: {torch.__version__}')
print(f'   ✓ CUDA: {torch.version.cuda}')
print(f'   ✓ cuDNN: {torch.backends.cudnn.version()}')
print(f'   ✓ GPU Available: {torch.cuda.is_available()}')
" 2>&1 || echo "   ✗ PyTorch check failed"
echo ""

# Check ms-swift
echo "4️⃣  ms-swift"
python -c "
import swift
from swift.plugin.orm import orms
print(f'   ✓ Swift imported')
print(f'   ✓ Reward functions: {len(orms)} available')
" 2>&1 || echo "   ✗ ms-swift check failed"
echo ""

# Check training data
echo "5️⃣  Training Data"
if [ -f "training_data_swift_format.json" ]; then
    count=$(python -c "import json; data=json.load(open('training_data_swift_format.json')); print(len(data))")
    echo "   ✓ training_data_swift_format.json: $count samples"
else
    echo "   ⚠️  training_data_swift_format.json not found"
fi
echo ""

# Check bash.sh
echo "6️⃣  Training Script"
if [ -f "bash.sh" ]; then
    echo "   ✓ bash.sh ready to run"
    echo "   Usage: bash bash.sh"
else
    echo "   ✗ bash.sh not found"
fi
echo ""

echo "=========================================="
echo "✅ Setup verification complete!"
```

Run verification:

```bash
bash verify_setup.sh
```

---

## Troubleshooting

### Issue 1: CUDA not found

**Error:** `Could not find cuda drivers`

**Solution:**

```bash
# Check CUDA installation
ls -la /usr/local/cuda-12.8

# If not found, reinstall CUDA
# Then verify environment variables
echo $CUDA_HOME
echo $PATH
echo $LD_LIBRARY_PATH

# Add missing paths to ~/.bashrc
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=${CUDA_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

source ~/.bashrc
```

### Issue 2: PyTorch can't access CUDA

**Error:** `CUDA out of memory` or `cuda device not found`

**Solution:**

```bash
# Verify PyTorch CUDA version matches system CUDA
python -c "
import torch
print(f'PyTorch CUDA: {torch.version.cuda}')
print(f'System CUDA: {torch.cuda.get_device_name(0)}')"

# If mismatch, reinstall PyTorch for CUDA 12.8
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### Issue 3: NCCL errors during training

**Error:** `undefined symbol: ncclCommWindowDeregister`

**Solution:**

```bash
# Rebuild PyTorch environment
pip uninstall torch vllm trl -y

# Reinstall with compatible versions
pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.10.2
pip install 'trl>=0.15,<0.25'

# Clear cache
rm -rf ~/.cache/huggingface/
rm -rf ~/.cache/modelscope/
```

### Issue 4: ms-swift import errors

**Error:** `ModuleNotFoundError: No module named 'swift'`

**Solution:**

```bash
# Verify installation
pip show ms-swift

# If not installed
pip install ms-swift[all]

# Or install from source
git clone https://github.com/modelscope/ms-swift.git
cd ms-swift
pip install -e .
```

### Issue 5: Out of memory during training

**Solution:** Modify bash.sh parameters:

```bash
# Reduce batch size
--per_device_train_batch_size 1  # Instead of 2

# Increase gradient accumulation
--gradient_accumulation_steps 16  # Instead of 8

# Reduce models and generation parameters
--num_generations 2  # Instead of 4
--max_completion_length 512  # Instead of 1024
```

### Issue 6: CUDA memory fragmentation

**Error:** `CUDA out of memory. Tried to allocate X GiB`

**Solution:**

```bash
# Add memory optimization flag
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Or in bash.sh:
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run swift rlhf ...
```

---

## Quick Start

Once everything is set up:

```bash
# Verify setup
bash verify_setup.sh

# Run training
bash bash.sh

# Monitor training
tail -f output_h100_single/v*/logging.jsonl | python -m json.tool
```

---

## Common Commands

```bash
# Activate environment
source .venv/bin/activate

# Update ms-swift
pip install --upgrade ms-swift

# Check installed versions
pip list | grep -E "torch|swift|vllm|trl|transformers"

# Clear GPU cache (if needed)
python -c "import torch; torch.cuda.empty_cache()"

# Monitor GPU during training
watch -n 1 nvidia-smi

# Kill training if needed
pkill -f "swift rlhf"
```

---

## References

- [NVIDIA CUDA 12.8 Docs](https://docs.nvidia.com/cuda/cuda-12-8-installation-guide/)
- [PyTorch Installation](https://pytorch.org/get-started/locally/)
- [ms-swift GitHub](https://github.com/modelscope/ms-swift)
- [vLLM Documentation](https://docs.vllm.ai/)

---

**Last Updated:** May 19, 2026  
**CUDA Version:** 12.8  
**Python Version:** 3.11+  
**PyTorch Version:** 2.8.0+cu128
