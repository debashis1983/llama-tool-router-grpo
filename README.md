# 🚀 LLaMA Tool Router - Pure PyTorch GRPO Training

Train small language models for **agentic tool selection** using Group Relative Policy Optimization (GRPO) - implemented from scratch in pure PyTorch.

[![Model on HuggingFace](https://img.shields.io/badge/🤗%20Model-debashis%2Fllama--1b--tool--router--grpo-blue)](https://huggingface.co/debashis/llama-1b-tool-router-grpo)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

## 🎯 Results

| Metric | Value |
|--------|-------|
| **Validation Accuracy** | **87.94%** |
| **Parameters** | 1B |
| **Training** | GRPO only (no SFT) |
| **Training Time** | ~7 hours (3 epochs) |

![Training Dashboard](assets/training_dashboard.png)

## 💡 Why This Project?

**The Problem**: Agentic AI systems rely on expensive LLM API calls (GPT-4, Claude) for every tool routing decision.This is also true for MCP based architectures.

| | GPT-4 / Claude API | Trained Small Model |
|--|-------------------|---------------------|
| **Latency** | 2-5 seconds | **100-500ms** |
| **Cost/call** | $0.01-0.03 | **~$0.0001** |
| **Privacy** | Cloud | **Local** |
| **Offline** | ❌ | ✅ |

**The Solution**: Train small, specialized models for tool selection using GRPO.

> 💡 This aligns with NVIDIA's research showing small models are essential for agentic AI to reach its true potential.

## 🔧 Installation

```bash
git clone https://github.com/YOUR_USERNAME/llama-tool-router-grpo.git
cd llama-tool-router-grpo

pip install -r requirements.txt
```

## 📁 Project Structure

```
llama-tool-router-grpo/
├── train_grpo_xlam.py      # Main GRPO training script
├── sft_xlam.py             # Optional SFT pre-training
├── plot_training_curves.py # Generate training visualizations
├── inference.py            # Run inference with trained model
├── requirements.txt
├── assets/
│   └── training_dashboard.png
└── README.md
```

## 🚀 Quick Start

### Option 1: Use Pre-trained Model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "debashis/llama-1b-tool-router-grpo",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("debashis/llama-1b-tool-router-grpo")

# See inference.py for full example
```


## 📖 Training Guide

### GRPO Training (Main Script)

```bash
python train_grpo_xlam.py --train \
    --model-name meta-llama/Llama-3.2-1B-Instruct \
    --ref-model-name meta-llama/Llama-3.2-1B-Instruct \
    --epochs 3 \
    --batch-size 2 \
    --group-size 4 \
    --learning-rate 1e-6 \
    --beta 0.1 \
    --temperature 0.7 \
    --max-train-examples 5000 \
    --output-dir checkpoints_grpo
```

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model-name` | LLaMA 3.2 1B | Model to train |
| `--ref-model-name` | Same as model | Reference model for KL penalty |
| `--beta` | 0.1 | KL divergence coefficient |
| `--temperature` | 0.7 | Generation temperature (higher = more exploration) |
| `--group-size` | 4 | Responses per prompt for GRPO |


## 📊 Generate Training Curves

```bash
python plot_training_curves.py \
    --input checkpoints_grpo/training_history.csv \
    --output plots/
```


Generates:
- `reward_progression.png` - Reward over training
- `loss_components.png` - Total/Policy/KL loss
- `training_dashboard.png` - Combined dashboard
- `epoch_comparison.png` - Per-epoch analysis

## 🧠 How GRPO Works

```python
# Core GRPO algorithm in ~10 lines
for prompt, ground_truth in dataset:
    # 1. Generate group of responses
    responses = [model.generate(prompt) for _ in range(group_size)]
    
    # 2. Compute rewards
    rewards = [reward_fn(r, ground_truth) for r in responses]
    
    # 3. Compute advantages (group normalization)
    advantages = (rewards - mean(rewards)) / std(rewards)
    
    # 4. Policy gradient with KL penalty
    policy_loss = -mean(advantages * log_probs)
    kl_loss = mean(policy_log_prob - ref_log_prob)
    total_loss = policy_loss + beta * kl_loss
    
    # 5. Update
    total_loss.backward()
    optimizer.step()
```

### Key Insights

1. **Reward Variance is Critical** - GRPO needs different rewards across the group to compute gradients. Zero variance = zero learning.

2. **Temperature Controls Exploration** - Higher temperature (0.7) during training creates diverse responses for meaningful gradients.

3. **KL Penalty Prevents Drift** - Keeps the model close to reference while allowing improvement.

4. **No SFT Required** - Pure GRPO can learn tool calling from scratch (though SFT can speed up convergence).

## 🎯 Reward Function

```python
def compute_reward(response, ground_truth):
    reward = 0.0
    
    # 10%: Valid JSON format
    if has_valid_json(response):
        reward += 0.1
    
    # 50%: Correct function name
    if predicted_function == expected_function:
        reward += 0.5
        
        # 40%: Correct arguments (only if function correct)
        reward += 0.4 * argument_accuracy
    
    return reward
```

## 📈 Training Progression

```
Step 500:   val_reward = 0.78 (78%)
Step 1000:  val_reward = 0.80 (80%)
Step 2000:  val_reward = 0.85 (85%)
Step 7500:  val_reward = 0.88 (87.94%) ✓ Final
```

## 🔗 Links

- **🤗 Model**: [debashis/llama-1b-tool-router-grpo](https://huggingface.co/debashis/llama-1b-tool-router-grpo)
- **📊 Dataset**: [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- **📝 LinkedIn Post**: [Coming Soon]

## 📄 Citation

```bibtex
@misc{llama-tool-router-grpo-2025,
  author = {Debashis Ghosh},
  title = {LLaMA Tool Router: Pure PyTorch GRPO for Agentic Systems},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/debashis1983/llama-tool-router-grpo}
}
```

## 📜 License

Apache 2.0 - See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [Salesforce xLAM Dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- [DeepSeek GRPO Paper](https://arxiv.org/abs/2402.03300)
- Meta LLaMA Team

---

**Small models are the future of Agentic Orchestrator.** 🚀
