# d1-LAC: Diffusion-Based Critic for Actor-Critic Decision-Making

This project replaces the QLLM critic in the **LAC** (Actor-Critic) framework with a diffusion-based critic from the **d1** model, using denoised reconstruction likelihood to guide action selection.

## What Changed

- **New critic module**: `LAC/alfworld/d1_critic.py` implements `get_d1_critic_score()`
- **Modified notebook**: `LAC/alfworld/LAC.ipynb` now uses d1 critic instead of QLLM

## Setup

### Option 1: Using Nix (Recommended)
```bash
nix-shell                    # Creates .venv automatically
pip install -r requirements.txt
```

### Option 2: Using Conda
```bash
conda create -n d1-lac python=3.10
conda activate d1-lac
pip install -r requirements.txt

# Install ALFWorld
git clone https://github.com/alfworld/alfworld.git /tmp/alfworld
pip install -e /tmp/alfworld
```

## Testing

```bash
# Verify d1 critic module
cd LAC/alfworld
python -c "from d1_critic import get_d1_critic_score; print('✓ Works')"

# Test with d1 model (update model path first!)
python << 'EOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
from d1_critic import get_d1_critic_score

model_path = "../d1/path/to/checkpoint"  # UPDATE THIS
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path)

trajectory = "You are in a room. There is a table."
score = get_d1_critic_score(model, tokenizer, trajectory)
print(f"Score: {score.item():.4f}")
EOF
```

## Running Experiments

1. Update model paths in `LAC/alfworld/LAC.ipynb`
2. Run the notebook:
   ```bash
   jupyter notebook LAC/alfworld/LAC.ipynb
   ```

## Project Structure

```
d1-lac/
├── LAC/
│   └── alfworld/
│       ├── d1_critic.py       # d1-based critic
│       └── LAC.ipynb          # Main experiment notebook
├── shell.nix                  # Nix environment
├── requirements.txt           # Dependencies
└── README.md
```

**Note**: Reference the original d1 model at `../d1/`

## Citation

```bibtex
@article{zhao2025d1,
  title={d1: Scaling reasoning in diffusion large language models via reinforcement learning},
  author={Zhao, Siyan and Gupta, Devaansh and Zheng, Qinqing and Grover, Aditya},
  journal={arXiv preprint arXiv:2504.12216},
  year={2025}
}
```
