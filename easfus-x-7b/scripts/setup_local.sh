#!/usr/bin/env bash
# Setup local development environment for zetryn/easfus-x-7b
# Note: Training requires cloud GPU. This sets up dataset prep & inference testing.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=== zetryn/easfus-x-7b Local Setup ==="
echo "Project: $PROJECT_DIR"

# Create virtual environment
cd "$PROJECT_DIR"
python3 -m venv .venv
source .venv/bin/activate

# Install local dev dependencies (no GPU required)
pip install --upgrade pip
pip install \
    datasets \
    huggingface_hub \
    transformers \
    torch --index-url https://download.pytorch.org/whl/cpu \
    wandb \
    jupyter \
    ipykernel \
    tqdm \
    rich \
    pydantic \
    httpx

echo ""
echo "=== Setup Complete ==="
echo "Activate with: source .venv/bin/activate"
echo ""
echo "Next steps:"
echo "  1. Generate dataset:  python dataset/scripts/generate_agent_dataset.py"
echo "  2. Upload dataset to HuggingFace Hub"
echo "  3. Open Colab notebook: training/colab/train_easfus_x_7b.ipynb"
echo "  4. Run training on A100 GPU"
echo "  5. Model publishes to: zetryn/easfus-x-7b"
