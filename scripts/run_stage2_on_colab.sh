#!/usr/bin/env bash
set -euo pipefail

# Provision the best available Colab GPU (falling back gracefully to free T4),
# run Stage 2 experiments, download compact JSONs and plots, and always stop the VM.

SESSION="spm-stage2"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v colab >/dev/null 2>&1; then
  echo "colab CLI not found. Install with: uv tool install --with keyrings.alt google-colab-cli==0.8.1" >&2
  exit 1
fi

GPU_SELECTED=""
cleanup() {
  if [[ -n "$GPU_SELECTED" ]]; then
    echo "Stopping Colab session $SESSION ($GPU_SELECTED)..."
    colab stop -s "$SESSION" || true
  fi
}
trap cleanup EXIT

for tier in A100 L4 G4 T4; do
  echo "Trying Colab GPU tier: $tier..."
  if colab new -s "$SESSION" --gpu "$tier"; then
    GPU_SELECTED="$tier"
    echo "Allocated Colab GPU tier: $GPU_SELECTED"
    break
  fi
done

if [[ -z "$GPU_SELECTED" ]]; then
  echo "No GPU tier was available on this account. Exiting without running." >&2
  exit 1
fi

colab exec -s "$SESSION" -f scripts/probe_colab_gpu.py
colab install -s "$SESSION" transformer-lens==4.5.0 captum==0.9.0 circuitsvis==1.43.3 datasets==5.2.0 einops==0.8.2 scikit-learn==1.10.0 scipy==1.18.1 pandas==3.1.2 matplotlib==3.11.2
colab upload -s "$SESSION" pyproject.toml /content/pyproject.toml
echo "NOTE: Upload src/spm and scripts/ or clone the repo inside the session before running."
echo "Example:"
echo "  colab exec -s $SESSION -f scripts/run_stage2_gpu.py"
echo "  colab download -s $SESSION /content/outputs/summaries/stage2_replications.json outputs/summaries/stage2_replications.json"
