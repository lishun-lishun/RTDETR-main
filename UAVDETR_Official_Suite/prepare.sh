#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
suite=UAVDETR_Official_Suite
venv="$suite/.runtime/venv"
if [[ ! -x "$venv/bin/python" ]]; then
    python -m venv --system-site-packages "$venv"
fi
py="$venv/bin/python"
# Keep the active environment's CUDA torch/torchvision pair. Only install extras
# into this private venv, never into the user's RT-DETR environment.
"$py" -c 'import torch, torchvision, yaml; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)'
if ! "$py" -c 'import dill, pywt, cpuinfo; from timm.layers import use_fused_attn; from einops import einsum'; then
    "$py" -m pip install --disable-pip-version-check --no-deps +        "timm==0.9.16" "einops==0.8.1" "dill==0.3.8" "PyWavelets>=1.4,<1.9" "py-cpuinfo==9.0.0"
fi
"$py" -u "$suite/check.py"
