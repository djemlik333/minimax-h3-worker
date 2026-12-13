#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Activate Vast.ai PyTorch venv if present
if [ -f /venv/main/bin/activate ]; then
  # shellcheck disable=SC1091
  source /venv/main/bin/activate
fi

mkdir -p /workspace/logs
exec 9>/workspace/logs/start.lock
if ! flock -n 9; then
  echo "Another start.sh instance is already running; exiting duplicate."
  exit 0
fi

log_step() {
  echo "$1"
  echo "$1" >> /workspace/logs/model_server.log
}

log_step "=== [1/5] Installing system packages (ffmpeg, git) ==="
apt-get update -qq
apt-get install -y -qq ffmpeg git curl > /dev/null

log_step "=== [2/5] Installing ComfyUI (latest master with native MiniMax-H3 Ref2VA) ==="
if [ ! -d /workspace/ComfyUI/.git ]; then
  rm -rf /workspace/ComfyUI
  git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git /workspace/ComfyUI
else
  (cd /workspace/ComfyUI && git pull --ff-only || true)
fi

log_step "=== [3/5] Installing Python dependencies + comfy-kitchen + FastAPI ==="
pip install -q --no-cache-dir -r /workspace/ComfyUI/requirements.txt
pip install -q --no-cache-dir "huggingface_hub>=0.26.0" hf_transfer fastapi "uvicorn[standard]" requests

log_step "=== [4/5] Downloading MiniMax-H3 Ref2VA (int8_convrot + nvfp4 + LightX2V Turbo, ~41GB) ==="
python - <<'PY' | tee -a /workspace/logs/model_server.log
import os
from huggingface_hub import hf_hub_download

models_dir = "/workspace/ComfyUI/models"

downloads = [
    ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "diffusion_models"),
    ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders"),
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"),
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"),
    ("lightx2v/Minimax-h3-Turbo", "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors", "loras"),
    ("lightx2v/Minimax-h3-Turbo", "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", "loras"),
]

for repo, filename, target_subdir in downloads:
    target_dir = os.path.join(models_dir, target_subdir)
    os.makedirs(target_dir, exist_ok=True)
    basename = os.path.basename(filename)
    final_path = os.path.join(target_dir, basename)
    if os.path.exists(final_path) and os.path.getsize(final_path) > 100_000_000:
        print(f"Downloading skipped (cached): {basename}", flush=True)
        continue
    print(f"Downloading {repo}/{filename} -> {final_path}...", flush=True)
    local_path = hf_hub_download(repo_id=repo, filename=filename, local_dir=models_dir if "/" in filename else target_dir)
    if os.path.abspath(local_path) != os.path.abspath(final_path):
        os.replace(local_path, final_path)
    print(f"Downloading finished: {basename}", flush=True)

print("WEIGHTS READY!", flush=True)
PY

log_step "=== [5/5] Starting headless ComfyUI (--highvram) + FastAPI worker ==="
# Optional SageAttention acceleration if available for installed torch/CUDA
pip install -q --no-cache-dir sageattention 2>/dev/null || true
SAGE_FLAG=""
if python -c "import sageattention" 2>/dev/null; then
  SAGE_FLAG="--use-sage-attention"
  log_step "SageAttention detected -> enabling --use-sage-attention"
fi
nohup python /workspace/ComfyUI/main.py \
  --listen 127.0.0.1 \
  --port 8188 \
  --highvram \
  $SAGE_FLAG \
  --disable-auto-launch \
  >> /workspace/logs/comfyui.log 2>&1 </dev/null &
echo "COMFYUI_PID=$!"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
nohup uvicorn model_server:app --host 0.0.0.0 --port "${MODEL_SERVER_PORT:-8000}" >> /workspace/logs/model_server.log 2>&1 </dev/null &
echo "MODEL_SERVER_PID=$!"
