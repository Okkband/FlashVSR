#!/bin/bash
set -e

WANVSR_DIR="${WANVSR_DIR:-/mnt/nas/AIGC/project/FlashVSR/examples/WanVSR}"
PORT="${PORT:-9891}"
MAX_CONCURRENT_JOBS="${MAX_CONCURRENT_JOBS:-1}"

cd "$WANVSR_DIR"
source /root/anaconda3/etc/profile.d/conda.sh
conda activate flashvsr
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 默认推理配置：原生模式 + kv=6 + noise_corr=0.5 + 光流时域平滑
export SCALE="${SCALE:-0.0}"
export KV_RATIO="${KV_RATIO:-6}"
export NOISE_CORR="${NOISE_CORR:-0.5}"
export FLOW_STRENGTH="${FLOW_STRENGTH:-0.8}"
export WARMUP_FRAMES="${WARMUP_FRAMES:-8}"

exec python -m uvicorn app.main:app --host 0.0.0.0 --port "$PORT" --workers 1
