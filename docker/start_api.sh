#!/bin/bash
# 容器内启动 FlashVSR API（环境变量在此配置）
set -euo pipefail

# ---------- 路径 ----------
export FLASHVSR_ROOT="${FLASHVSR_ROOT:-/workspace/FlashVSR}"
export WANVSR_DIR="${WANVSR_DIR:-${FLASHVSR_ROOT}/examples/WanVSR}"

# ---------- 服务 ----------
export PORT="${PORT:-9891}"
export MAX_CONCURRENT_JOBS="${MAX_CONCURRENT_JOBS:-1}"
export SUFFIX="${SUFFIX:-flashvsr}"

# ---------- 推理参数 ----------
export SCALE="${SCALE:-0.0}"
export KV_RATIO="${KV_RATIO:-6}"
export NOISE_CORR="${NOISE_CORR:-0.5}"
export FLOW_STRENGTH="${FLOW_STRENGTH:-0.8}"
export WARMUP_FRAMES="${WARMUP_FRAMES:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ---------- TOS（按需取消注释或 export 覆盖） ----------
export TOS_ENDPOINT="${TOS_ENDPOINT:-tos-cn-beijing.volces.com}"
export TOS_REGION="${TOS_REGION:-cn-beijing}"
export TOS_BUCKET_NAME="${TOS_BUCKET_NAME:-ideaflow}"
export TOS_KEY_PATH="${TOS_KEY_PATH:-flashvsr/output}"
# export TOS_ACCESS_KEY="your-access-key"
# export TOS_SECRET_KEY="your-secret-key"

# ---------- 挂载代码（依赖已在镜像内；勿 pip install -e，否则会重装 requirements.txt 里的 opencv-python） ----------
if [[ ! -d "${FLASHVSR_ROOT}/diffsynth" ]]; then
  echo "[start_api] ERROR: 未找到 ${FLASHVSR_ROOT}/diffsynth，请确认已挂载代码"
  exit 1
fi
export PYTHONPATH="${FLASHVSR_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if ! python -c "import torch; import block_sparse_attn" 2>/dev/null; then
  echo "[start_api] ERROR: 缺少 block_sparse_attn，推理会报 ModuleNotFoundError"
  echo "  请重建镜像: cd ${FLASHVSR_ROOT} && bash docker/build.sh"
  exit 1
fi

if [[ ! -d "${WANVSR_DIR}/FlashVSR-v1.1" ]]; then
  echo "[start_api] WARN: 未找到模型 ${WANVSR_DIR}/FlashVSR-v1.1"
fi

cd "${WANVSR_DIR}"
echo "[start_api] FlashVSR API @ 0.0.0.0:${PORT}  cwd=${WANVSR_DIR}"
exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT}" --workers 1
