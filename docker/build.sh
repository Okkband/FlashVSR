#!/bin/bash
# 构建 FlashVSR 环境镜像（最小 context + 预编译 block_sparse_attn egg）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT_ROOT="$(cd "${ROOT}/.." && pwd)"
IMAGE="${IMAGE:-flashvsr:latest}"
EGG="${PROJECT_ROOT}/Block-Sparse-Attention/dist/block_sparse_attn-"*.egg

if ! ls ${EGG} 1>/dev/null 2>&1; then
  echo "ERROR: 未找到预编译 egg: ${PROJECT_ROOT}/Block-Sparse-Attention/dist/"
  exit 1
fi

CTX=/tmp/flashvsr-docker-ctx
rm -rf "${CTX}" && mkdir -p "${CTX}/FlashVSR/docker" "${CTX}/Block-Sparse-Attention/dist"
cp "${ROOT}/Dockerfile" "${CTX}/FlashVSR/"
cp "${ROOT}/docker/requirements-"*.txt "${CTX}/FlashVSR/docker/"
cp ${EGG} "${CTX}/Block-Sparse-Attention/dist/"

echo "构建 ${IMAGE}（context $(du -sh "${CTX}" | cut -f1)）..."
DOCKER_BUILDKIT=0 docker build -t "${IMAGE}" -f "${CTX}/FlashVSR/Dockerfile" "${CTX}" 2>&1 | tee /tmp/flashvsr_build.log

echo ""
echo "构建完成: ${IMAGE}"
echo "启动:"
echo "  docker rm -f flashvsr 2>/dev/null"
echo "  docker run --gpus all -d --name flashvsr -p 9891:9891 -v ${ROOT}:/workspace/FlashVSR ${IMAGE}"
echo "  docker exec -it flashvsr bash /workspace/FlashVSR/docker/start_api.sh"
