#!/bin/bash
# 编译 block_sparse_attn 到 docker/prebuilt/（仅需执行一次，或依赖变更时重做）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT_ROOT="$(cd "${ROOT}/.." && pwd)"
BLOCK_SPARSE="${PROJECT_ROOT}/Block-Sparse-Attention"
PREBUILT="${ROOT}/docker/prebuilt"
MARKER="${PREBUILT}/.ok"

if [[ -f "${MARKER}" ]]; then
  echo "block_sparse_attn 已编译: ${PREBUILT}"
  exit 0
fi

if [[ ! -d "${BLOCK_SPARSE}" ]]; then
  echo "ERROR: 未找到 ${BLOCK_SPARSE}"
  exit 1
fi

echo "编译 block_sparse_attn（约 10-20 分钟，仅首次）..."
rm -rf "${PREBUILT}"
mkdir -p "${PREBUILT}"

docker run --rm --gpus all \
  -v "${BLOCK_SPARSE}:/src/Block-Sparse-Attention:ro" \
  -v "${ROOT}/docker/install_block_sparse.sh:/install.sh:ro" \
  -v "${PREBUILT}:/out" \
  nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 \
  bash /install.sh

touch "${MARKER}"
echo "完成: ${PREBUILT}"
ls -la "${PREBUILT}"
