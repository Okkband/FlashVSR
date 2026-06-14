#!/bin/bash
# 在 cuda-devel 容器内编译 block_sparse_attn，产物输出到 /out
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
PIP_INDEX="${PIP_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
PIP_TRUSTED="${PIP_TRUSTED:-mirrors.aliyun.com}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
SRC="${BLOCK_SPARSE_SRC:-/src/Block-Sparse-Attention}"
OUT="${BLOCK_SPARSE_OUT:-/out}"

apt-get update && apt-get install -y --no-install-recommends \
  python3 python3-pip python3-dev git ninja-build \
  && ln -sf /usr/bin/python3 /usr/bin/python \
  && rm -rf /var/lib/apt/lists/*

python -m pip install -U "pip>=24" "setuptools>=65" wheel packaging \
  -i "${PIP_INDEX}" --trusted-host "${PIP_TRUSTED}"

pip install torch==2.6.0 --index-url "${TORCH_INDEX}"

echo "[install_block_sparse] building from ${SRC} ..."
pip install "${SRC}" --no-build-isolation \
  -i "${PIP_INDEX}" --trusted-host "${PIP_TRUSTED}"

python -c "import block_sparse_attn; print('[install_block_sparse] import ok')"

SITE=/usr/local/lib/python3.10/dist-packages
mkdir -p "${OUT}"
cp -a "${SITE}/block_sparse_attn" "${OUT}/"
cp -a "${SITE}/block_sparse_attn-"*.dist-info "${OUT}/" 2>/dev/null || true
cp -a "${SITE}/block_sparse_attn_cuda"* "${OUT}/" 2>/dev/null || true
echo "[install_block_sparse] artifacts -> ${OUT}"
ls -la "${OUT}"
