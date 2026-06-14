# FlashVSR 纯运行环境镜像
# 关键：Python 必须用 3.11.13（与宿主机 conda 一致），Ubuntu apt 的 3.11.0rc1 会导致 block_sparse_attn 花屏
# 构建: bash docker/build.sh
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git curl ca-certificates wget libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Miniconda Python 3.11.13（与宿主机 flashvsr 环境对齐）
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm -f /tmp/miniconda.sh

ENV PATH="/opt/conda/bin:$PATH"

RUN conda create -y -n flashvsr \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/ \
    --override-channels \
    python=3.11.13 pip setuptools wheel ffmpeg \
    && conda clean -afy

ENV PATH="/opt/conda/envs/flashvsr/bin:$PATH"

ARG PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/
ARG PIP_TRUSTED=mirrors.aliyun.com
# PyTorch CUDA 包也走阿里云（勿用 download.pytorch.org，国内极慢）
ARG TORCH_INDEX=https://mirrors.aliyun.com/pytorch-wheels/cu124

RUN python -m pip install -U "pip>=24" "setuptools>=65" wheel \
    -i "${PIP_INDEX}" --trusted-host "${PIP_TRUSTED}" \
    && pip config set global.index-url "${PIP_INDEX}" \
    && pip config set global.trusted-host "${PIP_TRUSTED}"

RUN pip install \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url "${TORCH_INDEX}"

COPY FlashVSR/docker/requirements-docker.txt /tmp/requirements-docker.txt
COPY FlashVSR/docker/requirements-api.txt /tmp/requirements-api.txt
RUN pip install -r /tmp/requirements-docker.txt -r /tmp/requirements-api.txt \
    -i "${PIP_INDEX}" --trusted-host "${PIP_TRUSTED}" \
    && rm -f /tmp/requirements-docker.txt /tmp/requirements-api.txt

# 宿主机 conda 下编译的 block_sparse_attn egg（须配合 Python 3.11.13）
COPY Block-Sparse-Attention/dist/block_sparse_attn-0.0.2-py3.11-linux-x86_64.egg /tmp/block_sparse_attn.egg
RUN python -c "\
import site, zipfile, sys; \
p=site.getsitepackages()[0]; \
zipfile.ZipFile('/tmp/block_sparse_attn.egg').extractall(p); \
print('python', sys.version)" \
    && rm -f /tmp/block_sparse_attn.egg \
    && python -c "import torch; import block_sparse_attn; print('block_sparse_attn ok')"

WORKDIR /workspace
CMD ["sleep", "infinity"]
