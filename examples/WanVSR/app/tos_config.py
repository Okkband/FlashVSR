"""TOS 默认配置（与 video_super_resolution/Dockerfile 一致；环境变量可覆盖）。"""

from __future__ import annotations

import os

DEFAULT_TOS_ENDPOINT = "tos-cn-beijing.volces.com"
DEFAULT_TOS_REGION = "cn-beijing"
DEFAULT_TOS_BUCKET_NAME = "ideaflow"
# 通过环境变量 TOS_ACCESS_KEY / TOS_SECRET_KEY 配置，勿将密钥提交到仓库
DEFAULT_TOS_ACCESS_KEY = ""
DEFAULT_TOS_SECRET_KEY = ""
DEFAULT_TOS_KEY_PATH = "flashvsr/output"


def tos_endpoint() -> str:
    return os.getenv("TOS_ENDPOINT", DEFAULT_TOS_ENDPOINT)


def tos_region() -> str:
    return os.getenv("TOS_REGION", DEFAULT_TOS_REGION)


def tos_bucket_name() -> str:
    return os.getenv("TOS_BUCKET_NAME", DEFAULT_TOS_BUCKET_NAME)


def tos_access_key() -> str:
    return os.getenv("TOS_ACCESS_KEY", DEFAULT_TOS_ACCESS_KEY)


def tos_secret_key() -> str:
    return os.getenv("TOS_SECRET_KEY", DEFAULT_TOS_SECRET_KEY)


def tos_key_path() -> str:
    return os.getenv("TOS_KEY_PATH", DEFAULT_TOS_KEY_PATH)
