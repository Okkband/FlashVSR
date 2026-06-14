"""Upload file to Volcano TOS."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from urllib.parse import quote

import tos

from .tos_config import (
    tos_access_key,
    tos_bucket_name,
    tos_endpoint,
    tos_region,
    tos_secret_key,
)


def _public_http_url(bucket: str, endpoint: str, object_key: str) -> str:
    parts = object_key.split("/")
    encoded = "/".join(quote(p, safe="") for p in parts if p != "")
    if object_key.startswith("/"):
        encoded = "/" + encoded
    return f"https://{bucket}.{endpoint}/{encoded}"


def upload_file_to_tos(
    file_path: str,
    key_path: str,
    *,
    object_filename: Optional[str] = None,
    original_filename_prefix: Optional[str] = None,
    output_format: str = "mp4",
) -> dict[str, str]:
    ak = tos_access_key()
    sk = tos_secret_key()
    endpoint = tos_endpoint()
    region = tos_region()
    bucket_name = tos_bucket_name()

    if not ak or not sk:
        raise RuntimeError("missing TOS_ACCESS_KEY or TOS_SECRET_KEY")
    if not bucket_name:
        raise RuntimeError("missing TOS_BUCKET_NAME")

    p = Path(file_path)
    if not p.is_file():
        raise RuntimeError("file not found for TOS upload")

    if object_filename and object_filename.strip():
        filename = object_filename.strip()
        if not filename.lower().endswith(".mp4"):
            filename = f"{filename}.mp4"
    elif original_filename_prefix:
        filename = f"{original_filename_prefix}.{output_format}"
    else:
        filename = p.name

    kp = key_path or ""
    if kp and not kp.endswith("/"):
        kp = kp + "/"
    object_key = f"{kp}{filename}" if kp else filename

    client = tos.TosClientV2(ak, sk, endpoint, region)
    client.put_object_from_file(bucket_name, object_key, file_path)
    url = _public_http_url(bucket_name, endpoint, object_key)
    return {"bucket": bucket_name, "object_key": object_key, "url": url}
