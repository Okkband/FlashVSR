"""Download video from HTTP(S) URL."""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_MAX_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_DOWNLOAD_RETRIES = 5
DEFAULT_RETRY_BASE_DELAY = 2.0


def suffix_from_url(video_url: str) -> str:
    path = urllib.parse.urlparse(video_url).path
    suffix = Path(path).suffix
    if suffix and len(suffix) <= 10:
        return suffix.lower() if suffix.isupper() else suffix
    return ".mp4"


def download_video_from_url(
    video_url: str,
    dst: Path,
    *,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> None:
    parsed = urllib.parse.urlparse(video_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("video_url must be http or https")

    retries = max(1, int(os.environ.get("FLASHVSR_DOWNLOAD_RETRIES", str(DEFAULT_DOWNLOAD_RETRIES))))
    base_delay = float(os.environ.get("FLASHVSR_DOWNLOAD_RETRY_DELAY", str(DEFAULT_RETRY_BASE_DELAY)))

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                video_url,
                headers={"User-Agent": "flashvsr-api/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                if status and status >= 400:
                    raise ValueError(f"download failed with HTTP status {status}")
                total = 0
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open("wb") as f:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError("video file too large")
                        f.write(chunk)
            return
        except ValueError:
            raise
        except urllib.error.HTTPError as e:
            raise ValueError(f"download failed with HTTP status {e.code}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            if attempt + 1 >= retries:
                break
            delay = base_delay * (2**attempt)
            time.sleep(delay)

    assert last_err is not None
    raise ValueError(
        f"download failed after {retries} attempts: {last_err}"
    ) from last_err
