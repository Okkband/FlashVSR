#!/usr/bin/env python3
"""跑单个视频（新「原生模式」scale=0），上传 TOS 并打印结果链接。"""
import importlib.util
import sys
import time
from pathlib import Path

WANVSR = Path("/mnt/nas/AIGC/project/FlashVSR/examples/WanVSR")
sys.path.insert(0, str(WANVSR))

from app.tos_upload import upload_file_to_tos          # noqa: E402
from app.video_download import download_video_from_url  # noqa: E402

VIDEO_URL = (
    "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/"
    "%E5%A4%9A%E5%B7%B4%E8%83%BA-%E5%8D%95%E5%8F%8C%E5%8F%8C-%E6%A9%99.mp4"
)

WORK = WANVSR / "data" / "test_batch" / "output" / "native_once"
WORK.mkdir(parents=True, exist_ok=True)
SRC = WORK / "source.mp4"
OUT = WORK / "FlashVSR_Tiny_native_scale0.mp4"


def load_tiny():
    spec = importlib.util.spec_from_file_location(
        "tiny_new", WANVSR / "infer_flashvsr_v1.1_tiny_new.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if not SRC.exists():
        print(f"Downloading -> {SRC}")
        download_video_from_url(VIDEO_URL, SRC)
    print(f"Source: {SRC} ({SRC.stat().st_size/1e6:.1f} MB)")

    tiny = load_tiny()
    t0 = time.time()
    # scale=0 -> 原生模式：不人为降采样
    tiny.run_job(str(SRC), str(OUT), seed=0, scale=0.0, sparse_ratio=2.0)
    print(f"Inference total: {time.time()-t0:.1f}s -> {OUT}")

    res = upload_file_to_tos(
        str(OUT),
        key_path="video/vsr/flashvsr_test",
        object_filename="duobaan_tiny_native_scale0",
    )
    print("\n===== RESULT =====")
    print(res["url"])


if __name__ == "__main__":
    main()
