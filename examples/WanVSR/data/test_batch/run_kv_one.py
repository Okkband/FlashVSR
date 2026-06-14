#!/usr/bin/env python3
"""单进程跑一个 kv_ratio（原生模式），上传 TOS 打印链接。用法: run_kv_one.py <kv>"""
import importlib.util
import sys
import time
from pathlib import Path

WANVSR = Path("/mnt/nas/AIGC/project/FlashVSR/examples/WanVSR")
sys.path.insert(0, str(WANVSR))

from app.tos_upload import upload_file_to_tos  # noqa: E402

WORK = WANVSR / "data" / "test_batch" / "output" / "native_once"
SRC = WORK / "source.mp4"


def main():
    kv = float(sys.argv[1])
    spec = importlib.util.spec_from_file_location(
        "tiny_new", WANVSR / "infer_flashvsr_v1.1_tiny_new.py")
    tiny = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiny)

    out = WORK / f"tiny_native_kv{int(kv)}.mp4"
    t0 = time.time()
    tiny.run_job(str(SRC), str(out), seed=0, scale=0.0,
                 sparse_ratio=2.0, kv_ratio=kv)
    dt = time.time() - t0
    res = upload_file_to_tos(
        str(out), key_path="video/vsr/flashvsr_test",
        object_filename=f"duobaan_tiny_native_kv{int(kv)}")
    print(f"\nRESULT kv={int(kv)} ({dt:.1f}s) {res['url']}")


if __name__ == "__main__":
    main()
