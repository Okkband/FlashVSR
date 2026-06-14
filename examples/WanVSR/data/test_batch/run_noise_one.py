#!/usr/bin/env python3
"""单进程跑一个 noise_corr(α)（原生模式, kv=6），上传 TOS。用法: run_noise_one.py <alpha>"""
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
    a = float(sys.argv[1])
    tag = str(a).replace(".", "p")
    spec = importlib.util.spec_from_file_location(
        "tiny_new", WANVSR / "infer_flashvsr_v1.1_tiny_new.py")
    tiny = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiny)

    out = WORK / f"tiny_native_kv6_noise{tag}.mp4"
    t0 = time.time()
    tiny.run_job(str(SRC), str(out), seed=0, scale=0.0,
                 sparse_ratio=2.0, kv_ratio=6.0, noise_corr=a)
    dt = time.time() - t0
    res = upload_file_to_tos(
        str(out), key_path="video/vsr/flashvsr_test",
        object_filename=f"duobaan_tiny_kv6_noise{tag}")
    print(f"\nRESULT alpha={a} ({dt:.1f}s) {res['url']}")


if __name__ == "__main__":
    main()
