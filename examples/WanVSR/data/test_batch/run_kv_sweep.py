#!/usr/bin/env python3
"""原生模式下，扫 kv_ratio（时域 KV 感受野），看脸部时域抖动是否减轻。"""
import importlib.util
import sys
import time
from pathlib import Path

WANVSR = Path("/mnt/nas/AIGC/project/FlashVSR/examples/WanVSR")
sys.path.insert(0, str(WANVSR))

from app.tos_upload import upload_file_to_tos          # noqa: E402

WORK = WANVSR / "data" / "test_batch" / "output" / "native_once"
SRC = WORK / "source.mp4"  # 复用上次下载的源

KV_LIST = [3, 8, 16]


def load_tiny():
    spec = importlib.util.spec_from_file_location(
        "tiny_new", WANVSR / "infer_flashvsr_v1.1_tiny_new.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    assert SRC.exists(), f"source not found: {SRC}"
    tiny = load_tiny()
    pipe = tiny.get_pipeline()

    results = []
    for kv in KV_LIST:
        out = WORK / f"tiny_native_kv{kv}.mp4"
        t0 = time.time()
        tiny.run_job(str(SRC), str(out), seed=0, scale=0.0,
                     sparse_ratio=2.0, kv_ratio=float(kv), pipe=pipe)
        dt = time.time() - t0
        res = upload_file_to_tos(
            str(out), key_path="video/vsr/flashvsr_test",
            object_filename=f"duobaan_tiny_native_kv{kv}")
        results.append((kv, dt, res["url"]))
        print(f"[kv={kv}] {dt:.1f}s -> {res['url']}")

    print("\n===== RESULTS =====")
    for kv, dt, url in results:
        print(f"kv_ratio={kv:<3} ({dt:.1f}s)  {url}")


if __name__ == "__main__":
    main()
