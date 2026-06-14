#!/usr/bin/env python3
"""光流引导时域平滑：压制 VSR 输出的逐帧"重猜"抖动（眼睛/小结构）。

原理：用 DIS 光流把前后帧对齐(warp)到当前帧，仅在 warp 误差小（对齐可信、
基本静止）的像素上做加权平均；运动大/遮挡区域权重自动趋零，不会拖影。

用法: flow_stabilize.py <input.mp4> <output.mp4> [strength=0.8] [src_for_audio]
"""
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import imageio
import numpy as np
from PIL import Image

WANVSR = Path("/mnt/nas/AIGC/project/FlashVSR/examples/WanVSR")
sys.path.insert(0, str(WANVSR))


def load_tiny():
    spec = importlib.util.spec_from_file_location(
        "tiny_new", WANVSR / "infer_flashvsr_v1.1_tiny_new.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_frames(path: str):
    rdr = imageio.get_reader(path)
    frames = [f[..., :3].copy() for f in rdr]
    rdr.close()
    return frames  # list of HxWx3 uint8 (RGB)


def warp_to(cur_color, cur_gray, nb_color, nb_gray, dis, grid):
    """把邻帧 warp 到当前帧；返回 (warped_float32, conf)。光流在半分辨率算，省时。"""
    h, w = cur_gray.shape
    small = (w // 2, h // 2)
    flow = dis.calc(cv2.resize(cur_gray, small), cv2.resize(nb_gray, small), None)
    flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
    map_xy = grid + flow
    warped = cv2.remap(nb_color, map_xy[..., 0], map_xy[..., 1],
                       interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    # 对齐置信度：warp 误差越小越可信（高斯衰减，sigma≈10/255）
    err = np.abs(warped - cur_color.astype(np.float32)).mean(axis=2)
    conf = np.exp(-(err / 10.0) ** 2).astype(np.float32)
    # 轻微腐蚀，去掉误差图上的孤立高置信点（遮挡边缘）
    conf = cv2.erode(conf, np.ones((3, 3), np.float32))
    return warped, conf


def stabilize(frames, strength=0.8):
    """3 帧时域窗：out = (cur + s*conf_p*warp(prev) + s*conf_n*warp(next)) / 归一化"""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    n = len(frames)
    h, w = frames[0].shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    grid = np.stack([gx, gy], axis=-1)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]

    out = []
    t0 = time.time()
    for t in range(n):
        cur = frames[t].astype(np.float32)
        acc = cur.copy()
        wsum = np.ones((h, w, 1), np.float32)
        for nb in (t - 1, t + 1):
            if nb < 0 or nb >= n:
                continue
            warped, conf = warp_to(frames[t], grays[t], frames[nb], grays[nb], dis, grid)
            wmap = (strength * conf)[..., None]
            acc += warped * wmap
            wsum += wmap
        out.append(np.clip(acc / wsum, 0, 255).astype(np.uint8))
        if t % 20 == 0:
            print(f"  frame {t}/{n} ({time.time()-t0:.1f}s)")
    print(f"Stabilized {n} frames in {time.time()-t0:.1f}s")
    return out


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    strength = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
    src_audio = sys.argv[4] if len(sys.argv) > 4 else inp

    frames = read_frames(inp)
    print(f"Loaded {len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]}")
    out = stabilize(frames, strength=strength)
    pil_frames = [Image.fromarray(f) for f in out]

    tiny = load_tiny()
    tiny.write_output(pil_frames, outp, src_path=src_audio, fallback_fps=24)
    print(f"Saved -> {outp}")


if __name__ == "__main__":
    main()
