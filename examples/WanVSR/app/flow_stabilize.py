"""光流引导时域平滑：压制 VSR 输出的逐帧抖动（眼睛/小结构等）。"""

from __future__ import annotations

import time
from typing import List

import cv2
import numpy as np
from PIL import Image


def _pil_to_rgb_uint8(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))


def _warp_to(cur_color, cur_gray, nb_color, nb_gray, dis, grid):
    h, w = cur_gray.shape
    small = (w // 2, h // 2)
    flow = dis.calc(cv2.resize(cur_gray, small), cv2.resize(nb_gray, small), None)
    flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
    map_xy = grid + flow
    warped = cv2.remap(
        nb_color, map_xy[..., 0], map_xy[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    err = np.abs(warped - cur_color.astype(np.float32)).mean(axis=2)
    conf = np.exp(-(err / 10.0) ** 2).astype(np.float32)
    conf = cv2.erode(conf, np.ones((3, 3), np.float32))
    return warped, conf


def stabilize_pil_frames(frames: List[Image.Image], strength: float = 0.8) -> List[Image.Image]:
    """对 PIL 帧序列做 3 帧光流引导时域平滑。strength<=0 时原样返回。"""
    if strength <= 0 or len(frames) < 2:
        return frames

    rgb = [_pil_to_rgb_uint8(f) for f in frames]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    n = len(rgb)
    h, w = rgb[0].shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    grid = np.stack([gx, gy], axis=-1)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]

    out_rgb = []
    t0 = time.time()
    for t in range(n):
        cur = rgb[t].astype(np.float32)
        acc = cur.copy()
        wsum = np.ones((h, w, 1), np.float32)
        for nb in (t - 1, t + 1):
            if nb < 0 or nb >= n:
                continue
            warped, conf = _warp_to(rgb[t], grays[t], rgb[nb], grays[nb], dis, grid)
            wmap = (strength * conf)[..., None]
            acc += warped * wmap
            wsum += wmap
        out_rgb.append(np.clip(acc / wsum, 0, 255).astype(np.uint8))
        if t % 20 == 0:
            print(f"  flow stabilize {t}/{n} ({time.time()-t0:.1f}s)")
    print(f"[flow] stabilized {n} frames in {time.time()-t0:.1f}s (strength={strength})")
    return [Image.fromarray(f) for f in out_rgb]
