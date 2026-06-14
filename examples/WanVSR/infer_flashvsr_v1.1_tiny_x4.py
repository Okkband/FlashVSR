#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FlashVSR Tiny — 4× 训练路径实验脚本

流程（对齐官方 infer_flashvsr_v1.1_tiny.py 的 scale=4 逻辑）：
  1. 读入视频（典型 720p，如 720×1280）
  2. 每帧 bicubic 放大 4×，裁到 128 倍数 → 作为模型输入分辨率（≈ 原片 4×）
  3. TinyLong 推理，输出与模型同分辨率（4× 级）
  4. 再 resize 到短边 1080、长边等比

用法:
  conda activate flashvsr
  cd examples/WanVSR
  python infer_flashvsr_v1.1_tiny_x4.py --input ./inputs/xxx.mp4
  python infer_flashvsr_v1.1_tiny_x4.py --input /path/to/720p.mp4 --output ./results/x4_test.mp4

注意: 720p 竖屏模型分辨率约 2816×5120，显存需求很高，可能 OOM。
      可用环境变量 MODEL_MAX_SHORT=1152 限制模型短边（仍走 4× bicubic 进模型逻辑）。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import imageio
import numpy as np
import torch
from PIL import Image

_WANVSR_DIR = Path(__file__).resolve().parent


def _load_tiny_new():
    spec = importlib.util.spec_from_file_location(
        "tiny_new", _WANVSR_DIR / "infer_flashvsr_v1.1_tiny_new.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _round_to_mult(x: float, m: int = 128) -> int:
    return max(m, int(round(x / m)) * m)


def _even(n: int) -> int:
    return max(2, n - n % 2)


def compute_x4_model_dims(
    w0: int, h0: int, upscale: float = 4.0, multiple: int = 128,
    max_short: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """返回 (model_w, model_h, scaled_w, scaled_h)。model 为 4× 原片后 128 对齐。"""
    sW = int(round(w0 * upscale))
    sH = int(round(h0 * upscale))
    tW = (sW // multiple) * multiple or multiple
    tH = (sH // multiple) * multiple or multiple
    if tW == 0 or tH == 0:
        raise ValueError(f"4× scaled size too small: {sW}x{sH}")

    # 可选：限制模型短边，避免 720p→2816×5120 直接 OOM
    if max_short and max_short > 0:
        short, long = min(tW, tH), max(tW, tH)
        if short > max_short:
            r = max_short / short
            tW = _round_to_mult(tW * r, multiple)
            tH = _round_to_mult(tH * r, multiple)
            print(f"[warn] model dims capped by MODEL_MAX_SHORT={max_short} -> {tW}x{tH}")

    return tW, tH, sW, sH


def pick_output_1080(w0: int, h0: int, output_short: int = 1080) -> Tuple[int, int]:
    """最终输出：短边 output_short，长边等比。"""
    aspect = w0 / h0
    out_s = _even(output_short)
    if w0 <= h0:
        return out_s, _even(int(round(out_s / aspect)))
    return _even(int(round(out_s * aspect))), out_s


def upscale_then_center_crop(
    img: Image.Image, upscale: float, tW: int, tH: int,
) -> Image.Image:
    """原片 bicubic 放大 upscale 倍，再中心裁到 model 尺寸（官方 tiny 逻辑）。"""
    w0, h0 = img.size
    sW = int(round(w0 * upscale))
    sH = int(round(h0 * upscale))
    if tW > sW or tH > sH:
        raise ValueError(
            f"Target crop ({tW}x{tH}) exceeds scaled size ({sW}x{sH}).")
    up = img.resize((sW, sH), Image.BICUBIC)
    l = (sW - tW) // 2
    t = (sH - tH) // 2
    return up.crop((l, t, l + tW, t + tH))


def prepare_input_tensor_x4(
    path: str,
    *,
    upscale: float = 4.0,
    output_short: int = 1080,
    max_model_short: Optional[int] = None,
    dtype=torch.bfloat16,
    device: str = "cpu",
):
    tiny = _load_tiny_new()
    is_video = tiny.is_video
    largest_8n1_leq = tiny.largest_8n1_leq
    pil_to_tensor = tiny.pil_to_tensor_neg1_1

    def _read_video_frames(rdr, indices):
        frames = []
        for i in indices:
            img = Image.fromarray(rdr.get_data(i)).convert("RGB")
            frames.append(img)
        return frames

    if is_video(path):
        rdr = imageio.get_reader(path)
        first = Image.fromarray(rdr.get_data(0)).convert("RGB")
        orig_w, orig_h = first.size
        model_w, model_h, sW, sH = compute_x4_model_dims(
            orig_w, orig_h, upscale=upscale, max_short=max_model_short)
        out_w, out_h = pick_output_1080(orig_w, orig_h, output_short)

        meta = {}
        try:
            meta = rdr.get_meta_data()
        except Exception:
            pass
        fps_val = meta.get("fps", 30)
        fps = int(round(fps_val)) if isinstance(fps_val, (int, float)) else 30

        def count_frames(r):
            try:
                nf = meta.get("nframes")
                if isinstance(nf, int) and nf > 0:
                    return nf
            except Exception:
                pass
            try:
                return r.count_frames()
            except Exception:
                n = 0
                try:
                    while True:
                        r.get_data(n)
                        n += 1
                except Exception:
                    return n

        total = count_frames(rdr)
        if total <= 0:
            rdr.close()
            raise RuntimeError(f"Cannot read frames from {path}")

        orient = "landscape" if orig_w >= orig_h else "portrait"
        print(f"[{os.path.basename(path)}] Original: {orig_w}x{orig_h} ({orient}) | Frames: {total} | FPS: {fps}")
        print(
            f"[{os.path.basename(path)}] 4× bicubic: {sW}x{sH} -> model: {model_w}x{model_h} "
            f"-> final out: {out_w}x{out_h} (short={output_short})"
        )

        idx = list(range(total)) + [total - 1] * 4
        F = largest_8n1_leq(len(idx))
        if F == 0:
            rdr.close()
            raise RuntimeError("Not enough frames after padding")
        idx = idx[:F]
        print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F - 4}")

        tensors = []
        try:
            for i in idx:
                img = Image.fromarray(rdr.get_data(i)).convert("RGB")
                img_out = upscale_then_center_crop(img, upscale, model_w, model_h)
                tensors.append(pil_to_tensor(img_out, dtype, device))
        finally:
            try:
                rdr.close()
            except Exception:
                pass

        vid = torch.stack(tensors, 0).permute(1, 0, 2, 3).unsqueeze(0)
        return vid, model_h, model_w, F, fps, out_w, out_h

    raise ValueError(f"Unsupported input (video only): {path}")


def run_job_x4(
    input_path: str,
    output_path: str,
    *,
    upscale: float = 4.0,
    output_short: int = 1080,
    max_model_short: Optional[int] = None,
    seed: int = 0,
    sparse_ratio: float = 2.0,
    kv_ratio: float = 6.0,
    noise_corr: float = 0.8,
    flow_strength: float = 0.0,
    pipe=None,
) -> str:
    tiny = _load_tiny_new()
    pipe = pipe or tiny.get_pipeline()

    max_short = max_model_short
    if max_short is None and os.environ.get("MODEL_MAX_SHORT"):
        max_short = int(os.environ["MODEL_MAX_SHORT"])

    torch.cuda.empty_cache()
    LQ, th, tw, F, fps, out_w, out_h = prepare_input_tensor_x4(
        input_path,
        upscale=upscale,
        output_short=output_short,
        max_model_short=max_short,
        device="cpu",
    )
    topk = sparse_ratio * 768 * 1280 / (th * tw)

    torch.cuda.synchronize()
    t0 = time.time()
    out = pipe(
        prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=seed,
        LQ_video=LQ, num_frames=F, height=th, width=tw,
        is_full_block=False, if_buffer=True,
        topk_ratio=topk,
        kv_ratio=kv_ratio,
        local_range=tiny.LOCAL_RANGE,
        color_fix=True,
        color_fix_method=tiny.COLOR_FIX_METHOD,
        noise_corr=noise_corr,
    )
    torch.cuda.synchronize()
    infer_s = time.time() - t0
    del LQ
    torch.cuda.empty_cache()

    frames = tiny.tensor2video(out)
    print(f"[model] raw output: {frames[0].size[0]}x{frames[0].size[1]}")
    frames = tiny.resize_frames_to_output(frames, out_w, out_h)
    frames = tiny.sharpen_frames(frames)
    if flow_strength and flow_strength > 0:
        wanvsr = str(_WANVSR_DIR)
        if wanvsr not in sys.path:
            sys.path.insert(0, wanvsr)
        from app.flow_stabilize import stabilize_pil_frames
        frames = stabilize_pil_frames(frames, strength=flow_strength)

    name = os.path.basename(input_path)
    print(
        f"[{name}] Final: {out_w}x{out_h} | infer={infer_s:.1f}s | "
        f"kv={kv_ratio} noise_corr={noise_corr} flow={flow_strength}"
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tiny.write_output(frames, output_path, src_path=input_path, fallback_fps=fps)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="FlashVSR Tiny 4× path → short side 1080")
    parser.add_argument("--input", "-i", required=True, help="输入视频路径")
    parser.add_argument("--output", "-o", default="", help="输出 mp4（默认 ./results/x4_<name>.mp4）")
    parser.add_argument("--upscale", type=float, default=4.0, help="进模型前 bicubic 放大倍数（默认 4）")
    parser.add_argument("--output-short", type=int, default=1080, help="最终输出短边像素")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kv-ratio", type=float, default=6.0)
    parser.add_argument("--noise-corr", type=float, default=0.8)
    parser.add_argument("--flow-strength", type=float, default=0.0, help="光流平滑，0=关")
    parser.add_argument(
        "--max-model-short", type=int, default=None,
        help="限制模型短边（防 OOM）；也可用环境变量 MODEL_MAX_SHORT",
    )
    args = parser.parse_args()

    os.chdir(_WANVSR_DIR)
    inp = args.input
    if not args.output:
        stem = Path(inp).stem
        out = _WANVSR_DIR / "results" / f"FlashVSR_Tiny_x4_{stem}.mp4"
    else:
        out = Path(args.output)

    tiny = _load_tiny_new()
    pipe = tiny.get_pipeline()
    t0 = time.time()
    run_job_x4(
        inp, str(out),
        upscale=args.upscale,
        output_short=args.output_short,
        max_model_short=args.max_model_short,
        seed=args.seed,
        kv_ratio=args.kv_ratio,
        noise_corr=args.noise_corr,
        flow_strength=args.flow_strength,
        pipe=pipe,
    )
    print(f"Done in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
