#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, time, subprocess, shutil, threading
from fractions import Fraction
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image, ImageFilter
import imageio
import av
from tqdm import tqdm
import torch
from einops import rearrange

from diffsynth import ModelManager, FlashVSRFullPipeline
from utils.utils import Causal_LQ4x_Proj


# 模型短边（9×128=1152）；模型要求宽高均为 128 倍数，长边按原始比例等比并对齐到 128
MODEL_SHORT = 1152
# 输出短边 1080，长边等比
OUTPUT_SHORT = 1080


def _round_to_mult(x: float, m: int = 128) -> int:
    return max(m, int(round(x / m)) * m)


def pick_dims(w0: int, h0: int):
    """保持原始长宽比：短边固定、长边等比放大。

    模型短边 = MODEL_SHORT，长边按原始比例等比（对齐到 128）；
    输出短边 = OUTPUT_SHORT，长边按模型比例等比（≈原始比例）。
    返回 (model_w, model_h, out_w, out_h)。
    """
    short, long = min(w0, h0), max(w0, h0)
    model_long = _round_to_mult(MODEL_SHORT * long / short, 128)
    out_long = int(round(OUTPUT_SHORT * model_long / MODEL_SHORT))
    out_long -= out_long % 2  # 偶数，编码更稳
    if w0 <= h0:   # 竖屏：短边是宽
        return MODEL_SHORT, model_long, OUTPUT_SHORT, out_long
    else:          # 横屏：短边是高
        return model_long, MODEL_SHORT, out_long, OUTPUT_SHORT


def tensor2video(frames):
    frames = rearrange(frames, "C T H W -> T H W C")
    frames = ((frames.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
    frames = [Image.fromarray(frame) for frame in frames]
    return frames

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'([0-9]+)', os.path.basename(name))]

def list_images_natural(folder: str):
    exts = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    fs = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(exts)]
    fs.sort(key=natural_key)
    return fs

def largest_8n1_leq(n):  # 8n+1
    return 0 if n < 1 else ((n - 1)//8)*8 + 1

def is_video(path):
    return os.path.isfile(path) and path.lower().endswith(('.mp4','.mov','.avi','.mkv'))

def pil_to_tensor_neg1_1(img: Image.Image, dtype=torch.bfloat16, device='cuda'):
    arr = np.array(img, dtype=np.uint8, copy=True)
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)  # HWC
    t = t.permute(2, 0, 1) / 255.0 * 2.0 - 1.0                        # CHW in [-1,1]
    return t.to(dtype)

def save_video(frames, save_path, fps=30, quality=5):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    w = imageio.get_writer(save_path, fps=fps, quality=quality, macro_block_size=1)
    for f in tqdm(frames, desc=f"Saving {os.path.basename(save_path)}"):
        w.append_data(np.array(f))
    w.close()


def probe_source_timing(src_path):
    """读取源视频的逐帧显示时间戳(秒)、平均帧率、是否 VFR、是否有音频。"""
    times, avg, has_audio = [], None, False
    with av.open(src_path) as c:
        v = c.streams.video[0]
        tb = v.time_base
        avg = v.average_rate
        has_audio = len(c.streams.audio) > 0
        for packet in c.demux(v):
            if packet.pts is not None:
                times.append(float(packet.pts * tb))
    times.sort()
    if times:
        t0 = times[0]
        times = [t - t0 for t in times]
    is_vfr = False
    if len(times) > 2:
        deltas = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        is_vfr = (max(deltas) - min(deltas)) > 1e-3
    return times, avg, is_vfr, has_audio


def write_output(frames, out_path, src_path=None, fallback_fps=30, crf=20):
    """用 PyAV 按源逐帧时间戳写视频（自动 CFR/VFR），再用 ffmpeg 把原音频 copy 进去。"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = len(frames)

    times, avg, is_vfr, has_audio = [], None, False, False
    if src_path and is_video(src_path) and os.path.exists(src_path):
        try:
            times, avg, is_vfr, has_audio = probe_source_timing(src_path)
        except Exception as e:
            print(f"[warn] probe timing failed on {src_path}: {e}")

    rate = avg if (avg and float(avg) > 0) else Fraction(fallback_fps, 1)
    if len(times) >= n:
        use_t = times[:n]
    else:
        step = 1.0 / float(rate)
        if times:
            use_t = times + [times[-1] + step * (i + 1) for i in range(n - len(times))]
        else:
            use_t = [i * step for i in range(n)]

    out_tb = Fraction(1, 90000)
    tmp = out_path + ".video.mp4"
    container = av.open(tmp, mode='w')
    w0, h0 = frames[0].size
    vs = container.add_stream('libx264')
    vs.width, vs.height = w0, h0
    vs.pix_fmt = 'yuv420p'
    vs.codec_context.time_base = out_tb
    vs.time_base = out_tb
    try:
        vs.codec_context.framerate = rate
    except Exception:
        pass
    vs.options = {'crf': str(crf), 'bf': '0'}
    last_pts = -1
    for i, img in enumerate(tqdm(frames, desc=f"Encoding {os.path.basename(out_path)}")):
        vf = av.VideoFrame.from_image(img if img.mode == 'RGB' else img.convert('RGB'))
        pts = int(round(use_t[i] / float(out_tb)))
        if pts <= last_pts:
            pts = last_pts + 1
        last_pts = pts
        vf.pts = pts
        vf.time_base = out_tb
        for pkt in vs.encode(vf):
            container.mux(pkt)
    for pkt in vs.encode():
        container.mux(pkt)
    container.close()

    if has_audio:
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-i', src_path,
               '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy',
               '-c:a', 'aac', '-b:a', '192k', '-shortest', out_path]
        r = subprocess.run(cmd)
        if r.returncode == 0:
            os.remove(tmp)
        else:
            print(f"[warn] audio mux failed (ffmpeg rc={r.returncode}), keep silent video")
            shutil.move(tmp, out_path)
    else:
        shutil.move(tmp, out_path)
    return is_vfr, has_audio, (float(rate))

def center_crop_to_ratio(img: Image.Image, ratio_w_over_h: float) -> Image.Image:
    """按目标长宽比中心裁剪，不缩放、不变形。"""
    w, h = img.size
    src = w / h
    if src > ratio_w_over_h:        # 太宽 -> 裁宽
        cw = max(1, round(h * ratio_w_over_h)); ch = h
    else:                            # 太高 -> 裁高
        cw = w; ch = max(1, round(w / ratio_w_over_h))
    left = (w - cw) // 2
    top = (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def prepare_frame(img: Image.Image, model_w: int, model_h: int, scale: float) -> Image.Image:
    """裁到模型长宽比 -> （可选）生成 LQ -> bicubic 放大到模型分辨率。

    模型输入维度固定为 model_w×model_h，且训练分布是“低清经 bicubic 放大”的图像，
    所以「放大到模型分辨率」这一步必须保留。真正可省的是中间的「人为降采样」。

    - scale<=0（原生模式，默认）：不做任何人为降采样，原生帧直接 bicubic 放大到
      模型分辨率，保留全部真实细节，时域最稳。
    - scale>0：把帧降到 model/scale 再放大。当目标基准低于原生分辨率时，自动回退为
      原生直送（避免把已经不高的源“自残”）。
    """
    img = center_crop_to_ratio(img, model_w / model_h)
    native_w, native_h = img.size

    if scale is None or scale <= 0:
        return img.resize((model_w, model_h), Image.BICUBIC)

    base_w = max(1, round(model_w / scale))
    base_h = max(1, round(model_h / scale))
    if base_w >= native_w or base_h >= native_h:
        return img.resize((model_w, model_h), Image.BICUBIC)
    lq = img.resize((base_w, base_h), Image.BICUBIC)         # 模拟低清
    return lq.resize((model_w, model_h), Image.BICUBIC)      # bicubic 放大到模型分辨率


def describe_lq(model_w: int, model_h: int, scale: float,
                orig_w: int = None, orig_h: int = None) -> str:
    """描述实际喂给模型的低清基准（与 prepare_frame 的逻辑一致），仅用于日志。"""
    if orig_w is not None and orig_h is not None:
        ratio = model_w / model_h
        if orig_w / orig_h > ratio:
            ncw, nch = round(orig_h * ratio), orig_h
        else:
            ncw, nch = orig_w, round(orig_w / ratio)
    else:
        ncw = nch = None

    if scale is None or scale <= 0:
        return f"native {ncw}x{nch} (no downscale)" if ncw else "native (no downscale)"
    base_w = max(1, round(model_w / scale))
    base_h = max(1, round(model_h / scale))
    if ncw and (base_w >= ncw or base_h >= nch):
        return f"native {ncw}x{nch} (scale x{scale:.2f} would up-scale, kept native)"
    return f"{base_w}x{base_h} (downscale x{scale:.2f})"


def resize_frames_to_output(frames, out_w: int, out_h: int):
    """模型输出降采样到目标分辨率：同比例、无黑边。BICUBIC 比 LANCZOS 更平滑，减少织物纹理跳变。"""
    return [f.resize((out_w, out_h), Image.BICUBIC) for f in frames]


# 后处理锐化（USM）。逐帧锐化会导致衣物/首饰边缘闪烁，默认关闭
SHARPEN_PERCENT = 0
SHARPEN_RADIUS = 2.0
SHARPEN_THRESHOLD = 2

LOCAL_RANGE = 11
COLOR_FIX_METHOD = 'wavelet'


def sharpen_frames(frames, percent: int = SHARPEN_PERCENT,
                   radius: float = SHARPEN_RADIUS, threshold: int = SHARPEN_THRESHOLD):
    """在最终分辨率上做 USM 锐化，增强边缘清晰度。"""
    if percent <= 0:
        return frames
    flt = ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)
    return [f.filter(flt) for f in frames]


def prepare_input_tensor(path: str, scale: float = 4.0, dtype=torch.bfloat16, device='cuda'):
    # 注意：Full pipeline 的 LQ 切片不做 .to(device)，因此 LQ 张量需放在 GPU 上
    if os.path.isdir(path):
        paths0 = list_images_natural(path)
        if not paths0:
            raise FileNotFoundError(f"No images in {path}")

        with Image.open(paths0[0]) as _img0:
            orig_w, orig_h = _img0.size
        model_w, model_h, out_w, out_h = pick_dims(orig_w, orig_h)
        N0 = len(paths0)
        orient = "landscape" if orig_w >= orig_h else "portrait"
        print(f"[{os.path.basename(path)}] Original: {orig_w}x{orig_h} ({orient}) | Frames: {N0}")
        print(f"[{os.path.basename(path)}] LQ: {describe_lq(model_w, model_h, scale, orig_w, orig_h)} -> model: {model_w}x{model_h} -> out: {out_w}x{out_h}")

        paths = paths0 + [paths0[-1]] * 4
        F = largest_8n1_leq(len(paths))
        if F == 0:
            raise RuntimeError(f"Not enough frames after padding in {path}. Got {len(paths)}.")
        paths = paths[:F]
        print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F-4}")

        frames = []
        for p in paths:
            with Image.open(p).convert('RGB') as img:
                img_out = prepare_frame(img, model_w, model_h, scale)
            frames.append(pil_to_tensor_neg1_1(img_out, dtype, device))
        vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)  # 1 C F H W
        fps = 30
        return vid, model_h, model_w, F, fps, out_w, out_h

    if is_video(path):
        rdr = imageio.get_reader(path)
        first = Image.fromarray(rdr.get_data(0)).convert('RGB')
        orig_w, orig_h = first.size
        model_w, model_h, out_w, out_h = pick_dims(orig_w, orig_h)

        meta = {}
        try: meta = rdr.get_meta_data()
        except Exception: pass
        fps_val = meta.get('fps', 30)
        fps = int(round(fps_val)) if isinstance(fps_val, (int, float)) else 30

        def count_frames(r):
            try:
                nf = meta.get('nframes', None)
                if isinstance(nf,int) and nf>0: return nf
            except Exception: pass
            try: return r.count_frames()
            except Exception:
                n=0
                try:
                    while True: r.get_data(n); n+=1
                except Exception:
                    return n

        total = count_frames(rdr)
        if total <= 0:
            rdr.close()
            raise RuntimeError(f"Cannot read frames from {path}")

        orient = "landscape" if orig_w >= orig_h else "portrait"
        print(f"[{os.path.basename(path)}] Original: {orig_w}x{orig_h} ({orient}) | Frames: {total} | FPS: {fps}")
        print(f"[{os.path.basename(path)}] LQ: {describe_lq(model_w, model_h, scale, orig_w, orig_h)} -> model: {model_w}x{model_h} -> out: {out_w}x{out_h}")

        idx = list(range(total)) + [total-1]*4
        F = largest_8n1_leq(len(idx))
        if F == 0:
            rdr.close()
            raise RuntimeError(f"Not enough frames after padding in {path}. Got {len(idx)}.")
        idx = idx[:F]
        print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F-4}")

        frames = []
        try:
            for i in idx:
                img = Image.fromarray(rdr.get_data(i)).convert('RGB')
                img_out = prepare_frame(img, model_w, model_h, scale)
                frames.append(pil_to_tensor_neg1_1(img_out, dtype, device))
        finally:
            try: rdr.close()
            except Exception: pass

        vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)  # 1 C F H W
        return vid, model_h, model_w, F, fps, out_w, out_h

    raise ValueError(f"Unsupported input: {path}")

_WANVSR_DIR = Path(__file__).resolve().parent
_PIPELINE = None
_PIPELINE_LOCK = threading.Lock()


def init_pipeline():
    cwd = os.getcwd()
    os.chdir(_WANVSR_DIR)
    try:
        return _init_pipeline_impl()
    finally:
        os.chdir(cwd)


def _init_pipeline_impl():
    print(torch.cuda.current_device(), torch.cuda.get_device_name(torch.cuda.current_device()))
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    mm.load_models([
        "./FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors",
        "./FlashVSR-v1.1/Wan2.1_VAE.pth",
    ])
    pipe = FlashVSRFullPipeline.from_model_manager(mm, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
    LQ_proj_in_path = "./FlashVSR-v1.1/LQ_proj_in.ckpt"
    if os.path.exists(LQ_proj_in_path):
        pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load(LQ_proj_in_path, map_location="cpu"), strict=True)
    pipe.denoising_model().LQ_proj_in.to('cuda')

    # Full 用真实 Wan2.1 VAE 解码（不需要 encoder）
    pipe.vae.model.encoder = None
    pipe.vae.model.conv1 = None
    pipe.to('cuda'); pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv(); pipe.load_models_to_device(["dit","vae"])
    return pipe


def get_pipeline():
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            _PIPELINE = init_pipeline()
        return _PIPELINE


def run_job(
    input_path: str,
    output_path: str,
    *,
    seed: int = 0,
    scale: float = 0.0,  # 0=原生模式：不人为降采样，原生帧直送（时域更稳）；>0 才模拟低清
    sparse_ratio: float = 2.0,
    local_range: int = LOCAL_RANGE,
    kv_ratio: float = 3.0,
    color_fix_method: str = COLOR_FIX_METHOD,
    dtype=torch.bfloat16,
    device: str = 'cuda',
    pipe=None,
) -> str:
    pipe = pipe or get_pipeline()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    LQ, th, tw, F, fps, out_w, out_h = prepare_input_tensor(
        input_path, scale=scale, dtype=dtype, device=device)
    topk = sparse_ratio * 768 * 1280 / (th * tw)

    torch.cuda.synchronize()
    t0 = time.time()
    out = pipe(
        prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=seed,
        tiled=True,
        LQ_video=LQ, num_frames=F, height=th, width=tw, is_full_block=False, if_buffer=True,
        topk_ratio=topk,
        kv_ratio=kv_ratio,
        local_range=local_range,
        color_fix=True,
        color_fix_method=color_fix_method,
    )
    torch.cuda.synchronize()
    infer_s = time.time() - t0
    del LQ
    torch.cuda.empty_cache()

    out = tensor2video(out)
    out = resize_frames_to_output(out, out_w, out_h)
    out = sharpen_frames(out)
    n_out = len(out)
    name = os.path.basename(input_path)
    print(f"[{name}] Output: {out_w}x{out_h} | infer={infer_s:.1f}s | {n_out/infer_s:.2f} fps")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    write_output(out, output_path, src_path=input_path, fallback_fps=fps)
    return output_path


def main():
    RESULT_ROOT = "./results"
    os.makedirs(RESULT_ROOT, exist_ok=True)
    inputs = [
        "./inputs/20260609-112527.mp4",   # 992x1728  竖
        "./inputs/20260609-135906.mp4",   # 1728x992  横
        "./inputs/20260609-135913.mp4",   # 1920x1080 横
    ]
    # scale：0=原生模式（不人为降采样，原生帧直送模型分辨率，时域最稳，推荐）；>0 才模拟低清
    seed, scale, dtype, device = 0, 0.0, torch.bfloat16, 'cuda'
    sparse_ratio = 2.0
    pipe = init_pipeline()

    timings = []
    for p in inputs:
        torch.cuda.empty_cache(); torch.cuda.ipc_collect()
        name = os.path.basename(p.rstrip('/'))
        if name.startswith('.'):
            continue
        try:
            LQ, th, tw, F, fps, out_w, out_h = prepare_input_tensor(p, scale=scale, dtype=dtype, device=device)
        except Exception as e:
            print(f"[Error] {name}: {e}"); continue

        topk = sparse_ratio * 768 * 1280 / (th * tw)
        print(f"[{name}] topk_ratio={topk:.3f} (from sparse_ratio={sparse_ratio})")

        torch.cuda.synchronize(); t0 = time.time()
        video = pipe(
            prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=seed,
            tiled=True,  # 真实 VAE 解码：分块解码以降低显存（高分辨率/多帧时必要）
            LQ_video=LQ, num_frames=F, height=th, width=tw, is_full_block=False, if_buffer=True,
            topk_ratio=topk,
            kv_ratio=3.0,
            local_range=LOCAL_RANGE,
            color_fix=True,
            color_fix_method=COLOR_FIX_METHOD,
        )
        torch.cuda.synchronize(); infer_s = time.time() - t0
        del LQ
        torch.cuda.empty_cache()

        video = tensor2video(video)
        video = resize_frames_to_output(video, out_w, out_h)
        video = sharpen_frames(video)
        n_out = len(video)
        print(f"[{name}] Output: {out_w}x{out_h} | infer={infer_s:.1f}s | {n_out/infer_s:.2f} fps")
        timings.append((name, F-4, f"{out_w}x{out_h}", infer_s, n_out / infer_s))
        save_path = os.path.join(
            RESULT_ROOT,
            f"FlashVSR_v1.1_Full_{out_w}x{out_h}_{name.split('.')[0]}_seed{seed}.mp4")
        is_vfr, has_audio, real_fps = write_output(video, save_path, src_path=p, fallback_fps=fps)
        print(f"[{name}] saved -> {os.path.basename(save_path)} "
              f"(fps={real_fps:.3f}, vfr={is_vfr}, audio={has_audio}, "
              f"lr={LOCAL_RANGE}, color={COLOR_FIX_METHOD})")

    print("\n===== Full speed summary =====")
    for name, nf, res, s, fps_ in timings:
        print(f"  {name:28s} frames={nf:4d} out={res:9s} infer={s:7.1f}s  {fps_:5.2f} fps")
    print("Done.")

if __name__ == "__main__":
    main()
