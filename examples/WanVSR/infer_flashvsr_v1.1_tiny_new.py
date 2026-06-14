#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, sys, time, subprocess, shutil, threading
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

from diffsynth import ModelManager, FlashVSRTinyLongPipeline
from utils.utils import Causal_LQ4x_Proj
from utils.TCDecoder import build_tcdecoder


# 模型短边（9×128=1152）；模型要求宽高均为 128 倍数，长边按原始比例等比并对齐到 128
MODEL_SHORT = 1152
# 输出短边 1080，长边等比
OUTPUT_SHORT = 1080


def _round_to_mult(x: float, m: int = 128) -> int:
    return max(m, int(round(x / m)) * m)


def _even(n: int) -> int:
    return max(2, n - n % 2)


def pick_dims(w0: int, h0: int, output_height: Optional[int] = None):
    """保持原始长宽比，返回 (model_w, model_h, out_w, out_h)。

    - output_height 为 None：输出短边 = OUTPUT_SHORT（默认 1080p 逻辑）
    - output_height 有值：输出视频高度 = output_height（宽按比例，偶数对齐）
    """
    short, long = min(w0, h0), max(w0, h0)
    aspect = w0 / h0
    model_long = _round_to_mult(MODEL_SHORT * long / short, 128)

    if output_height is not None and output_height > 0:
        out_h = _even(int(output_height))
        out_w = _even(int(round(out_h * aspect)))
    else:
        out_long = _even(int(round(OUTPUT_SHORT * model_long / MODEL_SHORT)))
        if w0 <= h0:
            return MODEL_SHORT, model_long, OUTPUT_SHORT, out_long
        return model_long, MODEL_SHORT, out_long, OUTPUT_SHORT

    if w0 <= h0:
        return MODEL_SHORT, model_long, out_w, out_h
    return model_long, MODEL_SHORT, out_w, out_h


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

def pil_to_tensor_neg1_1(img: Image.Image, dtype=torch.bfloat16, device='cpu'):
    arr = np.array(img, dtype=np.uint8, copy=True)
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)  # HWC
    t = t.permute(2, 0, 1) / 255.0 * 2.0 - 1.0                        # CHW in [-1,1]
    return t.to(dtype)

def save_video(frames, save_path, fps=30, quality=5):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # macro_block_size=1：保持严格目标分辨率，不被编码器自动 pad
    w = imageio.get_writer(save_path, fps=fps, quality=quality, macro_block_size=1)
    for f in tqdm(frames, desc=f"Saving {os.path.basename(save_path)}"):
        w.append_data(np.array(f))
    w.close()


def probe_source_timing(src_path):
    """读取源视频的逐帧显示时间戳(秒)、平均帧率、是否 VFR、是否有音频。

    用 decode 逐帧解码（比 demux packet 更准确，与 imageio 读帧一一对应）。
    """
    times, avg, has_audio = [], None, False
    with av.open(src_path) as c:
        v = c.streams.video[0]
        tb = v.time_base
        avg = v.average_rate
        has_audio = len(c.streams.audio) > 0
        for frame in c.decode(v):
            if frame.pts is not None:
                times.append(float(frame.pts * tb))
    if times:
        t0 = times[0]
        times = [t - t0 for t in times]
    is_vfr = False
    if len(times) > 2:
        deltas = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        is_vfr = (max(deltas) - min(deltas)) > 1e-3
    return times, avg, is_vfr, has_audio


def probe_audio_duration(src_path):
    """源片音频时长（秒）。"""
    try:
        out = subprocess.check_output(
            ['ffprobe', '-v', 'error', '-select_streams', 'a:0',
             '-show_entries', 'stream=duration', '-of', 'default=noprint_wrappers=1:nokey=1', src_path],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return float(out)
    except Exception:
        pass
    return None


def write_output(frames, out_path, src_path=None, fallback_fps=30, crf=20):
    """编码输出视频并 mux 源片音频。

    推理阶段用 imageio 按恒定 fps 逐帧解码，因此时间轴必须用同一套 CFR（不能用 av 的 VFR PTS，
    否则画面会被拉长、表现为慢放且与音频对不上）。
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = len(frames)

    times, avg, is_vfr, has_audio = [], None, False, False
    if src_path and is_video(src_path) and os.path.exists(src_path):
        try:
            times, avg, is_vfr, has_audio = probe_source_timing(src_path)
        except Exception as e:
            print(f"[warn] probe timing failed on {src_path}: {e}")

    if avg is not None and float(avg) > 0:
        rate = avg if isinstance(avg, Fraction) else Fraction(avg).limit_denominator(10000)
    else:
        rate = Fraction(fallback_fps, 1)

    # FlashVSR 流式推理会比源片少若干帧（典型 F-4）。用最后一帧补齐到源片帧数，
    # 并沿用源片对应时间戳，避免片尾被截断、总时长变短（表现为慢动作/对不上）。
    src_n = len(times)
    if src_n > n:
        pad = src_n - n
        last = frames[-1]
        frames = frames + [last] * pad
        n = len(frames)
        print(f"[encode] pad {pad} tail frame(s): {n - pad} -> {n} (source {src_n})")

    # 与 imageio 解码一致：CFR 时间轴；有音频时线性铺满音频时长，保证口型同步
    fps_enc = float(fallback_fps) if fallback_fps and float(fallback_fps) > 0 else float(rate)
    audio_dur = probe_audio_duration(src_path) if has_audio and src_path else None
    if n > 1:
        if audio_dur and audio_dur > 0:
            use_t = [i * audio_dur / (n - 1) for i in range(n)]
        else:
            use_t = [i / fps_enc for i in range(n)]
    else:
        use_t = [0.0]

    out_tb = Fraction(1, 90000)  # 高精度时基，足以无损表达 CFR/VFR 时间戳
    tmp = out_path + ".video.mp4"
    container = av.open(tmp, mode='w')
    w0, h0 = frames[0].size
    vs = container.add_stream('libx264')
    vs.width, vs.height = w0, h0
    vs.pix_fmt = 'yuv420p'
    # 关键：codec 时基设为细粒度 1/90000，避免按 rate 粗时基 rescale 导致相邻时间戳塌缩
    vs.codec_context.time_base = out_tb
    vs.time_base = out_tb
    try:
        vs.codec_context.framerate = rate  # 仅作元数据/码控提示
    except Exception:
        pass
    # bframes=0：编码顺序=显示顺序，DTS 严格递增，避免 VFR 不等间隔下的 muxer 报错
    vs.options = {'crf': str(crf), 'bf': '0'}
    last_pts = -1
    for i, img in enumerate(tqdm(frames, desc=f"Encoding {os.path.basename(out_path)}")):
        vf = av.VideoFrame.from_image(img if img.mode == 'RGB' else img.convert('RGB'))
        pts = int(round(use_t[i] / float(out_tb)))
        if pts <= last_pts:  # 保证严格递增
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
    - scale>0：把帧降到 model/scale 再放大（FlashVSR 训练设定）。但为避免把已经不高的
      源“自残”，当目标基准低于原生分辨率时，自动回退为原生直送（不降采样）。
    """
    img = center_crop_to_ratio(img, model_w / model_h)
    native_w, native_h = img.size  # 原生（裁切后）分辨率

    if scale is None or scale <= 0:
        return img.resize((model_w, model_h), Image.BICUBIC)

    base_w = max(1, round(model_w / scale))
    base_h = max(1, round(model_h / scale))
    # 保护：基准不得低于原生分辨率，否则就是“先降到比原片还低再放大”，纯丢细节
    if base_w >= native_w or base_h >= native_h:
        return img.resize((model_w, model_h), Image.BICUBIC)
    lq = img.resize((base_w, base_h), Image.BICUBIC)         # 模拟低清
    return lq.resize((model_w, model_h), Image.BICUBIC)      # bicubic 放大到模型分辨率


def describe_lq(model_w: int, model_h: int, scale: float,
                orig_w: int = None, orig_h: int = None) -> str:
    """描述实际喂给模型的低清基准（与 prepare_frame 的逻辑一致），仅用于日志。"""
    # 原生（裁切到模型比例后）的短边/长边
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

LOCAL_RANGE = 11  # 11 时域更稳；9 更锐但易跳变
COLOR_FIX_METHOD = 'wavelet'  # wavelet 只迁低频色调，比 adain 更稳、不易过饱和
# 流式推理冷启动：在片头拼接首帧副本作预热，推理后丢弃等量输出帧（KV/TCDecoder 先热身）
DEFAULT_WARMUP_FRAMES = 8


def _build_frame_indices(total: int, warmup_frames: int) -> tuple[list[int], int]:
    """构造送入模型的帧索引，并在片头插入预热帧（首帧重复）。"""
    idx = list(range(total)) + [total - 1] * 4
    drop_out = 0
    if warmup_frames > 0:
        idx = [0] * warmup_frames + idx
        drop_out = warmup_frames
    F = largest_8n1_leq(len(idx))
    if F == 0:
        raise RuntimeError(f"Not enough frames after padding. Got {len(idx)}.")
    idx = idx[:F]
    return idx, F, drop_out


def sharpen_frames(frames, percent: int = SHARPEN_PERCENT,
                   radius: float = SHARPEN_RADIUS, threshold: int = SHARPEN_THRESHOLD):
    """在最终分辨率上做 USM 锐化，增强边缘清晰度。"""
    if percent <= 0:
        return frames
    flt = ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)
    return [f.filter(flt) for f in frames]


def prepare_input_tensor(path: str, scale: float = 4.0, dtype=torch.bfloat16, device='cpu',
                         output_height: Optional[int] = None,
                         warmup_frames: int = DEFAULT_WARMUP_FRAMES):
    if os.path.isdir(path):
        paths0 = list_images_natural(path)
        if not paths0:
            raise FileNotFoundError(f"No images in {path}")

        with Image.open(paths0[0]) as _img0:
            orig_w, orig_h = _img0.size
        model_w, model_h, out_w, out_h = pick_dims(orig_w, orig_h, output_height)
        N0 = len(paths0)
        orient = "landscape" if orig_w >= orig_h else "portrait"
        print(f"[{os.path.basename(path)}] Original: {orig_w}x{orig_h} ({orient}) | Frames: {N0}")
        print(f"[{os.path.basename(path)}] LQ: {describe_lq(model_w, model_h, scale, orig_w, orig_h)} -> model: {model_w}x{model_h} -> out: {out_w}x{out_h}")

        idx, F, drop_out = _build_frame_indices(N0, warmup_frames)
        paths = [paths0[i] for i in idx]
        if warmup_frames > 0:
            print(f"[{os.path.basename(path)}] Warmup: +{warmup_frames} head frame(s), drop {drop_out} output")
        print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F-4}")

        frames = []
        for p in paths:
            with Image.open(p).convert('RGB') as img:
                img_out = prepare_frame(img, model_w, model_h, scale)
            frames.append(pil_to_tensor_neg1_1(img_out, dtype, device))
        vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)  # 1 C F H W
        fps = 30
        return vid, model_h, model_w, F, fps, out_w, out_h, drop_out

    if is_video(path):
        # 用 PyAV 解码真实帧（按 PTS 排序）。imageio 对 r_frame_rate 与 avg_frame_rate
        # 不一致的容器（如 r=60、avg≈24 的录屏）会按名义高帧率重采样，塞入大量重复帧，
        # 模型对重复帧超分后输出几乎不动，表现为明显慢放。改用 av 取真实帧避免该问题。
        decoded = []
        with av.open(path) as c:
            v = c.streams.video[0]
            avg = v.average_rate
            fps = float(avg) if avg and float(avg) > 0 else 30.0
            tmp = []
            for fr in c.decode(v):
                key = fr.pts if fr.pts is not None else len(tmp)
                tmp.append((key, fr.to_image().convert('RGB')))
            tmp.sort(key=lambda x: x[0])
            decoded = [im for _, im in tmp]

        total = len(decoded)
        if total <= 0:
            raise RuntimeError(f"Cannot read frames from {path}")
        orig_w, orig_h = decoded[0].size
        model_w, model_h, out_w, out_h = pick_dims(orig_w, orig_h, output_height)

        orient = "landscape" if orig_w >= orig_h else "portrait"
        print(f"[{os.path.basename(path)}] Original: {orig_w}x{orig_h} ({orient}) | Frames: {total} | FPS: {fps:.3f}")
        print(f"[{os.path.basename(path)}] LQ: {describe_lq(model_w, model_h, scale, orig_w, orig_h)} -> model: {model_w}x{model_h} -> out: {out_w}x{out_h}")

        idx, F, drop_out = _build_frame_indices(total, warmup_frames)
        if warmup_frames > 0:
            print(f"[{os.path.basename(path)}] Warmup: +{warmup_frames} head frame(s), drop {drop_out} output")
        print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F-4}")

        frames = []
        for i in idx:
            img_out = prepare_frame(decoded[i], model_w, model_h, scale)
            frames.append(pil_to_tensor_neg1_1(img_out, dtype, device))

        vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)  # 1 C F H W
        return vid, model_h, model_w, F, fps, out_w, out_h, drop_out

    raise ValueError(f"Unsupported input: {path}")

_WANVSR_DIR = Path(__file__).resolve().parent
_PIPELINE = None
_PIPELINE_LOCK = threading.Lock()


def init_pipeline():
    cwd = os.getcwd()
    os.chdir(_WANVSR_DIR)
    try:
        print(torch.cuda.current_device(), torch.cuda.get_device_name(torch.cuda.current_device()))
        mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        mm.load_models([
            "./FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors",
        ])
        pipe = FlashVSRTinyLongPipeline.from_model_manager(mm, device="cuda")
        pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
        LQ_proj_in_path = "./FlashVSR-v1.1/LQ_proj_in.ckpt"
        if os.path.exists(LQ_proj_in_path):
            pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load(LQ_proj_in_path, map_location="cpu"), strict=True)
        pipe.denoising_model().LQ_proj_in.to('cuda')

        multi_scale_channels = [512, 256, 128, 128]
        pipe.TCDecoder = build_tcdecoder(new_channels=multi_scale_channels, new_latent_channels=16+768)
        mis = pipe.TCDecoder.load_state_dict(torch.load("./FlashVSR-v1.1/TCDecoder.ckpt"), strict=False)
        print(mis)

        pipe.to('cuda'); pipe.enable_vram_management(num_persistent_param_in_dit=None)
        pipe.init_cross_kv(); pipe.load_models_to_device(["dit","vae"])
        return pipe
    finally:
        os.chdir(cwd)


def get_pipeline():
    """常驻 GPU 管线（API 多任务复用）。"""
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            _PIPELINE = init_pipeline()
        return _PIPELINE


def run_job(
    input_path: str,
    output_path: str,
    *,
    output_height: Optional[int] = None,
    seed: int = 0,
    scale: float = 0.0,  # 0=原生模式：不人为降采样，原生帧直送（时域更稳）；>0 才模拟低清
    sparse_ratio: float = 2.0,
    local_range: int = LOCAL_RANGE,
    kv_ratio: float = 6.0,
    noise_corr: float = 0.5,  # 时域噪声相关系数 α∈[0,1]：0=逐帧独立，越大时域越稳
    flow_strength: float = 0.8,  # 光流时域平滑强度，0=关闭
    warmup_frames: int = DEFAULT_WARMUP_FRAMES,  # 片头预热帧数，0=关闭
    color_fix_method: str = COLOR_FIX_METHOD,
    crf: int = 20,
    dtype=torch.bfloat16,
    device: str = 'cpu',
    pipe=None,
) -> str:
    """对单个视频执行 FlashVSR Tiny 超分，返回输出 mp4 路径。"""
    pipe = pipe or get_pipeline()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    LQ, th, tw, F, fps, out_w, out_h, warmup_drop = prepare_input_tensor(
        input_path, scale=scale, dtype=dtype, device=device, output_height=output_height,
        warmup_frames=warmup_frames)
    topk = sparse_ratio * 768 * 1280 / (th * tw)

    torch.cuda.synchronize()
    t0 = time.time()
    out = pipe(
        prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=seed,
        LQ_video=LQ, num_frames=F, height=th, width=tw, is_full_block=False, if_buffer=True,
        topk_ratio=topk,
        kv_ratio=kv_ratio,
        local_range=local_range,
        color_fix=True,
        color_fix_method=color_fix_method,
        noise_corr=noise_corr,
    )
    torch.cuda.synchronize()
    infer_s = time.time() - t0
    del LQ
    torch.cuda.empty_cache()

    out = tensor2video(out)
    if warmup_drop > 0:
        if len(out) <= warmup_drop:
            raise RuntimeError(f"warmup drop {warmup_drop} >= output frames {len(out)}")
        out = out[warmup_drop:]
    out = resize_frames_to_output(out, out_w, out_h)
    out = sharpen_frames(out)
    if flow_strength and flow_strength > 0:
        wanvsr = str(_WANVSR_DIR)
        if wanvsr not in sys.path:
            sys.path.insert(0, wanvsr)
        from app.flow_stabilize import stabilize_pil_frames
        out = stabilize_pil_frames(out, strength=flow_strength)
    n_out = len(out)
    name = os.path.basename(input_path)
    print(f"[{name}] Output: {out_w}x{out_h} | infer={infer_s:.1f}s | {n_out/infer_s:.2f} fps | kv={kv_ratio} noise_corr={noise_corr} flow={flow_strength} warmup={warmup_frames}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    write_output(out, output_path, src_path=input_path, fallback_fps=fps, crf=crf)
    return output_path


def main():
    RESULT_ROOT = "./results"
    os.makedirs(RESULT_ROOT, exist_ok=True)
    inputs = [
        "./inputs/20260609-112527.mp4",   # 992x1728  竖
        "./inputs/20260609-135906.mp4",   # 1728x992  横
        "./inputs/20260609-135913.mp4",   # 1920x1080 横
    ]
    # scale：0=原生模式（不人为降采样，原生帧直送模型分辨率，时域最稳，推荐）；
    #        >0 才把帧降到 model/scale 再放大（模拟低清，增强更强但易时域抖动）
    seed, scale, dtype, device = 0, 0.0, torch.bfloat16, 'cpu'
    # sparse_ratio：稀疏注意力保留比例，越大越稳、细节越好（对显存影响很小）
    sparse_ratio = 2.0
    pipe = get_pipeline()

    timings = []
    for p in inputs:
        name = os.path.basename(p.rstrip('/'))
        if name.startswith('.'):
            continue
        try:
            save_path = os.path.join(
                RESULT_ROOT,
                f"FlashVSR_v1.1_Tiny_{name.split('.')[0]}_seed{seed}.mp4")
            t0 = time.time()
            run_job(p, save_path, seed=seed, scale=scale, sparse_ratio=sparse_ratio,
                      dtype=dtype, device=device, pipe=pipe)
            infer_s = time.time() - t0
            timings.append((name, infer_s, save_path))
            print(f"[{name}] saved -> {os.path.basename(save_path)}")
        except Exception as e:
            print(f"[Error] {name}: {e}")
            continue

    print("\n===== Tiny speed summary =====")
    for name, s, path in timings:
        print(f"  {name:28s} infer={s:7.1f}s  -> {path}")
    print("Done.")

if __name__ == "__main__":
    main()
