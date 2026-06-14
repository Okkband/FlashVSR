#!/usr/bin/env python3
"""纹理伪影消融对比：#4 / #13 多组 flow / noise_corr / crf 参数。

用法（需 GPU，建议先停 API 释放显存）:
  cd examples/WanVSR
  python data/test_batch/compare_texture_ablation.py
"""
from __future__ import annotations

import html
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from urllib.parse import quote

import av
import cv2
import numpy as np

WANVSR = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "output" / "texture_ablation"

VIDEOS = [
    {
        "idx": 4,
        "name": "飞书20260610-130116.mp4",
        "src_url": "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/%E9%A3%9E%E4%B9%A620260610-130116.mp4",
        "default_out_url": "https://ideaflow.tos-cn-beijing.volces.com/flashvsr/output/%E9%A3%9E%E4%B9%A620260610-130116_flashvsr.mp4",
    },
    {
        "idx": 13,
        "name": "忧郁紫樱-480p.mp4",
        "src_url": "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/%E5%BF%A7%E9%83%81%E7%B4%AB%E6%A8%B1-480p.mp4",
        "default_out_url": "https://ideaflow.tos-cn-beijing.volces.com/flashvsr/output/%E5%BF%A7%E9%83%81%E7%B4%AB%E6%A8%B1-480p_flashvsr.mp4",
    },
]

VARIANTS = [
    {"id": "default", "label": "现网默认 flow=0.8 nc=0.8 crf=20", "flow": 0.8, "noise_corr": 0.8, "crf": 20, "skip_infer": True},
    {"id": "flow0", "label": "关光流 flow=0", "flow": 0.0, "noise_corr": 0.8, "crf": 20},
    {"id": "nc05", "label": "降噪声相关 nc=0.5", "flow": 0.8, "noise_corr": 0.5, "crf": 20},
    {"id": "combo", "label": "flow=0 + nc=0.5", "flow": 0.0, "noise_corr": 0.5, "crf": 20},
    {"id": "crf24", "label": "编码 CRF=24（仅重编码）", "flow": 0.8, "noise_corr": 0.8, "crf": 24, "reencode_from": "default"},
]


@dataclass
class RunResult:
    video_idx: int
    video_name: str
    variant_id: str
    label: str
    output_file: str
    tos_url: Optional[str]
    duration_seconds: float
    lap_var: float
    hf_std: float
    status: str
    error: Optional[str] = None


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 100_000:
        return
    print(f"  download {path.name}")
    urllib.request.urlretrieve(url, path)


def frame_metrics(path: Path, frame_idx: int = 40) -> tuple[float, float]:
    i = 0
    with av.open(str(path)) as c:
        for f in c.decode(c.streams.video[0]):
            if i == frame_idx:
                g = cv2.cvtColor(f.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY).astype(np.float32)
                lap = float(cv2.Laplacian(g, cv2.CV_32F).var())
                blur = cv2.GaussianBlur(g, (0, 0), 1.2)
                hf = float((g - blur).std())
                return lap, hf
            i += 1
    return 0.0, 0.0


def reencode_crf(src: Path, dst: Path, crf: int) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", str(dst)],
        check=True,
    )


def load_infer_module():
    os.chdir(WANVSR)
    if str(WANVSR) not in sys.path:
        sys.path.insert(0, str(WANVSR))
    spec = importlib.util.spec_from_file_location(
        "tiny_new", WANVSR / "infer_flashvsr_v1.1_tiny_new.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def upload_tos(local: Path, object_name: str) -> str:
    sys.path.insert(0, str(WANVSR))
    from app.tos_upload import upload_file_to_tos
    r = upload_file_to_tos(str(local), "flashvsr/ablation", object_filename=object_name)
    return r["url"]


def generate_html(results: List[RunResult], out_path: Path) -> None:
    by_video: dict[int, list[RunResult]] = {}
    for r in results:
        by_video.setdefault(r.video_idx, []).append(r)

    sections = []
    for v in VIDEOS:
        idx = v["idx"]
        rows = by_video.get(idx, [])
        src_rel = f"video_{idx}_src.mp4"
        cards = []
        for r in rows:
            rel = Path(r.output_file).name
            badge = "ok" if r.status == "succeeded" else "fail"
            if r.status == "succeeded":
                vid = f'<video controls preload="metadata" src="{rel}"></video>'
                meta = f"lap={r.lap_var:.0f} hf={r.hf_std:.2f} · {r.duration_seconds:.0f}s"
            else:
                vid = f'<div class="err">{html.escape(r.error or "failed")}</div>'
                meta = "—"
            tos = f'<a href="{html.escape(r.tos_url)}" target="_blank">TOS</a>' if r.tos_url else ""
            cards.append(f"""
<div class="variant">
  <div class="vtitle">{html.escape(r.label)}</div>
  <div class="vmeta">{meta} {tos}</div>
  {vid}
</div>""")
        sections.append(f"""
<section class="block">
  <h2>#{idx} {html.escape(v['name'])}</h2>
  <div class="src-row">
    <div class="pane-title">原片</div>
    <video controls preload="metadata" src="{src_rel}"></video>
  </div>
  <div class="grid">{''.join(cards)}</div>
</section>""")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>FlashVSR 纹理消融对比</title>
<style>
:root{{--bg:#0f1115;--card:#1a1d24;--text:#e8eaed;--muted:#9aa0a6;--accent:#5b9bd5;--border:#2d323c}}
*{{box-sizing:border-box}} body{{margin:0;padding:24px;font-family:system-ui,sans-serif;background:var(--bg);color:var(--text)}}
h1{{margin:0 0 8px}} .summary{{color:var(--muted);margin-bottom:24px;font-size:14px}}
.block{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px;margin-bottom:24px}}
.block h2{{margin:0 0 12px;font-size:1.1rem}}
.src-row video{{width:100%;max-height:360px;background:#000;border-radius:8px;margin-bottom:16px}}
.pane-title{{font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:6px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}}
.variant{{background:#12151a;border:1px solid var(--border);border-radius:8px;padding:10px}}
.vtitle{{font-size:13px;font-weight:600;margin-bottom:4px}}
.vmeta{{font-size:11px;color:var(--muted);margin-bottom:8px}}
.variant video{{width:100%;max-height:280px;background:#000;border-radius:6px}}
.err{{font-size:12px;color:#f5a8a8;padding:20px;background:#2a1515;border-radius:6px}}
table.metrics{{width:100%;border-collapse:collapse;font-size:13px;margin-top:24px}}
table.metrics th,table.metrics td{{border:1px solid var(--border);padding:8px;text-align:left}}
</style></head><body>
<h1>FlashVSR 纹理伪影 — 参数消融对比</h1>
<p class="summary">生成于 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · lap_var/hf_std 越大纹理越强</p>
{''.join(sections)}
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mod = load_infer_module()
    print("Warming up pipeline...")
    pipe = mod.get_pipeline()

    results: List[RunResult] = []
    for v in VIDEOS:
        idx = v["idx"]
        src_path = OUT_DIR / f"video_{idx}_src.mp4"
        download(v["src_url"], src_path)

        default_path = OUT_DIR / f"video_{idx}_default.mp4"
        for var in VARIANTS:
            vid = var["id"]
            out_path = OUT_DIR / f"video_{idx}_{vid}.mp4"
            label = var["label"]
            t0 = time.time()
            try:
                if var.get("reencode_from"):
                    base = OUT_DIR / f"video_{idx}_{var['reencode_from']}.mp4"
                    if not base.is_file():
                        raise FileNotFoundError(f"missing base {base}")
                    print(f"[#{idx}] {vid}: re-encode crf={var['crf']}")
                    reencode_crf(base, out_path, var["crf"])
                elif var.get("skip_infer"):
                    print(f"[#{idx}] {vid}: use existing TOS output")
                    download(v["default_out_url"], out_path)
                else:
                    print(f"[#{idx}] {vid}: infer flow={var['flow']} nc={var['noise_corr']} crf={var['crf']}")
                    mod.run_job(
                        str(src_path), str(out_path),
                        flow_strength=var["flow"],
                        noise_corr=var["noise_corr"],
                        crf=var["crf"],
                        pipe=pipe,
                    )
                lap, hf = frame_metrics(out_path)
                obj_name = f"ablation_v{idx}_{vid}.mp4"
                tos_url = upload_tos(out_path, obj_name)
                results.append(RunResult(
                    video_idx=idx, video_name=v["name"], variant_id=vid, label=label,
                    output_file=str(out_path), tos_url=tos_url,
                    duration_seconds=time.time() - t0, lap_var=lap, hf_std=hf, status="succeeded",
                ))
                print(f"  ok lap={lap:.0f} hf={hf:.2f} {time.time()-t0:.0f}s")
            except Exception as e:
                results.append(RunResult(
                    video_idx=idx, video_name=v["name"], variant_id=vid, label=label,
                    output_file=str(out_path), tos_url=None,
                    duration_seconds=time.time() - t0, lap_var=0, hf_std=0,
                    status="failed", error=str(e),
                ))
                print(f"  FAILED: {e}")

    summary_path = OUT_DIR / "ablation_summary.json"
    summary_path.write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = OUT_DIR / "compare_texture_ablation.html"
    generate_html(results, html_path)
    print(f"\nHTML -> {html_path}")
    try:
        tos_html = upload_tos(html_path, "compare_texture_ablation.html")
        print(f"TOS HTML -> {tos_html}")
    except Exception as e:
        print(f"TOS HTML upload skipped: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
