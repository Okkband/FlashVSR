#!/usr/bin/env python3
"""单视频 Tiny vs Full + 多参数对比，生成 compare_matrix.html"""

from __future__ import annotations

import html
import importlib.util
import json
import os
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

WANVSR_DIR = Path(__file__).resolve().parents[2]
FLASHVSR_ROOT = WANVSR_DIR.parents[1]
for p in (str(WANVSR_DIR), str(FLASHVSR_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_URL = (
    "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/"
    "%E5%A4%9A%E5%B7%B4%E8%83%BA-%E5%8D%95%E5%8F%8C%E5%8F%8C-%E6%A9%99.mp4"
)

VARIANTS: List[Dict[str, Any]] = [
    {"id": "tiny_default", "label": "Tiny 默认 (sr2 lr11 kv3)", "model": "tiny",
     "sparse_ratio": 2.0, "local_range": 11, "kv_ratio": 3.0},
    {"id": "tiny_sr3", "label": "Tiny 更稳注意力 (sr3 lr11 kv3)", "model": "tiny",
     "sparse_ratio": 3.0, "local_range": 11, "kv_ratio": 3.0},
    {"id": "tiny_kv5", "label": "Tiny 长时域缓存 (sr2 lr11 kv5)", "model": "tiny",
     "sparse_ratio": 2.0, "local_range": 11, "kv_ratio": 5.0},
    {"id": "tiny_sr3_kv5", "label": "Tiny 稳+长缓存 (sr3 lr11 kv5)", "model": "tiny",
     "sparse_ratio": 3.0, "local_range": 11, "kv_ratio": 5.0},
    {"id": "tiny_lr9", "label": "Tiny 更锐 (sr2 lr9 kv3)", "model": "tiny",
     "sparse_ratio": 2.0, "local_range": 9, "kv_ratio": 3.0},
    {"id": "full_default", "label": "Full 默认 (sr2 lr11 kv3)", "model": "full",
     "sparse_ratio": 2.0, "local_range": 11, "kv_ratio": 3.0},
    {"id": "full_sr3", "label": "Full 更稳注意力 (sr3 lr11 kv3)", "model": "full",
     "sparse_ratio": 3.0, "local_range": 11, "kv_ratio": 3.0},
]


@dataclass
class RunResult:
    variant_id: str
    label: str
    model: str
    sparse_ratio: float
    local_range: int
    kv_ratio: float
    status: str
    output_file: Optional[str] = None
    error: Optional[str] = None
    duration_seconds: Optional[float] = None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def download_url(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "flashvsr-compare/1.0"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        dst.write_bytes(resp.read())


def _rel(path: Optional[str], base: Path) -> Optional[str]:
    if not path or not Path(path).is_file():
        return None
    return html.escape(os.path.relpath(path, base).replace("\\", "/"), quote=True)


def generate_matrix_html(
    source_url: str,
    source_local: Optional[str],
    results: List[RunResult],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = out_path.parent
    src_local = _rel(source_local, base)
    src_video = (
        f'<video controls preload="metadata" src="{src_local}"></video>'
        if src_local
        else f'<video controls preload="metadata" src="{html.escape(source_url, quote=True)}"></video>'
    )

    rows = []
    for r in results:
        out_local = _rel(r.output_file, base)
        if r.status == "succeeded" and out_local:
            out_v = f'<video controls preload="metadata" src="{out_local}"></video>'
        else:
            out_v = f'<div class="placeholder">{html.escape(r.error or r.status)}</div>'
        dur = f"{r.duration_seconds:.1f}s" if r.duration_seconds else "—"
        params = f"sr={r.sparse_ratio} lr={r.local_range} kv={r.kv_ratio}"
        rows.append(f"""
<section class="card">
  <header>
    <span class="model {r.model}">{html.escape(r.model.upper())}</span>
    <span class="label">{html.escape(r.label)}</span>
    <span class="params">{params}</span>
    <span class="dur">{dur}</span>
    <span class="badge {'ok' if r.status=='succeeded' else 'fail'}">{html.escape(r.status)}</span>
  </header>
  <div class="compare">
    <div class="pane"><div class="pane-title">原片</div>{src_video}</div>
    <div class="pane"><div class="pane-title">超分</div>{out_v}</div>
  </div>
</section>""")

    ok = sum(1 for r in results if r.status == "succeeded")
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>FlashVSR 参数对比 — 多巴胺单双双橙</title>
<style>
:root{{--bg:#0f1115;--card:#1a1d24;--text:#e8eaed;--muted:#9aa0a6;--accent:#5b9bd5;--ok:#34a853;--fail:#ea4335;--tiny:#8ab4f8;--full:#f28b82;--border:#2d323c}}
*{{box-sizing:border-box}} body{{margin:0;padding:24px;font-family:system-ui,sans-serif;background:var(--bg);color:var(--text)}}
h1{{margin:0 0 8px;font-size:1.4rem}} .summary{{color:var(--muted);margin-bottom:20px;word-break:break-all}}
.summary a{{color:var(--accent)}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px;margin-bottom:16px}}
.card header{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px}}
.model{{font-size:11px;font-weight:700;padding:2px 8px;border-radius:4px}}
.model.tiny{{background:rgba(138,180,248,.15);color:var(--tiny)}}
.model.full{{background:rgba(242,139,130,.15);color:var(--full)}}
.label{{font-weight:600}} .params{{font-size:12px;color:var(--muted)}}
.dur{{margin-left:auto;font-size:13px;color:var(--muted)}}
.badge{{font-size:11px;padding:2px 8px;border-radius:999px}}
.badge.ok{{background:rgba(52,168,83,.2);color:var(--ok)}}
.badge.fail{{background:rgba(234,67,53,.2);color:var(--fail)}}
.compare{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
@media(max-width:900px){{.compare{{grid-template-columns:1fr}}}}
.pane-title{{font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:6px}}
video{{width:100%;max-height:420px;background:#000;border-radius:8px}}
.placeholder{{padding:40px;text-align:center;background:#000;border-radius:8px;color:var(--muted);font-size:13px}}
</style>
</head>
<body>
<h1>FlashVSR Tiny vs Full 参数对比</h1>
<p class="summary">
  成功 <b>{ok}</b>/{len(results)} · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}<br/>
  原片: <a href="{html.escape(source_url, quote=True)}" target="_blank">{html.escape(source_url)}</a>
</p>
{''.join(rows)}
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "output" / "compare_dopamine")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    input_path = out_dir / "source.mp4"
    summary_path = out_dir / "matrix_summary.json"
    html_path = out_dir / "compare_matrix.html"

    print(f"Downloading -> {input_path}")
    if not input_path.is_file():
        download_url(args.url, input_path)
    else:
        print("  (source exists, skip download)")

    os.chdir(WANVSR_DIR)
    tiny_mod = _load_module("tiny_infer", WANVSR_DIR / "infer_flashvsr_v1.1_tiny_new.py")
    full_mod = _load_module("full_infer", WANVSR_DIR / "infer_flashvsr_v1.1_full_new.py")

    tiny_pipe = None
    full_pipe = None
    results: List[RunResult] = []

    for v in VARIANTS:
        vid = v["id"]
        out_mp4 = out_dir / f"{vid}.mp4"
        if args.skip_existing and out_mp4.is_file():
            print(f"[skip] {vid} exists")
            results.append(RunResult(
                vid, v["label"], v["model"], v["sparse_ratio"], v["local_range"], v["kv_ratio"],
                "succeeded", str(out_mp4), None, None))
            continue

        print(f"\n=== {v['label']} ({vid}) ===")
        t0 = time.time()
        try:
            if v["model"] == "tiny":
                if tiny_pipe is None:
                    tiny_pipe = tiny_mod.get_pipeline()
                tiny_mod.run_job(
                    str(input_path), str(out_mp4),
                    seed=args.seed,
                    sparse_ratio=v["sparse_ratio"],
                    local_range=v["local_range"],
                    kv_ratio=v["kv_ratio"],
                    pipe=tiny_pipe,
                )
            else:
                if full_pipe is None:
                    full_pipe = full_mod.get_pipeline()
                full_mod.run_job(
                    str(input_path), str(out_mp4),
                    seed=args.seed,
                    sparse_ratio=v["sparse_ratio"],
                    local_range=v["local_range"],
                    kv_ratio=v["kv_ratio"],
                    pipe=full_pipe,
                )
            dur = round(time.time() - t0, 1)
            print(f"  ok {dur}s -> {out_mp4.name}")
            results.append(RunResult(
                vid, v["label"], v["model"], v["sparse_ratio"], v["local_range"], v["kv_ratio"],
                "succeeded", str(out_mp4), None, dur))
        except Exception as e:
            dur = round(time.time() - t0, 1)
            print(f"  FAIL: {e}")
            results.append(RunResult(
                vid, v["label"], v["model"], v["sparse_ratio"], v["local_range"], v["kv_ratio"],
                "failed", None, str(e), dur))

        summary_path.write_text(
            json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2), encoding="utf-8")
        generate_matrix_html(args.url, str(input_path), results, html_path)

    print(f"\nDone. HTML -> {html_path}")
    return 0 if all(r.status == "succeeded" for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
