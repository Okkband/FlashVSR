#!/usr/bin/env python3
"""
Batch test FlashVSR Tiny HTTP API using URLs from video_url.txt.

Each job uploads result to TOS (default prefix flashvsr/output).
Writes batch_summary.json and compare.html under ./output/ for side-by-side review.

Usage:
  export FLASHVSR_BASE_URL=http://127.0.0.1:9873
  ./batch_test_from_urls.py
  ./batch_test_from_urls.py --skip-local-download
  ./batch_test_from_urls.py --no-upload-tos
  ./batch_test_from_urls.py --output-height 1080
  ./batch_test_from_urls.py --html-only   # regenerate compare.html from existing summary
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class JobResult:
    url: str
    job_id: Optional[str]
    status: str
    output_file: Optional[str]
    error: Optional[str]
    tos_url: Optional[str] = None
    tos_object_key: Optional[str] = None
    duration_seconds: Optional[float] = None


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def _read_urls(path: Path) -> List[str]:
    lines: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def _filename_from_url(url: str, index: int) -> str:
    try:
        path = urllib.parse.urlparse(url).path
        name = Path(path).name or f"video_{index:03d}.mp4"
        name = urllib.parse.unquote(name)
    except Exception:
        name = f"video_{index:03d}.mp4"
    name = re.sub(r"[^\w.\-]", "_", name)
    if not name.lower().endswith(".mp4"):
        name = f"{name}.mp4"
    return name


def _request_json(
    method: str,
    url: str,
    *,
    data: Optional[Dict[str, Any]] = None,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    body = None
    headers = {"Accept": "application/json"}
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            code = resp.getcode()
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace") if e.fp else ""
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = raw or None
        return e.code, parsed if isinstance(parsed, (dict, list)) else {"detail": raw}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return -1, {"_transport_error": True, "detail": str(e)}

    if not raw:
        return code, None
    try:
        return code, json.loads(raw)
    except json.JSONDecodeError:
        return code, raw


def _download_file(url: str, dest: Path, timeout: float = 3600.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)


def _rel_media_src(path: Optional[str], html_dir: Path) -> Optional[str]:
    """Turn local output path into a path relative to compare.html for <video src>."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return html.escape(os.path.relpath(p, html_dir).replace("\\", "/"), quote=True)
    except ValueError:
        return html.escape(p.name, quote=True)


def generate_compare_html(
    results: List[JobResult],
    html_path: Path,
    *,
    title: str = "FlashVSR 批量对比",
    base_url: str = "",
) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_dir = html_path.parent

    ok = sum(1 for r in results if r.status == "succeeded")
    total = len(results)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    cards: List[str] = []
    for i, r in enumerate(results, start=1):
        label = _filename_from_url(r.url, i)
        status_cls = "ok" if r.status == "succeeded" else "fail"
        dur = f"{r.duration_seconds:.1f}s" if r.duration_seconds is not None else "—"

        out_src = r.tos_url
        out_local = _rel_media_src(r.output_file, html_dir)
        if out_src:
            out_video = f'<video controls preload="metadata" src="{html.escape(out_src, quote=True)}"></video>'
            out_link = f'<a href="{html.escape(out_src, quote=True)}" target="_blank" rel="noopener">TOS 链接</a>'
        elif out_local:
            out_video = f'<video controls preload="metadata" src="{out_local}"></video>'
            out_link = f'<span class="muted">本地: {out_local}</span>'
        else:
            out_video = '<div class="placeholder">无输出</div>'
            out_link = ""

        err_block = ""
        if r.error:
            err_block = f'<pre class="err">{html.escape(r.error)}</pre>'

        cards.append(
            f"""
<section class="card" id="item-{i}">
  <header>
    <span class="idx">#{i}</span>
    <span class="name">{html.escape(label)}</span>
    <span class="badge {status_cls}">{html.escape(r.status)}</span>
    <span class="dur">{dur}</span>
  </header>
  <div class="meta">
    <div><b>原片</b> <a href="{html.escape(r.url, quote=True)}" target="_blank" rel="noopener">{html.escape(r.url[:120])}</a></div>
    <div><b>超分</b> {out_link}</div>
    {f'<div><b>job_id</b> <code>{html.escape(r.job_id or "")}</code></div>' if r.job_id else ''}
    {f'<div><b>tos_key</b> <code>{html.escape(r.tos_object_key or "")}</code></div>' if r.tos_object_key else ''}
  </div>
  <div class="compare">
    <div class="pane">
      <div class="pane-title">原片</div>
      <video controls preload="metadata" src="{html.escape(r.url, quote=True)}"></video>
    </div>
    <div class="pane">
      <div class="pane-title">FlashVSR 超分</div>
      {out_video}
    </div>
  </div>
  {err_block}
</section>"""
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #0f1115; --card: #1a1d24; --text: #e8eaed; --muted: #9aa0a6;
      --accent: #5b9bd5; --ok: #34a853; --fail: #ea4335; --border: #2d323c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    h1 {{ margin: 0 0 8px; font-size: 1.5rem; }}
    .summary {{ color: var(--muted); margin-bottom: 24px; }}
    .summary b {{ color: var(--text); }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px; margin-bottom: 20px;
    }}
    .card header {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 12px; }}
    .idx {{ font-weight: 700; color: var(--accent); }}
    .name {{ font-weight: 600; word-break: break-all; }}
    .badge {{ font-size: 12px; padding: 2px 8px; border-radius: 999px; }}
    .badge.ok {{ background: rgba(52,168,83,.2); color: var(--ok); }}
    .badge.fail {{ background: rgba(234,67,53,.2); color: var(--fail); }}
    .dur {{ margin-left: auto; color: var(--muted); font-size: 13px; }}
    .meta {{ font-size: 13px; color: var(--muted); margin-bottom: 12px; word-break: break-all; }}
    .meta a {{ color: var(--accent); }}
    .compare {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    @media (max-width: 900px) {{ .compare {{ grid-template-columns: 1fr; }} }}
    .pane-title {{ font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin-bottom: 6px; }}
    video {{ width: 100%; max-height: 480px; background: #000; border-radius: 8px; }}
    .placeholder {{ padding: 48px; text-align: center; background: #000; border-radius: 8px; color: var(--muted); }}
    .err {{ font-size: 12px; background: #2a1515; color: #f5a8a8; padding: 8px; border-radius: 6px; overflow-x: auto; margin-top: 10px; }}
    code {{ font-size: 12px; }}
    .muted {{ color: var(--muted); }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="summary">
    成功 <b>{ok}</b> / <b>{total}</b> · 生成于 {generated_at}
    {f' · API <code>{html.escape(base_url)}</code>' if base_url else ''}
  </p>
  {''.join(cards)}
</body>
</html>
"""
    html_path.write_text(doc, encoding="utf-8")


def _load_results_from_summary(path: Path) -> List[JobResult]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [JobResult(**item) for item in raw]


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch FlashVSR test from URL list")
    parser.add_argument(
        "--base-url",
        default=(os.environ.get("FLASHVSR_BASE_URL") or "http://127.0.0.1:9873").rstrip("/"),
        help="API root (default: env FLASHVSR_BASE_URL or http://127.0.0.1:9873)",
    )
    parser.add_argument(
        "--url-file",
        type=Path,
        default=_script_dir() / "video_url.txt",
        help="One URL per line, # for comments",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_script_dir() / "output",
        help="Downloads, batch_summary.json, compare.html",
    )
    upload_group = parser.add_mutually_exclusive_group()
    upload_group.add_argument("--no-upload-tos", action="store_true", help="upload_to_tos=false")
    parser.add_argument(
        "--tos-key-path",
        default="",
        help="TOS key prefix (default: server flashvsr/output)",
    )
    parser.add_argument(
        "--output-height",
        type=int,
        default=None,
        help="Optional output video height passed to API",
    )
    parser.add_argument(
        "--skip-local-download",
        action="store_true",
        help="Do not download MP4 locally; use tos_url in summary/HTML",
    )
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--poll-http-timeout", type=float, default=120.0)
    parser.add_argument("--job-timeout", type=float, default=0.0)
    parser.add_argument(
        "--html-only",
        action="store_true",
        help="Only regenerate compare.html from existing batch_summary.json",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "batch_summary.json"
    html_path = out_dir / "compare.html"

    if args.html_only:
        if not summary_path.is_file():
            print(f"error: {summary_path} not found", file=sys.stderr)
            return 1
        results = _load_results_from_summary(summary_path)
        generate_compare_html(results, html_path, base_url=args.base_url)
        print(f"regenerated -> {html_path}")
        return 0

    if not args.url_file.is_file():
        print(f"error: url file not found: {args.url_file}", file=sys.stderr)
        return 1

    urls = _read_urls(args.url_file)
    if not urls:
        print(f"error: no URLs in {args.url_file}", file=sys.stderr)
        return 1

    base = args.base_url
    code, health = _request_json("GET", f"{base}/healthz", timeout=10.0)
    if code == -1:
        print(f"error: cannot reach API at {base}", file=sys.stderr)
        return 1
    if code != 200 or not isinstance(health, dict) or not health.get("ok"):
        print(f"error: healthz failed at {base} (code={code})", file=sys.stderr)
        return 1

    results: List[JobResult] = []

    for i, video_url in enumerate(urls, start=1):
        print(f"[{i}/{len(urls)}] submit: {video_url[:80]}...")
        submit_at = time.monotonic()
        payload: Dict[str, Any] = {
            "video_url": video_url,
            "upload_to_tos": not bool(args.no_upload_tos),
            "tos_key_path": (args.tos_key_path or "").strip(),
        }
        if args.output_height is not None and args.output_height > 0:
            payload["output_height"] = int(args.output_height)

        code, created = _request_json("POST", f"{base}/jobs/from-url", data=payload, timeout=600.0)
        if code == -1:
            err = json.dumps(created, ensure_ascii=False) if created is not None else "transport error"
            results.append(JobResult(video_url, None, "submit_failed", None, err,
                                       duration_seconds=round(time.monotonic() - submit_at, 3)))
            continue
        if code != 200 or not isinstance(created, dict) or "job_id" not in created:
            err = json.dumps(created, ensure_ascii=False) if created is not None else "unknown"
            results.append(JobResult(video_url, None, "submit_failed", None, err,
                                       duration_seconds=round(time.monotonic() - submit_at, 3)))
            continue

        job_id = str(created["job_id"])
        started = time.monotonic()
        status = "unknown"
        err_detail: Optional[str] = None
        tos_url: Optional[str] = None
        tos_object_key: Optional[str] = None

        while True:
            if args.job_timeout > 0 and (time.monotonic() - started) > args.job_timeout:
                status = "timeout"
                err_detail = f"exceeded {args.job_timeout}s"
                break
            time.sleep(args.poll_interval)
            code, st = _request_json("GET", f"{base}/jobs/{job_id}", timeout=float(args.poll_http_timeout))
            if code == -1:
                continue
            if code != 200 or not isinstance(st, dict):
                status = "poll_error"
                err_detail = json.dumps(st, ensure_ascii=False) if st is not None else f"http {code}"
                break
            status = str(st.get("status", ""))
            if status == "succeeded":
                tos_url = st.get("tos_url")
                tos_object_key = st.get("tos_object_key")
                break
            if status == "failed":
                err_detail = str(st.get("error") or st.get("message") or "failed")
                break

        out_name = _filename_from_url(video_url, i)
        dest = out_dir / out_name
        duration = round(time.monotonic() - submit_at, 3)

        if status == "succeeded":
            if args.skip_local_download:
                print(f"  ok (TOS) -> {tos_url or '(no tos_url)'} | {duration:.2f}s")
                results.append(JobResult(video_url, job_id, status, None, None,
                                         tos_url=tos_url, tos_object_key=tos_object_key,
                                         duration_seconds=duration))
            else:
                try:
                    _download_file(f"{base}/jobs/{job_id}/file", dest)
                    total = round(time.monotonic() - submit_at, 3)
                    print(f"  ok -> {dest}" + (f" | TOS: {tos_url}" if tos_url else "") + f" | {total:.2f}s")
                    results.append(JobResult(video_url, job_id, status, str(dest), None,
                                             tos_url=tos_url, tos_object_key=tos_object_key,
                                             duration_seconds=total))
                except Exception as e:
                    results.append(JobResult(video_url, job_id, "download_failed", None, str(e),
                                             tos_url=tos_url, tos_object_key=tos_object_key,
                                             duration_seconds=round(time.monotonic() - submit_at, 3)))
        else:
            print(f"  {status}: {err_detail or ''}", file=sys.stderr)
            results.append(JobResult(video_url, job_id, status, None, err_detail,
                                     tos_url=tos_url, tos_object_key=tos_object_key,
                                     duration_seconds=duration))

        summary_path.write_text(
            json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        generate_compare_html(results, html_path, base_url=base)

    ok = sum(1 for r in results if r.status == "succeeded")
    print(f"\ndone: {ok}/{len(results)} succeeded")
    print(f"  summary -> {summary_path}")
    print(f"  compare -> {html_path}")
    return 0 if ok == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
