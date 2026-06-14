import hashlib
import os
import re
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .job_runner import JobRunner, JobStatusView, JobState
from .logging_utils import get_logger, log_banner, log_event
from .tos_config import DEFAULT_TOS_KEY_PATH as _DEFAULT_TOS_KEY_PATH
from .video_download import download_video_from_url, suffix_from_url


def get_root() -> Path:
    # .../WanVSR/app/main.py -> .../WanVSR
    return Path(__file__).resolve().parents[1]


ROOT_DIR = get_root()
DATA_INPUT_DIR = ROOT_DIR / "data" / "input"
DATA_OUTPUT_DIR = ROOT_DIR / "data" / "output"
logger = get_logger("flashvsr.api", ROOT_DIR)


def ensure_dirs() -> None:
    DATA_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


ensure_dirs()

app = FastAPI(title="FlashVSR Tiny Video Super Resolution")

MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", "1"))
DEFAULT_SUFFIX = os.environ.get("SUFFIX", "flashvsr")
DEFAULT_TOS_KEY_PATH = os.environ.get("TOS_KEY_PATH", _DEFAULT_TOS_KEY_PATH)
_TOS_OBJECT_KEY_ASCII = os.environ.get("TOS_OBJECT_KEY_ASCII", "").lower() in ("1", "true", "yes")


def _optional_positive_int_from_env(name: str) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    return n if n > 0 else None


DEFAULT_OUTPUT_HEIGHT = _optional_positive_int_from_env("OUTPUT_HEIGHT")


def _safe_stem_for_tos(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"[^\w.\-\u4e00-\u9fff]", "_", stem).strip("._")
    return stem or "video"


def tos_object_name_from_source_basename(basename: str, suffix: str) -> str:
    raw = (basename or "").strip() or "video"
    if _TOS_OBJECT_KEY_ASCII:
        h = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"sr_{h}_{suffix}.mp4"
    stem = _safe_stem_for_tos(Path(raw).name)
    return f"{stem}_{suffix}.mp4"


def tos_object_name_from_video_url(video_url: str, suffix: str) -> str:
    path = urllib.parse.urlparse(video_url.strip()).path
    base = Path(path).name
    base = urllib.parse.unquote(base)
    return tos_object_name_from_source_basename(base, suffix)


def _tos_suffix_for(output_height: Optional[int]) -> str:
    if output_height is not None and output_height > 0:
        return f"{int(output_height)}p"
    return runner.suffix


def _normalize_output_height(output_height: Optional[int]) -> Optional[int]:
    if output_height is None:
        return None
    h = int(output_height)
    if h <= 0:
        return h
    return h + 1 if (h & 1) else h


class VideoFromUrlRequest(BaseModel):
    video_url: str = Field(..., description="公网可访问的视频下载链接（http/https）")
    upload_to_tos: bool = Field(True, description="超分完成后是否上传到 TOS")
    tos_key_path: str = Field(
        "",
        description="TOS 对象 key 前缀目录（如 flashvsr/output）；空则用环境变量 TOS_KEY_PATH",
    )
    output_height: Optional[int] = Field(
        None,
        description="可选：期望输出视频高度（像素）。空则短边 1080 等比输出。",
    )


runner = JobRunner(
    root_dir=ROOT_DIR,
    data_input_dir=DATA_INPUT_DIR,
    data_output_dir=DATA_OUTPUT_DIR,
    max_concurrent_jobs=MAX_CONCURRENT_JOBS,
    suffix=DEFAULT_SUFFIX,
    seed=int(os.environ.get("SEED", "0")),
    scale=float(os.environ.get("SCALE", "0.0")),  # 0=原生模式：不人为降采样，原生帧直送
    sparse_ratio=float(os.environ.get("SPARSE_RATIO", "2.0")),
    kv_ratio=float(os.environ.get("KV_RATIO", "6")),
    noise_corr=float(os.environ.get("NOISE_CORR", "0.5")),
    flow_strength=float(os.environ.get("FLOW_STRENGTH", "0.8")),
    warmup_frames=int(os.environ.get("WARMUP_FRAMES", "8")),
)


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.post("/jobs")
async def create_job(
    video: UploadFile = File(...),
    upload_to_tos: bool = Form(True),
    tos_key_path: str = Form(""),
    output_height: Optional[int] = Form(None),
):
    req_t0 = time.perf_counter()
    if not video.filename:
        log_event(logger, "api_create_job_invalid", reason="missing_filename")
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = str(uuid.uuid4())
    input_path = str(DATA_INPUT_DIR / f"{job_id}{Path(video.filename).suffix or '.mp4'}")
    log_banner(
        logger,
        f"[REQ] POST /jobs    job_id={job_id}",
        {
            "filename": video.filename,
            "input_path": input_path,
            "upload_to_tos": upload_to_tos,
            "tos_key_path": tos_key_path or f"(default: {DEFAULT_TOS_KEY_PATH})",
            "output_height": output_height if output_height is not None else "(none)",
        },
    )

    try:
        with open(input_path, "wb") as f:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {e}")

    runner.init_job(job_id=job_id)
    if output_height is not None and output_height <= 0:
        raise HTTPException(status_code=400, detail="output_height must be > 0")
    normalized_height = _normalize_output_height(output_height)
    if normalized_height is None and DEFAULT_OUTPUT_HEIGHT is not None:
        normalized_height = _normalize_output_height(DEFAULT_OUTPUT_HEIGHT)

    key_prefix = (tos_key_path or "").strip() or DEFAULT_TOS_KEY_PATH
    tos_name = tos_object_name_from_source_basename(
        video.filename or "", _tos_suffix_for(normalized_height)
    )
    try:
        await runner.enqueue(
            job_id=job_id,
            input_path=input_path,
            upload_to_tos=upload_to_tos,
            tos_key_path=key_prefix,
            tos_object_filename=tos_name,
            output_height=normalized_height,
        )
    except Exception as e:
        runner.fail_job(job_id, str(e))
        raise HTTPException(status_code=500, detail=f"Failed to enqueue job: {e}")

    log_event(
        logger,
        "api_create_job_enqueued",
        job_id=job_id,
        elapsed_ms=int((time.perf_counter() - req_t0) * 1000),
    )
    return {"job_id": job_id}


@app.post("/jobs/from-url")
async def create_job_from_url(req: VideoFromUrlRequest):
    req_t0 = time.perf_counter()
    if not req.video_url or not req.video_url.strip():
        raise HTTPException(status_code=400, detail="video_url is empty")

    job_id = str(uuid.uuid4())
    normalized_url = req.video_url.strip()
    ext = suffix_from_url(normalized_url)
    input_path = str(DATA_INPUT_DIR / f"{job_id}{ext}")

    try:
        await run_in_threadpool(
            download_video_from_url,
            normalized_url,
            Path(input_path),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"download failed: {e}")

    runner.init_job(job_id=job_id)
    if req.output_height is not None and req.output_height <= 0:
        raise HTTPException(status_code=400, detail="output_height must be > 0")
    normalized_height = _normalize_output_height(req.output_height)
    if normalized_height is None and DEFAULT_OUTPUT_HEIGHT is not None:
        normalized_height = _normalize_output_height(DEFAULT_OUTPUT_HEIGHT)

    key_prefix = (req.tos_key_path or "").strip() or DEFAULT_TOS_KEY_PATH
    tos_name = tos_object_name_from_video_url(normalized_url, _tos_suffix_for(normalized_height))
    try:
        await runner.enqueue(
            job_id=job_id,
            input_path=input_path,
            upload_to_tos=req.upload_to_tos,
            tos_key_path=key_prefix,
            tos_object_filename=tos_name,
            output_height=normalized_height,
        )
    except Exception as e:
        runner.fail_job(job_id, str(e))
        raise HTTPException(status_code=500, detail=f"Failed to enqueue job: {e}")

    log_event(
        logger,
        "api_create_job_from_url_enqueued",
        job_id=job_id,
        video_url=normalized_url,
        elapsed_ms=int((time.perf_counter() - req_t0) * 1000),
    )
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    state: JobState = runner.get_job(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="job_id not found")
    queue_position = runner.get_queue_position(job_id)
    return JobStatusView.from_state(state, queue_position=queue_position)


@app.get("/jobs/{job_id}/file")
async def download_result(job_id: str):
    state: JobState = runner.get_job(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="job_id not found")
    if state.status != "succeeded":
        raise HTTPException(status_code=400, detail=f"Job not ready: status={state.status}")
    if not state.result_path:
        raise HTTPException(status_code=500, detail="result_path missing")
    p = Path(state.result_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Result file not found on disk")
    return FileResponse(
        p,
        media_type="video/mp4",
        filename=p.name,
    )
