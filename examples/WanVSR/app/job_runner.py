import asyncio
import importlib.util
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional

from fastapi.concurrency import run_in_threadpool

from .logging_utils import get_logger, log_banner, log_event
from .tos_config import tos_key_path
from .tos_upload import upload_file_to_tos


JobStatus = Literal["queued", "running", "succeeded", "failed"]


@dataclass
class JobState:
    job_id: str
    status: JobStatus
    message: str = ""
    input_path: Optional[str] = None
    result_path: Optional[str] = None
    error: Optional[str] = None
    created_at: float = 0.0
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    upload_to_tos: bool = False
    tos_key_path: str = ""
    tos_url: Optional[str] = None
    tos_bucket: Optional[str] = None
    tos_object_key: Optional[str] = None
    tos_object_filename: str = ""
    output_height: Optional[int] = None


@dataclass
class JobStatusView:
    job_id: str
    status: JobStatus
    message: str
    result_path: Optional[str] = None
    error: Optional[str] = None
    tos_url: Optional[str] = None
    tos_bucket: Optional[str] = None
    tos_object_key: Optional[str] = None
    queue_position: Optional[int] = None

    @staticmethod
    def from_state(state: JobState, queue_position: Optional[int] = None) -> "JobStatusView":
        return JobStatusView(
            job_id=state.job_id,
            status=state.status,
            message=state.message,
            result_path=state.result_path,
            error=state.error,
            tos_url=state.tos_url,
            tos_bucket=state.tos_bucket,
            tos_object_key=state.tos_object_key,
            queue_position=queue_position,
        )


class JobRunner:
    def __init__(
        self,
        root_dir: Path,
        data_input_dir: Path,
        data_output_dir: Path,
        max_concurrent_jobs: int,
        suffix: str = "flashvsr",
        seed: int = 0,
        scale: float = 0.0,  # 0=原生模式：不人为降采样，原生帧直送（时域更稳）
        sparse_ratio: float = 2.0,
        kv_ratio: float = 6.0,
        noise_corr: float = 0.5,
        flow_strength: float = 0.8,  # 光流时域平滑，0=关闭
        warmup_frames: int = 8,
    ):
        self.root_dir = root_dir
        self.data_input_dir = data_input_dir
        self.data_output_dir = data_output_dir
        self.max_concurrent_jobs = max(1, max_concurrent_jobs)
        self.suffix = suffix
        self.seed = seed
        self.scale = scale
        self.sparse_ratio = sparse_ratio
        self.kv_ratio = kv_ratio
        self.noise_corr = noise_corr
        self.flow_strength = flow_strength
        self.warmup_frames = warmup_frames

        self.infer_script = self.root_dir / "infer_flashvsr_v1.1_tiny_new.py"
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_tasks: list[asyncio.Task] = []
        self._jobs: Dict[str, JobState] = {}
        self._lock = asyncio.Lock()
        self._infer_module = None
        self._resident_infer_lock = threading.Lock()
        self._pipeline_warmed = False
        self.logger = get_logger("flashvsr.runner", self.root_dir)

    def init_job(self, job_id: str) -> None:
        now = time.time()
        self._jobs[job_id] = JobState(
            job_id=job_id,
            status="queued",
            message="queued",
            created_at=now,
        )
        log_event(self.logger, "job_initialized", job_id=job_id, created_at=now)

    def fail_job(self, job_id: str, error: str) -> None:
        state = self._jobs.get(job_id)
        if not state:
            log_event(self.logger, "job_failed", job_id=job_id, error=error, note="state_not_found")
            return
        state.status = "failed"
        state.message = "failed"
        state.error = error
        state.finished_at = time.time()
        processing_ms = (
            int((state.finished_at - state.started_at) * 1000)
            if state.started_at is not None and state.finished_at is not None
            else None
        )
        log_event(
            self.logger,
            "job_failed",
            job_id=job_id,
            input_path=state.input_path,
            result_path=state.result_path,
            error=error,
            processing_ms=processing_ms,
        )
        log_banner(
            self.logger,
            f"[END] job_id={job_id} status=failed   processing_ms={processing_ms}",
            {"input_path": state.input_path or "(none)", "error": (error or "")[:500]},
        )

    def get_job(self, job_id: str) -> Optional[JobState]:
        return self._jobs.get(job_id)

    def get_queue_position(self, job_id: str) -> Optional[int]:
        state = self._jobs.get(job_id)
        if state is None or state.status != "queued":
            return None
        queued_states = [s for s in self._jobs.values() if s.status == "queued"]
        queued_states.sort(key=lambda s: s.created_at)
        for idx, s in enumerate(queued_states, start=1):
            if s.job_id == job_id:
                return idx
        return None

    async def enqueue(
        self,
        job_id: str,
        input_path: str,
        *,
        upload_to_tos: bool = False,
        tos_key_path: str = "",
        tos_object_filename: str = "",
        output_height: Optional[int] = None,
    ) -> None:
        async with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                raise ValueError(f"Unknown job_id={job_id}")
            state.input_path = input_path
            state.status = "queued"
            state.message = "queued"
            state.error = None
            state.upload_to_tos = upload_to_tos
            state.tos_key_path = tos_key_path
            state.tos_object_filename = (tos_object_filename or "").strip()
            state.tos_url = None
            state.tos_bucket = None
            state.tos_object_key = None
            state.output_height = int(output_height) if output_height is not None and output_height > 0 else None
            log_event(
                self.logger,
                "job_enqueued",
                job_id=job_id,
                input_path=input_path,
                upload_to_tos=upload_to_tos,
                tos_key_path=tos_key_path,
                tos_object_filename=state.tos_object_filename,
                output_height=state.output_height,
            )

            if not self._worker_tasks:
                for _ in range(self.max_concurrent_jobs):
                    self._worker_tasks.append(asyncio.create_task(self._worker_loop()))

        await self._queue.put(job_id)

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._run_one(job_id)
            except Exception as e:
                self.fail_job(job_id, f"{type(e).__name__}: {e}")
            finally:
                self._queue.task_done()

    def _load_infer_module(self):
        if self._infer_module is not None:
            return self._infer_module
        if not self.infer_script.exists():
            raise RuntimeError(f"infer script not found: {self.infer_script}")
        wanvsr = str(self.root_dir)
        if wanvsr not in sys.path:
            sys.path.insert(0, wanvsr)
        flashvsr_root = str(self.root_dir.parents[1])
        if flashvsr_root not in sys.path:
            sys.path.insert(0, flashvsr_root)
        spec = importlib.util.spec_from_file_location("flashvsr_tiny_infer", str(self.infer_script))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load infer module: {self.infer_script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._infer_module = mod
        return mod

    def _ensure_pipeline_warmup(self) -> None:
        if self._pipeline_warmed:
            return
        mod = self._load_infer_module()
        mod.get_pipeline()
        self._pipeline_warmed = True

    def _run_flashvsr_sync(
        self,
        input_path: str,
        output_path: str,
        output_height: Optional[int],
    ) -> None:
        mod = self._load_infer_module()
        cwd = os.getcwd()
        os.chdir(self.root_dir)
        try:
            with self._resident_infer_lock:
                mod.run_job(
                    input_path,
                    output_path,
                    output_height=output_height,
                    seed=self.seed,
                    scale=self.scale,
                    sparse_ratio=self.sparse_ratio,
                    kv_ratio=self.kv_ratio,
                    noise_corr=self.noise_corr,
                    flow_strength=self.flow_strength,
                    warmup_frames=self.warmup_frames,
                )
        finally:
            os.chdir(cwd)

    async def _run_one(self, job_id: str) -> None:
        run_t0 = time.perf_counter()
        state = self._jobs.get(job_id)
        if not state or not state.input_path:
            self.fail_job(job_id, "Missing input_path")
            return

        if not self.infer_script.exists():
            self.fail_job(job_id, f"Infer script not found: {self.infer_script}")
            return

        await run_in_threadpool(self._ensure_pipeline_warmup)

        now = time.time()
        state.status = "running"
        state.message = "running"
        state.started_at = now
        state.error = None
        log_event(
            self.logger,
            "job_started",
            job_id=job_id,
            input_path=state.input_path,
            output_height=state.output_height,
            upload_to_tos=state.upload_to_tos,
        )

        input_filename = Path(state.input_path).name
        video_name = input_filename.rsplit(".", 1)[0]
        requested_height = state.output_height
        final_out = (
            self.data_output_dir / f"{video_name}_{requested_height}p.mp4"
            if requested_height
            else self.data_output_dir / f"{video_name}_{self.suffix}.mp4"
        )

        try:
            await run_in_threadpool(
                self._run_flashvsr_sync,
                state.input_path,
                str(final_out),
                requested_height,
            )
        except Exception:
            err = traceback.format_exc()
            self.fail_job(job_id, f"inference failed:\n{err}")
            return

        if not final_out.exists():
            self.fail_job(job_id, f"inference finished but output not found: {final_out}")
            return

        state.result_path = str(final_out)

        if state.upload_to_tos and state.result_path:
            try:
                key_prefix = state.tos_key_path or tos_key_path()
                object_fn = state.tos_object_filename or Path(state.result_path).name
                info = await run_in_threadpool(
                    upload_file_to_tos,
                    state.result_path,
                    key_prefix,
                    object_filename=object_fn,
                )
                state.tos_bucket = info["bucket"]
                state.tos_object_key = info["object_key"]
                state.tos_url = info["url"]
            except Exception as e:
                self.fail_job(job_id, f"TOS upload failed: {e}")
                return

        state.status = "succeeded"
        state.message = "succeeded"
        state.finished_at = time.time()
        processing_ms = int((time.perf_counter() - run_t0) * 1000)
        log_event(
            self.logger,
            "job_succeeded",
            job_id=job_id,
            input_path=state.input_path,
            result_path=state.result_path,
            tos_url=state.tos_url,
            tos_object_key=state.tos_object_key,
            output_height=state.output_height,
            processing_ms=processing_ms,
        )
        log_banner(
            self.logger,
            f"[END] job_id={job_id} status=succeeded   processing_ms={processing_ms}",
            {
                "input_path": state.input_path or "(none)",
                "result_path": state.result_path or "(none)",
                "tos_object": state.tos_object_key or "(not uploaded)",
                "tos_url": state.tos_url or "(not uploaded)",
                "output_height": state.output_height if state.output_height is not None else "(none)",
            },
        )
