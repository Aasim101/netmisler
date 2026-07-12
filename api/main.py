"""
NOVA REST API
FastAPI application with sync and async video analysis endpoints.
"""

from __future__ import annotations
import os
import uuid
import asyncio
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel

app = FastAPI(
    title="NOVA API",
    description="Neuro-Operational Video Agent — TEKNOFEST 2026",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

UPLOAD_DIR = Path("/tmp/nova_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# In-memory job store (use Redis for multi-worker production)
_jobs: dict[str, dict] = {}

# Pipeline (lazy init on first request)
_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        import yaml
        from nova.pipeline import NOVAPipeline
        from nova.config.hardware import apply_hardware_profile
        with open("config/default.yaml") as f:
            config = yaml.safe_load(f)
        # Same auto-detection as the CLI (main.py): GPU+vLLM, CPU+Ollama,
        # or neither (deterministic pipeline only). Override with
        # NOVA_MODE=full|medium|lightweight if auto-detect picks wrong.
        config = apply_hardware_profile(config)
        _pipeline = NOVAPipeline(config)
    return _pipeline


# ── Health ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status":  "healthy",
        "service": "NOVA",
        "version": "1.0.0",
        "mode":    os.environ.get("NOVA_MODE", "full"),
    }


# ── Async analyze (returns job_id immediately) ────────────────────────

@app.post("/analyze")
async def analyze_async(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    video_id: Optional[str] = Form(None),
):
    """Submit video for background processing. Poll /status/{job_id}."""
    ext = Path(video.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {ext}. Use {ALLOWED_EXTS}",
        )

    job_id    = video_id or str(uuid.uuid4())[:12]
    vid_path  = UPLOAD_DIR / f"{job_id}{ext}"

    async with aiofiles.open(vid_path, "wb") as f:
        content = await video.read()
        await f.write(content)

    _jobs[job_id] = {
        "status":   "queued",
        "video_id": job_id,
        "filename": video.filename,
        "result":   None,
        "error":    None,
    }

    background_tasks.add_task(_run_job, job_id, str(vid_path))

    return JSONResponse({
        "job_id":  job_id,
        "status":  "queued",
        "message": f"Kuyruğa alındı. /status/{job_id} adresini kontrol edin.",
    })


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    """Check job status. Returns full result when status='complete'."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    job = _jobs[job_id]
    if job["status"] == "complete":
        return JSONResponse(job["result"])
    elif job["status"] == "error":
        raise HTTPException(status_code=500, detail=job["error"])
    return JSONResponse({"job_id": job_id, "status": job["status"]})


# ── Synchronous analyze (waits for completion) ────────────────────────

@app.post("/analyze/sync")
async def analyze_sync(video: UploadFile = File(...)):
    """Synchronous analysis. Blocks until complete. Best for short videos (<3 min)."""
    ext = Path(video.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {ext}")

    job_id   = str(uuid.uuid4())[:8]
    vid_path = UPLOAD_DIR / f"{job_id}{ext}"

    try:
        async with aiofiles.open(vid_path, "wb") as f:
            await f.write(await video.read())

        pipeline = _get_pipeline()
        loop     = asyncio.get_event_loop()
        result   = await loop.run_in_executor(
            None, pipeline.process, str(vid_path), job_id
        )
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        vid_path.unlink(missing_ok=True)


# ── Jobs list ─────────────────────────────────────────────────────────

@app.get("/jobs")
async def list_jobs():
    return JSONResponse({
        jid: {k: v for k, v in info.items() if k != "result"}
        for jid, info in _jobs.items()
    })


# ── Background task ───────────────────────────────────────────────────

async def _run_job(job_id: str, video_path: str):
    _jobs[job_id]["status"] = "processing"
    try:
        pipeline = _get_pipeline()
        loop     = asyncio.get_event_loop()
        result   = await loop.run_in_executor(
            None, pipeline.process, video_path, job_id
        )
        _jobs[job_id]["status"] = "complete"
        _jobs[job_id]["result"] = result
    except Exception as exc:
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"]  = str(exc)
    finally:
        Path(video_path).unlink(missing_ok=True)
