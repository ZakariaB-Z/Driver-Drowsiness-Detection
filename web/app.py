"""FastAPI + WebSocket server for real-time multi-model webcam monitoring & uploaded video lab."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .engine import (
    DEFAULT_LIVE_MODEL,
    RESEARCH_DISCLAIMER,
    WEB_SESSIONS_DIR,
    ModelRegistry,
    UnifiedStreamProcessor,
    discover_unseen_samples,
    render_annotated_mp4,
    run_video_analysis_job,
)

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
VALID_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

REGISTRY: Optional[ModelRegistry] = None
UNSEEN_SAMPLES: List[dict] = []
LAST_LIVE_CALIBRATION: Optional[dict] = None
CAL_LOCK = threading.Lock()
JOBS: Dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _cleanup_old_sessions(max_age_sec: float = 86400.0) -> None:
    now = time.time()
    for p in WEB_SESSIONS_DIR.iterdir():
        if p.is_dir():
            try:
                if (now - p.stat().st_mtime) > max_age_sec:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global REGISTRY, UNSEEN_SAMPLES
    _cleanup_old_sessions()
    REGISTRY = ModelRegistry()
    UNSEEN_SAMPLES = discover_unseen_samples()
    yield


app = FastAPI(title="Driver Drowsiness Detection Web Cockpit (V1-V4)", lifespan=lifespan)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_registry() -> ModelRegistry:
    if REGISTRY is None:
        raise HTTPException(status_code=503, detail="Model registry is still initializing.")
    return REGISTRY


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/config")
async def get_config():
    reg = _get_registry()
    with CAL_LOCK:
        has_live_cal = LAST_LIVE_CALIBRATION is not None
    public_samples = [
        {
            "sample_id": s["sample_id"],
            "label": s["label"],
            "domain": s["domain"],
            "true_class": s["true_class"],
            "duration_sec": s["duration_sec"],
            "has_paired_ref": bool(s.get("paired_ref_path")),
            "recommended_model": s["recommended_model"],
        }
        for s in UNSEEN_SAMPLES
    ]
    return {
        "device": reg.device.type,
        "device_name": reg.device_name,
        "models": reg.public_specs,
        "default_model": DEFAULT_LIVE_MODEL,
        "default_safeguards": True,
        "samples": public_samples,
        "has_live_calibration": has_live_cal,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    global LAST_LIVE_CALIBRATION
    await websocket.accept()
    reg = _get_registry()

    q_model = websocket.query_params.get("model", DEFAULT_LIVE_MODEL)
    if q_model not in reg.models:
        q_model = DEFAULT_LIVE_MODEL
    q_cal = float(websocket.query_params.get("calib_seconds", "25.0"))
    q_sg_raw = websocket.query_params.get("safeguards", "1").strip().lower()
    q_sg = q_sg_raw not in ("0", "false", "no", "off")

    processor = UnifiedStreamProcessor(
        registry=reg,
        initial_model_key=q_model,
        calib_seconds=max(3.0, min(60.0, q_cal)),
        infer_every_n=10,
        enable_live_safeguards=q_sg,
    )
    tick_idx = 0
    await websocket.send_json({
        "type": "ready",
        "active_model": processor.active_model_key,
        "threshold": processor.model_thresholds[processor.active_model_key],
        "calibrating": processor.calibrating,
        "is_calibrated": processor.is_calibrated,
        "safeguards_enabled": processor.enable_live_safeguards,
    })

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("bytes") is not None:
                arr = np.frombuffer(msg["bytes"], dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    await websocket.send_json({"type": "ack"})
                    continue
                try:
                    res = await asyncio.to_thread(
                        processor.process_frame_10hz,
                        frame,
                        tick_idx,
                        None,
                        True,
                    )
                except Exception as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)})
                    continue
                tick_idx += 1
                if res.get("just_finished_cal"):
                    bundle = processor.get_calibration_bundle()
                    if bundle is not None:
                        with CAL_LOCK:
                            LAST_LIVE_CALIBRATION = bundle
                await websocket.send_json({"type": "telemetry", **res})

            elif msg.get("text") is not None:
                try:
                    cmd = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                action = cmd.get("action")
                if action == "set_model":
                    mk = str(cmd.get("model_key", ""))
                    if mk in reg.models:
                        processor.switch_model(mk)
                        await websocket.send_json({
                            "type": "state",
                            "active_model": processor.active_model_key,
                            "threshold": processor.model_thresholds[mk],
                            "calibrating": processor.calibrating,
                            "is_calibrated": processor.is_calibrated,
                            "safeguards_enabled": processor.enable_live_safeguards,
                        })
                elif action == "set_threshold":
                    thr = processor.set_threshold(float(cmd.get("threshold", 0.50)), cmd.get("model_key"))
                    await websocket.send_json({
                        "type": "state",
                        "active_model": processor.active_model_key,
                        "threshold": thr,
                        "calibrating": processor.calibrating,
                        "is_calibrated": processor.is_calibrated,
                        "safeguards_enabled": processor.enable_live_safeguards,
                    })
                elif action == "set_safeguards":
                    sg_on = processor.set_safeguards(bool(cmd.get("enabled", True)))
                    await websocket.send_json({
                        "type": "state",
                        "active_model": processor.active_model_key,
                        "threshold": processor.model_thresholds[processor.active_model_key],
                        "calibrating": processor.calibrating,
                        "is_calibrated": processor.is_calibrated,
                        "safeguards_enabled": sg_on,
                    })
                elif action == "start_calibration":
                    csec = float(cmd.get("calib_seconds", 25.0))
                    processor.start_calibration(target_ticks=int(round(max(3.0, min(60.0, csec)) * 10.0)))
                    await websocket.send_json({
                        "type": "state",
                        "active_model": processor.active_model_key,
                        "threshold": processor.model_thresholds[processor.active_model_key],
                        "calibrating": True,
                        "is_calibrated": False,
                        "safeguards_enabled": processor.enable_live_safeguards,
                    })
                elif action == "reset":
                    needs_c = bool(reg.models[processor.active_model_key]["needs_cal"])
                    processor.reset_stream(start_calibration=needs_c)
                    tick_idx = 0
                    await websocket.send_json({
                        "type": "state",
                        "active_model": processor.active_model_key,
                        "threshold": processor.model_thresholds[processor.active_model_key],
                        "calibrating": processor.calibrating,
                        "is_calibrated": False,
                        "safeguards_enabled": processor.enable_live_safeguards,
                    })
                elif action == "ping":
                    await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        if processor.is_calibrated:
            bundle = processor.get_calibration_bundle()
            if bundle is not None:
                with CAL_LOCK:
                    LAST_LIVE_CALIBRATION = bundle
        processor.close()


@app.post("/api/upload")
async def upload_and_analyze(
    video: Optional[UploadFile] = File(None),
    ref_video: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    primary_model: str = Form(DEFAULT_LIVE_MODEL),
    compare_models: str = Form("[]"),
    threshold: Optional[str] = Form(None),
    calib_mode: str = Form("auto"),
    use_sample_paired_ref: bool = Form(True),
    enable_safeguards: bool = Form(True),
):
    reg = _get_registry()
    if primary_model not in reg.models:
        raise HTTPException(status_code=400, detail=f"Unknown primary_model '{primary_model}'.")

    try:
        cmp_list = json.loads(compare_models) if compare_models else []
        if not isinstance(cmp_list, list):
            cmp_list = []
    except json.JSONDecodeError:
        cmp_list = []

    thr_val: Optional[float] = None
    if threshold is not None and str(threshold).strip() not in ("", "null", "None"):
        thr_val = float(threshold)

    job_id = uuid.uuid4().hex[:12]
    job_dir = WEB_SESSIONS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path: Optional[Path] = None
    ref_path: Optional[Path] = None

    if sample_id:
        sample = next((s for s in UNSEEN_SAMPLES if s["sample_id"] == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'.")
        video_path = Path(sample["video_path"])
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Sample video missing from disk.")
        if use_sample_paired_ref and sample.get("paired_ref_path"):
            cand_ref = Path(sample["paired_ref_path"])
            if cand_ref.exists():
                ref_path = cand_ref
    elif video is not None:
        ext = Path(video.filename or "upload.mp4").suffix.lower()
        if ext not in VALID_VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported video extension '{ext}'.")
        video_path = job_dir / f"input{ext}"
        with open(video_path, "wb") as out_f:
            shutil.copyfileobj(video.file, out_f)
    else:
        raise HTTPException(status_code=400, detail="Provide either a video upload or a sample_id.")

    if ref_video is not None and (ref_video.filename or "").strip():
        rext = Path(ref_video.filename or "ref.mp4").suffix.lower()
        if rext not in VALID_VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported reference video extension '{rext}'.")
        ref_path = job_dir / f"ref{rext}"
        with open(ref_path, "wb") as rf:
            shutil.copyfileobj(ref_video.file, rf)

    with CAL_LOCK:
        live_bundle = LAST_LIVE_CALIBRATION

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress": 0.0,
            "message": "Queued...",
            "error": None,
            "video_path": str(video_path),
            "job_dir": str(job_dir),
            "result": None,
        }

    def _worker() -> None:
        def _prog(pct: float, msg: str) -> None:
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]["progress"] = round(float(pct), 4)
                    JOBS[job_id]["message"] = msg

        try:
            res = run_video_analysis_job(
                registry=reg,
                job_dir=job_dir,
                video_path=video_path,
                primary_model=primary_model,
                compare_models=[str(m) for m in cmp_list],
                threshold=thr_val,
                calib_mode=calib_mode,
                ref_video_path=ref_path,
                live_cal_bundle=live_bundle,
                progress_cb=_prog,
                enable_live_safeguards=bool(enable_safeguards),
            )
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "done"
                JOBS[job_id]["progress"] = 1.0
                JOBS[job_id]["message"] = "Completed."
                JOBS[job_id]["result"] = res
        except Exception as exc:
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "error"
                JOBS[job_id]["error"] = str(exc)
                JOBS[job_id]["message"] = f"Failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse({"job_id": job_id})


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "error": job["error"],
            "result": job["result"],
        }


@app.get("/api/jobs/{job_id}/video")
async def get_job_video(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    vpath = Path(job["video_path"])
    if not vpath.exists():
        raise HTTPException(status_code=404, detail="Video file not found.")
    media_type, _ = mimetypes.guess_type(str(vpath))
    return FileResponse(str(vpath), media_type=media_type or "video/mp4")


@app.get("/api/jobs/{job_id}/export_csv")
async def export_job_csv(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job["status"] != "done":
        raise HTTPException(status_code=404, detail="Completed job not found.")
    csv_path = Path(job["job_dir"]) / "timeline.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="CSV report missing.")
    return FileResponse(str(csv_path), media_type="text/csv", filename=f"drowsiness_timeline_{job_id}.csv")


@app.get("/api/jobs/{job_id}/export_mp4")
async def export_job_mp4(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job["status"] != "done":
        raise HTTPException(status_code=404, detail="Completed job not found.")
    out_mp4 = await asyncio.to_thread(
        render_annotated_mp4,
        Path(job["job_dir"]),
        Path(job["video_path"]),
    )
    return FileResponse(str(out_mp4), media_type="video/mp4", filename=f"drowsiness_annotated_{job_id}.mp4")
