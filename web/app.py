"""FastAPI + WebSocket server for real-time multi-model webcam monitoring & uploaded video lab."""

from __future__ import annotations

import asyncio
import base64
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
    OUTPUTS_DIR,
    RESEARCH_DISCLAIMER,
    WEB_SESSIONS_DIR,
    ModelRegistry,
    UnifiedStreamProcessor,
    discover_unseen_samples,
    render_annotated_mp4,
    run_video_analysis_job,
)
from src.preprocessing import resolve_upright_rotation, rotate_frame

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
VALID_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

REGISTRY: Optional[ModelRegistry] = None
UNSEEN_SAMPLES: List[dict] = []
LAST_LIVE_CALIBRATION: Optional[dict] = None
CAL_LOCK = threading.Lock()
JOBS: Dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
SIM_SESSIONS: Dict[str, dict] = {}
SIM_LOCK = threading.Lock()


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


def _list_simulation_demos() -> List[dict]:
    """Return verified Image-Publishable=YES Subject-51 demos for real-time video simulation."""
    demos: List[dict] = []
    demo_dir = OUTPUTS_DIR / "demo_videos"
    norm_mp4 = demo_dir / "v2_demo_normal_unseen_test.mp4"
    drowsy_mp4 = demo_dir / "v2_demo_drowsy_unseen_test.mp4"
    norm_ref = str(norm_mp4) if norm_mp4.exists() else None

    if drowsy_mp4.exists():
        demos.append({
            "demo_id": "v2_demo_drowsy",
            "label": "Démo s51_10 — DROWSY (v2_demo_drowsy_unseen_test.mp4, 30s)",
            "true_class": "DROWSY",
            "duration_sec": 30.0,
            "video_path": str(drowsy_mp4),
            "paired_ref_path": norm_ref,
            "aliases": {"s51_10", "v2_demo_drowsy", "v2_demo_drowsy_unseen_test.mp4"},
        })
    if norm_mp4.exists():
        demos.append({
            "demo_id": "v2_demo_normal",
            "label": "Démo s51_0 — NORMAL (v2_demo_normal_unseen_test.mp4, 30s)",
            "true_class": "NORMAL",
            "duration_sec": 30.0,
            "video_path": str(norm_mp4),
            "paired_ref_path": norm_ref,
            "aliases": {"s51_0", "v2_demo_normal", "v2_demo_normal_unseen_test.mp4"},
        })

    # Include raw Fold-5 Subject 51 full sessions if available locally
    uta_s51_norm = next(
        (s for s in UNSEEN_SAMPLES if s.get("sample_id") == "uta_f5_s51_normal"),
        None,
    )
    uta_s51_drowsy = next(
        (s for s in UNSEEN_SAMPLES if s.get("sample_id") == "uta_f5_s51_drowsy"),
        None,
    )
    uta_norm_path = uta_s51_norm["video_path"] if uta_s51_norm and Path(uta_s51_norm["video_path"]).exists() else None
    if uta_s51_drowsy and Path(uta_s51_drowsy["video_path"]).exists():
        demos.append({
            "demo_id": "uta_f5_s51_drowsy",
            "label": f"UTA Fold 5 — {uta_s51_drowsy['label']}",
            "true_class": "DROWSY",
            "duration_sec": float(uta_s51_drowsy.get("duration_sec", 600.0)),
            "video_path": str(uta_s51_drowsy["video_path"]),
            "paired_ref_path": uta_norm_path,
            "aliases": {"uta_f5_s51_drowsy"},
        })
    if uta_s51_norm and uta_norm_path:
        demos.append({
            "demo_id": "uta_f5_s51_normal",
            "label": f"UTA Fold 5 — {uta_s51_norm['label']}",
            "true_class": "NORMAL",
            "duration_sec": float(uta_s51_norm.get("duration_sec", 600.0)),
            "video_path": uta_norm_path,
            "paired_ref_path": uta_norm_path,
            "aliases": {"uta_f5_s51_normal"},
        })
    return demos


def _resolve_sim_source(sim_id: Optional[str], demo_id: Optional[str]) -> Optional[dict]:
    if sim_id:
        with SIM_LOCK:
            entry = SIM_SESSIONS.get(sim_id)
        if entry and Path(entry["video_path"]).exists():
            return entry
    if demo_id:
        key = demo_id.strip()
        for d in _list_simulation_demos():
            if key == d["demo_id"] or key in d["aliases"]:
                if Path(d["video_path"]).exists():
                    return d
    return None


def _probe_video_meta(video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        if not cap.isOpened():
            raise ValueError("Unable to open video file.")
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(native_fps) or native_fps <= 1.0 or native_fps > 240.0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, _ = cap.read()
        if not ok:
            raise ValueError("Video file contains no readable frames.")
        duration_sec = (float(total_frames) / native_fps) if total_frames > 0 else 0.0
        return {
            "native_fps": native_fps,
            "total_frames": total_frames,
            "duration_sec": round(duration_sec, 2),
        }
    finally:
        cap.release()


def _render_sim_frame_b64(
    frame_u: np.ndarray,
    res: dict,
    time_sec: float,
    duration_sec: float,
    show_contours: bool = True,
    max_w: int = 768,
) -> str:
    fh, fw = frame_u.shape[:2]
    if fw > max_w:
        scale = max_w / float(fw)
        vis = cv2.resize(frame_u, (max_w, max(1, int(round(fh * scale)))), interpolation=cv2.INTER_AREA)
    else:
        vis = frame_u.copy()
    vh, vw = vis.shape[:2]

    gate_state = str(res.get("gate_state") or "")
    if gate_state == "HEAD_TURNED":
        box_col = (248, 140, 129)
    elif res.get("calibrating"):
        box_col = (11, 158, 245)
    elif gate_state == "WARMUP" or not res.get("buffer_ready"):
        box_col = (184, 163, 148)
    elif int(res.get("state", 0)) == 1 or gate_state == "DROWSY_ALERT":
        box_col = (68, 68, 239)
    elif gate_state == "WARNING":
        box_col = (11, 158, 245)
    elif gate_state == "TALKING_FILTERED":
        box_col = (248, 189, 56)
    else:
        box_col = (94, 197, 34)

    xyxy = res.get("xyxy_norm")
    if int(res.get("face_valid", 0)) == 1 and xyxy and len(xyxy) == 4:
        x1 = max(0, min(vw - 1, int(round(float(xyxy[0]) * vw))))
        y1 = max(0, min(vh - 1, int(round(float(xyxy[1]) * vh))))
        x2 = max(0, min(vw - 1, int(round(float(xyxy[2]) * vw))))
        y2 = max(0, min(vh - 1, int(round(float(xyxy[3]) * vh))))
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)

    contours = res.get("contours_norm")
    if show_contours and int(res.get("fm_valid", 0)) == 1 and isinstance(contours, dict):
        for key, col in (
            ("left_eye", (248, 189, 56)),
            ("right_eye", (248, 189, 56)),
            ("mouth", (11, 158, 245)),
        ):
            pts = contours.get(key)
            if pts and len(pts) >= 3:
                arr = np.array([[int(round(p[0] * vw)), int(round(p[1] * vh))] for p in pts], dtype=np.int32)
                cv2.polylines(vis, [arr], True, col, 1, cv2.LINE_AA)

    dur_txt = f"{duration_sec:.1f}s" if duration_sec > 0 else "--"
    badge_state = res.get("gate_label") or res.get("class_name") or "NORMAL"
    pill_text = f"SIM 10.0 Hz | {time_sec:.1f}s / {dur_txt} | {res.get('active_model', '')} | {badge_state}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = 0.44 if vw >= 520 else 0.36
    (tw, th), _ = cv2.getTextSize(pill_text, font, f_scale, 1)
    pad_x, pad_y = 8, 6
    cv2.rectangle(vis, (8, 8), (min(vw - 8, 8 + tw + pad_x * 2), 8 + th + pad_y * 2), (12, 16, 24), -1)
    cv2.rectangle(vis, (8, 8), (min(vw - 8, 8 + tw + pad_x * 2), 8 + th + pad_y * 2), box_col, 1)
    cv2.putText(vis, pill_text, (8 + pad_x, 8 + th + pad_y - 1), font, f_scale, (240, 244, 248), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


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
    sim_demos = [
        {
            "demo_id": d["demo_id"],
            "label": d["label"],
            "true_class": d["true_class"],
            "duration_sec": d["duration_sec"],
        }
        for d in _list_simulation_demos()
    ]
    return {
        "device": reg.device.type,
        "device_name": reg.device_name,
        "models": reg.public_specs,
        "default_model": DEFAULT_LIVE_MODEL,
        "default_safeguards": True,
        "samples": public_samples,
        "sim_demos": sim_demos,
        "has_live_calibration": has_live_cal,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@app.post("/api/simulate/upload")
async def upload_simulation_video(video: UploadFile = File(...)):
    ext = Path(video.filename or "upload.mp4").suffix.lower()
    if ext not in VALID_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported video extension '{ext}'.")
    sim_id = uuid.uuid4().hex[:12]
    sim_dir = WEB_SESSIONS_DIR / f"sim_{sim_id}"
    sim_dir.mkdir(parents=True, exist_ok=True)
    vpath = sim_dir / f"input{ext}"
    try:
        with open(vpath, "wb") as out_f:
            shutil.copyfileobj(video.file, out_f)
        meta = await asyncio.to_thread(_probe_video_meta, vpath)
    except Exception as exc:
        shutil.rmtree(sim_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Invalid video file: {exc}")

    entry = {
        "sim_id": sim_id,
        "filename": video.filename or vpath.name,
        "video_path": str(vpath),
        "paired_ref_path": None,
        "native_fps": meta["native_fps"],
        "total_frames": meta["total_frames"],
        "duration_sec": meta["duration_sec"],
    }
    with SIM_LOCK:
        SIM_SESSIONS[sim_id] = entry
    return {
        "sim_id": sim_id,
        "filename": entry["filename"],
        "duration_sec": entry["duration_sec"],
        "fps": round(entry["native_fps"], 2),
        "total_frames": entry["total_frames"],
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


@app.websocket("/ws/simulate")
async def ws_simulate(websocket: WebSocket):
    await websocket.accept()
    reg = _get_registry()

    q_sim_id = websocket.query_params.get("sim_id")
    q_demo_id = websocket.query_params.get("demo_id")
    src = _resolve_sim_source(q_sim_id, q_demo_id)
    if src is None:
        await websocket.send_json({"type": "error", "detail": "Simulation video source not found."})
        await websocket.close(code=1008)
        return

    video_path = Path(src["video_path"])
    paired_ref_raw = src.get("paired_ref_path")
    paired_ref_path = Path(paired_ref_raw) if paired_ref_raw and Path(paired_ref_raw).exists() else None

    q_model = websocket.query_params.get("model", DEFAULT_LIVE_MODEL)
    if q_model not in reg.models:
        q_model = DEFAULT_LIVE_MODEL
    try:
        q_cal = float(websocket.query_params.get("calib_seconds", "25.0"))
    except ValueError:
        q_cal = 25.0
    q_sg_raw = websocket.query_params.get("safeguards", "1").strip().lower()
    q_sg = q_sg_raw not in ("0", "false", "no", "off")
    q_cnt_raw = websocket.query_params.get("contours", "1").strip().lower()
    show_contours = q_cnt_raw not in ("0", "false", "no", "off")
    q_thr_raw = websocket.query_params.get("threshold")

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    if not cap.isOpened():
        await websocket.send_json({"type": "error", "detail": f"Unable to open simulation video: {video_path.name}"})
        await websocket.close(code=1011)
        return

    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(native_fps) or native_fps <= 1.0 or native_fps > 240.0:
        native_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = round((float(total_frames) / native_fps) if total_frames > 0 else float(src.get("duration_sec", 0.0)), 2)
    step_native = native_fps / 10.0

    try:
        upright_deg = await asyncio.to_thread(resolve_upright_rotation, video_path)
    except Exception:
        upright_deg = 0

    processor = UnifiedStreamProcessor(
        registry=reg,
        initial_model_key=q_model,
        calib_seconds=max(3.0, min(60.0, q_cal)),
        infer_every_n=10,
        enable_live_safeguards=q_sg,
    )
    if q_thr_raw is not None and str(q_thr_raw).strip() not in ("", "null", "None"):
        try:
            processor.set_threshold(float(q_thr_raw), q_model)
        except ValueError:
            pass

    cached_ref_bundle: Optional[dict] = None
    ref_attempted = False

    async def _ensure_short_clip_cal_if_needed(model_key: str) -> None:
        nonlocal cached_ref_bundle, ref_attempted
        if not bool(reg.models[model_key]["needs_cal"]) or processor.is_calibrated:
            return
        if duration_sec >= 45.0:
            return
        if paired_ref_path is not None and not ref_attempted:
            ref_attempted = True
            try:
                cached_ref_bundle = await asyncio.to_thread(
                    processor.ingest_reference_video,
                    paired_ref_path,
                    None,
                    30.0,
                )
            except Exception:
                cached_ref_bundle = None
        if cached_ref_bundle is not None:
            processor.set_calibration_bundle(cached_ref_bundle)
            return
        with CAL_LOCK:
            live_bundle = LAST_LIVE_CALIBRATION
        if live_bundle is not None:
            processor.set_calibration_bundle(live_bundle)

    await _ensure_short_clip_cal_if_needed(q_model)

    tick_idx = 0
    last_read_idx = -1
    last_fr: Optional[np.ndarray] = None
    paused = False
    eof_reached = False
    stop_requested = False

    def _state_payload() -> dict:
        mk = processor.active_model_key
        return {
            "type": "state",
            "source": "simulate",
            "active_model": mk,
            "threshold": processor.model_thresholds[mk],
            "calibrating": processor.calibrating,
            "is_calibrated": processor.is_calibrated,
            "safeguards_enabled": processor.enable_live_safeguards,
            "contours_enabled": show_contours,
            "paused": paused,
            "eof": eof_reached,
            "time_sec": round(tick_idx / 10.0, 2),
            "duration_sec": duration_sec,
        }

    def _seek_to_start() -> None:
        nonlocal tick_idx, last_read_idx, last_fr, eof_reached
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        tick_idx = 0
        last_read_idx = -1
        last_fr = None
        eof_reached = False
        needs_c = bool(reg.models[processor.active_model_key]["needs_cal"]) and not processor.is_calibrated
        processor.reset_stream(start_calibration=needs_c)

    def _read_tick_frame(target_f_idx: int) -> Optional[np.ndarray]:
        nonlocal last_read_idx, last_fr
        if total_frames > 0 and target_f_idx >= total_frames:
            return None
        if target_f_idx != last_read_idx:
            while last_read_idx < target_f_idx:
                ret, fr = cap.read()
                if not ret or fr is None:
                    return None
                last_read_idx += 1
                last_fr = fr
        if last_fr is None:
            return None
        return rotate_frame(last_fr, upright_deg)

    def _step_and_render(target_f_idx: int, cur_tick: int, cur_time_sec: float) -> Optional[tuple]:
        frame_u = _read_tick_frame(target_f_idx)
        if frame_u is None:
            return None
        res = processor.process_frame_10hz(frame_u, cur_tick, None, True)
        frame_b64 = _render_sim_frame_b64(frame_u, res, cur_time_sec, duration_sec, show_contours=show_contours)
        return res, frame_b64

    async def _handle_ws_msg(msg: dict) -> bool:
        nonlocal paused, show_contours, stop_requested
        if msg.get("type") == "websocket.disconnect":
            stop_requested = True
            return False
        raw_txt = msg.get("text")
        if raw_txt is None:
            return True
        try:
            cmd = json.loads(raw_txt)
        except json.JSONDecodeError:
            return True
        action = cmd.get("action")
        if action == "pause":
            paused = True
            await websocket.send_json(_state_payload())
        elif action == "resume":
            if eof_reached:
                _seek_to_start()
                await _ensure_short_clip_cal_if_needed(processor.active_model_key)
            paused = False
            await websocket.send_json(_state_payload())
        elif action in ("restart", "reset"):
            _seek_to_start()
            await _ensure_short_clip_cal_if_needed(processor.active_model_key)
            paused = False
            await websocket.send_json(_state_payload())
        elif action == "stop":
            stop_requested = True
            await websocket.send_json({"type": "stopped", "source": "simulate", "time_sec": round(tick_idx / 10.0, 2)})
            return False
        elif action == "set_model":
            mk = str(cmd.get("model_key", ""))
            if mk in reg.models:
                processor.switch_model(mk)
                await _ensure_short_clip_cal_if_needed(mk)
                await websocket.send_json(_state_payload())
        elif action == "set_threshold":
            processor.set_threshold(float(cmd.get("threshold", 0.50)), cmd.get("model_key"))
            await websocket.send_json(_state_payload())
        elif action == "set_safeguards":
            processor.set_safeguards(bool(cmd.get("enabled", True)))
            await websocket.send_json(_state_payload())
        elif action == "set_contours":
            show_contours = bool(cmd.get("enabled", True))
            await websocket.send_json(_state_payload())
        elif action == "start_calibration":
            csec = float(cmd.get("calib_seconds", 25.0))
            processor.start_calibration(target_ticks=int(round(max(3.0, min(60.0, csec)) * 10.0)))
            await websocket.send_json(_state_payload())
        elif action == "ping":
            await websocket.send_json({"type": "pong"})
        return True

    await websocket.send_json({
        "type": "ready",
        "source": "simulate",
        "active_model": processor.active_model_key,
        "threshold": processor.model_thresholds[processor.active_model_key],
        "calibrating": processor.calibrating,
        "is_calibrated": processor.is_calibrated,
        "safeguards_enabled": processor.enable_live_safeguards,
        "contours_enabled": show_contours,
        "duration_sec": duration_sec,
        "native_fps": round(native_fps, 2),
        "total_frames": total_frames,
    })

    # Persistent receiver task avoids cancelling websocket.receive() mid-await during pacing sleeps
    recv_task: Optional[asyncio.Task] = asyncio.create_task(websocket.receive())
    next_tick_t = time.perf_counter()

    try:
        while not stop_requested:
            if paused:
                if recv_task is None:
                    recv_task = asyncio.create_task(websocket.receive())
                msg = await recv_task
                recv_task = None
                keep_going = await _handle_ws_msg(msg)
                if not keep_going:
                    break
                if not paused:
                    next_tick_t = time.perf_counter()
                continue

            # Drain any immediately ready control messages before stepping frame
            while recv_task is not None and recv_task.done():
                msg = recv_task.result()
                recv_task = None
                keep_going = await _handle_ws_msg(msg)
                if not keep_going:
                    break
                if paused:
                    break
                recv_task = asyncio.create_task(websocket.receive())

            if stop_requested:
                break
            if paused:
                continue

            target_f_idx = int(round(tick_idx * step_native))
            cur_time_sec = round(tick_idx / 10.0, 2)
            try:
                out = await asyncio.to_thread(_step_and_render, target_f_idx, tick_idx, cur_time_sec)
            except Exception as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
                break

            if out is None:
                eof_reached = True
                paused = True
                await websocket.send_json({
                    "type": "eof",
                    "source": "simulate",
                    "time_sec": round(tick_idx / 10.0, 2),
                    "duration_sec": duration_sec,
                    "total_ticks": tick_idx,
                })
                continue

            res, frame_b64 = out
            tick_idx += 1
            progress = min(1.0, (tick_idx / 10.0) / duration_sec) if duration_sec > 0 else 0.0
            payload = {
                "type": "telemetry",
                "source": "simulate",
                "frame_b64": frame_b64,
                "time_sec": cur_time_sec,
                "duration_sec": duration_sec,
                "progress": round(progress, 4),
                "paused": False,
                "p_raw": res.get("raw_prob"),
                "p_smooth": res.get("smoothed_prob"),
                "ear": res.get("ear_mean"),
                "pose": {
                    "yaw_deg": res.get("yaw_deg"),
                    "pitch_deg": res.get("pitch_deg"),
                },
                "alert_state": res.get("class_name"),
                **res,
            }
            await websocket.send_json(payload)

            # Real-time 10.0 Hz wall-clock pacing interruptible by incoming WS commands
            next_tick_t += 0.10
            now = time.perf_counter()
            if next_tick_t < now - 0.25:
                next_tick_t = now
            wait_sec = next_tick_t - now
            if wait_sec > 0.002:
                if recv_task is None:
                    recv_task = asyncio.create_task(websocket.receive())
                done, _ = await asyncio.wait({recv_task}, timeout=wait_sec)
                if done:
                    msg = recv_task.result()
                    recv_task = None
                    keep_going = await _handle_ws_msg(msg)
                    if not keep_going:
                        break
    except WebSocketDisconnect:
        pass
    finally:
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
            try:
                await recv_task
            except (asyncio.CancelledError, WebSocketDisconnect, Exception):
                pass
        cap.release()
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
