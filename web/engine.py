"""Unified multi-model inference engine, MediaPipe stream processor, batch video analyzer, and MP4/CSV exporter."""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Ensure Conda / Torch native DLL directories resolve cleanly regardless of launcher PATH
_ENV_ROOT = Path(sys.executable).resolve().parent
for _dll_dir in (
    _ENV_ROOT,
    _ENV_ROOT / "Library" / "bin",
    _ENV_ROOT / "Scripts",
    _ENV_ROOT / "Lib" / "site-packages" / "torch" / "lib",
):
    if _dll_dir.exists():
        os.environ["PATH"] = f"{_dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(_dll_dir))
            except OSError:
                pass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Guard against MediaPipe optional-doc import touching incompatible TensorFlow builds
sys.modules.setdefault("tensorflow", None)

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch

from src.models import GrayResNet18_BiGRU_Attn
from src.preprocessing import resolve_upright_rotation, rotate_frame

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data"
WEB_SESSIONS_DIR = OUTPUTS_DIR / "web_sessions"
WEB_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

RESEARCH_DISCLAIMER = (
    "Academic Research Prototype Disclaimer: All 9 models (V4, V3-C, V2, V3-B, V1) are "
    "research prototypes evaluated on UTA-RLDD and SUST-DDD (NORMAL vs. DROWSY). They are NOT "
    "certified automotive safety systems and must never be used as standalone safety controls in real vehicles."
)

DEFAULT_LIVE_MODEL = "V4-ZeroCal"
MIN_WARMUP_TICKS = 50  # 5.0 s mandatory cold-start warmup at 10.0 Hz
POSE_YAW_MAX_DEG = 22.0
POSE_PITCH_MAX_DEG = 20.0
YAWN_MAR_THRESHOLD = 0.58
YAWN_MIN_HOLD_SEC = 1.5
SUSTAINED_ALERT_SEC = 2.8
WARNING_MIN_SEC = 1.0
CLEAR_RECOVERY_SEC = 1.0
RELEASE_DROWSY_TO_WARN_SEC = 0.5
RELEASE_MARGIN = 0.06
EMA_TAU_UP_SEC = 1.2
EMA_TAU_DOWN_SEC = 1.4
MAX_RISE_PER_SEC = 0.20
MAX_FALL_PER_SEC = 0.18
RECOVERY_STREAK_MIN_SEC = 1.5
RECOVERY_TARGET_FLOOR = 0.15

GATE_LABELS = {
    "WARMUP": "WARMING UP",
    "NORMAL": "NORMAL",
    "HEAD_TURNED": "HEAD TURNED / LOOKING AWAY",
    "TALKING_FILTERED": "TALKING FILTERED",
    "WARNING": "WARNING",
    "DROWSY_ALERT": "DROWSY ALERT",
}
GATE_HEAD_TURNED_BANNER = "LOOKING AWAY / HEAD TURNED (Tracking Paused)"
GATE_TALKING_BANNER = "NORMAL STATE: Talking detected (mouth motion filtered)."

ALERT_BANNERS = {
    0: "NORMAL STATE: No signs of drowsiness detected.",
    1: "WARNING: DROWSINESS DETECTED! Please stop driving in a safe place and take a rest.",
}
CLASS_NAMES = {0: "NORMAL", 1: "DROWSY"}

L_EYE_IDX = [33, 160, 158, 133, 153, 144]
R_EYE_IDX = [362, 385, 387, 263, 373, 380]
L_EYE_BOX_IDX = [33, 133, 159, 145, 160, 153, 70, 105]
R_EYE_BOX_IDX = [362, 263, 386, 374, 385, 373, 300, 334]
MOUTH_V_PAIRS = [(13, 14), (81, 178), (311, 402)]
MOUTH_H_PAIR = (78, 308)
MOUTH_BOX_IDX = [61, 291, 0, 17, 78, 308, 13, 14]
MOUTH_CONTOUR_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


def _ear(pts: np.ndarray, idx: List[int]) -> float:
    p1, p2, p3, p4, p5, p6 = [pts[i, :2] for i in idx]
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * np.linalg.norm(p1 - p4) + 1e-6))


def _estimate_head_pose_deg(
    pts: np.ndarray,
    roi_size: int = 160,
    yaw_ratio: float = 0.0,
    pitch_ratio: float = 0.35,
) -> Tuple[float, float]:
    """Monotonic, wrap-free head yaw/pitch estimate in degrees from MediaPipe FaceMesh landmarks."""
    if pts is not None and len(pts) >= 387:
        el_m = 0.5 * (pts[33, :2] + pts[133, :2])
        er_m = 0.5 * (pts[362, :2] + pts[263, :2])
        e_mid = 0.5 * (el_m + er_m)
        m_mid = 0.5 * (pts[61, :2] + pts[291, :2])
        inter_oc = float(np.linalg.norm(er_m - el_m)) + 1e-6
        em_h = float(np.linalg.norm(m_mid - e_mid)) + 1e-6
        yaw_deg = float(np.clip(((pts[1, 0] - e_mid[0]) / inter_oc) * 55.0, -75.0, 75.0))
        nose_y_rel = float((pts[1, 1] - e_mid[1]) / em_h)
        pitch_deg = float(np.clip((nose_y_rel - 0.38) * 85.0, -75.0, 75.0))
        return yaw_deg, pitch_deg
    yaw_deg = float(np.clip(yaw_ratio * 55.0, -75.0, 75.0))
    pitch_deg = float(np.clip((pitch_ratio - 0.35) * 145.0, -75.0, 75.0))
    return yaw_deg, pitch_deg


class TalkingYawnFilter:
    """Distinguishes rapid talking mouth oscillation from sustained yawning while keeping eye closures unblocked."""

    def __init__(
        self,
        win_ticks: int = 25,
        yawn_mar_thr: float = YAWN_MAR_THRESHOLD,
        yawn_min_hold_sec: float = YAWN_MIN_HOLD_SEC,
        dt_sec: float = 0.1,
    ) -> None:
        self.win_ticks = int(win_ticks)
        self.yawn_mar_thr = float(yawn_mar_thr)
        self.yawn_min_hold_sec = float(yawn_min_hold_sec)
        self.dt_sec = float(dt_sec)
        self.reset()

    def reset(self) -> None:
        self.mar_win: deque = deque(maxlen=self.win_ticks)
        self.quiet_mar_hist: deque = deque(maxlen=300)
        self.quiet_mc_hist: deque = deque(maxlen=300)
        self.yawn_hold_sec: float = 0.0
        self.talking_hold_ticks: int = 0
        self.eye_closure_hold_sec: float = 0.0

    def update(
        self,
        mar: float,
        mouth_dark_cavity: float,
        max_ear: float,
        rel_ear: float,
        perclos_15s: float,
    ) -> Tuple[bool, bool, float, float]:
        mar = float(mar)
        mouth_dark_cavity = float(mouth_dark_cavity)
        self.mar_win.append(mar)
        self.quiet_mar_hist.append(mar)
        self.quiet_mc_hist.append(mouth_dark_cavity)

        if mar >= self.yawn_mar_thr:
            self.yawn_hold_sec = min(10.0, self.yawn_hold_sec + self.dt_sec)
        else:
            self.yawn_hold_sec = 0.0
        is_yawning = self.yawn_hold_sec >= self.yawn_min_hold_sec

        if max_ear < 0.22 or rel_ear < 0.72:
            self.eye_closure_hold_sec = min(10.0, self.eye_closure_hold_sec + self.dt_sec)
        else:
            self.eye_closure_hold_sec = max(0.0, self.eye_closure_hold_sec - 2.0 * self.dt_sec)
        eyes_open_normal = (self.eye_closure_hold_sec < 1.0) and not (
            perclos_15s >= 0.35 and rel_ear < 0.78 and max_ear < 0.24
        )

        talking_now = False
        if len(self.mar_win) >= 10:
            m = np.asarray(self.mar_win, dtype=np.float32)
            dm = np.diff(m)
            mean_abs_dmar_s = float(np.mean(np.abs(dm)) * (1.0 / self.dt_sec))
            mar_range = float(np.max(m) - np.min(m))
            sig = np.sign(dm[np.abs(dm) >= 0.015])
            reversals = int(np.sum(sig[1:] * sig[:-1] < 0)) if len(sig) >= 2 else 0
            talking_now = (
                (not is_yawning)
                and (self.yawn_hold_sec < 0.8)
                and (mar_range >= 0.08)
                and (reversals >= 3)
                and (mean_abs_dmar_s >= 0.25)
            )

        if is_yawning:
            self.talking_hold_ticks = 0
        elif talking_now:
            self.talking_hold_ticks = 8
        else:
            self.talking_hold_ticks = max(0, self.talking_hold_ticks - 1)

        is_talking = (self.talking_hold_ticks > 0) and (not is_yawning)
        talking_filtered = is_talking and eyes_open_normal
        quiet_mar_ref = min(0.10, float(np.percentile(np.asarray(self.quiet_mar_hist, dtype=np.float32), 20)))
        quiet_mc_ref = min(0.08, float(np.percentile(np.asarray(self.quiet_mc_hist, dtype=np.float32), 20)))
        return talking_filtered, is_yawning, quiet_mar_ref, quiet_mc_ref


def _crop_patch_u8(gray: np.ndarray, xy_pts: np.ndarray, pad_x: float, pad_y: float, out_wh: Tuple[int, int]) -> np.ndarray:
    h, w = gray.shape
    x1 = max(0, int(np.floor(xy_pts[:, 0].min() - pad_x)))
    x2 = min(w, int(np.ceil(xy_pts[:, 0].max() + pad_x)))
    y1 = max(0, int(np.floor(xy_pts[:, 1].min() - pad_y)))
    y2 = min(h, int(np.ceil(xy_pts[:, 1].max() + pad_y)))
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        patch = gray[int(0.25 * h) : int(0.55 * h), int(0.25 * w) : int(0.75 * w)]
    else:
        patch = gray[y1:y2, x1:x2]
    return cv2.resize(patch, out_wh, interpolation=cv2.INTER_AREA)


def _normalize_patch_f32(arr_u8: np.ndarray) -> np.ndarray:
    x = arr_u8.astype(np.float32)
    return np.clip((x - float(x.mean())) / max(float(x.std()), 8.0), -4.0, 4.0).astype(np.float32)


def _to_attn_30(attn_tensor: torch.Tensor) -> List[float]:
    arr = attn_tensor.detach().float().cpu().numpy().reshape(-1)
    if arr.size == 300:
        bins = arr.reshape(30, 10).sum(axis=1)
    elif arr.size == 30:
        # V1 operates on a 3.0s (30-frame) window mapped onto the rightmost 3 seconds [-3s..0s]
        bins = np.zeros((30,), dtype=np.float32)
        bins[27] = float(arr[0:10].sum())
        bins[28] = float(arr[10:20].sum())
        bins[29] = float(arr[20:30].sum())
    else:
        bins = np.interp(np.linspace(0, 1, 30), np.linspace(0, 1, max(1, arr.size)), arr)
    s = float(bins.sum())
    if s > 1e-8:
        bins = bins / s
    return [round(float(v), 5) for v in bins]


def encode_insets_b64(roi_gray: np.ndarray, eyes_u8: np.ndarray, mouth_u8: np.ndarray) -> Dict[str, str]:
    ok_r, buf_r = cv2.imencode(".jpg", roi_gray, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    ok_e, buf_e = cv2.imencode(".png", eyes_u8)
    ok_m, buf_m = cv2.imencode(".png", mouth_u8)
    return {
        "roi_b64": f"data:image/jpeg;base64,{base64.b64encode(buf_r.tobytes()).decode('ascii')}" if ok_r else "",
        "eyes_b64": f"data:image/png;base64,{base64.b64encode(buf_e.tobytes()).decode('ascii')}" if ok_e else "",
        "mouth_b64": f"data:image/png;base64,{base64.b64encode(buf_m.tobytes()).decode('ascii')}" if ok_m else "",
    }


class V2AlertSmoother:
    """EMA probability smoother + asymmetric hysteresis + optional 3.5s sustained DMS safeguards."""

    def __init__(
        self,
        threshold: float,
        ema_alpha: float = 0.40,
        consec_trigger: int = 3,
        consec_clear: int = 2,
        hysteresis_margin: float = 0.05,
        sustain_trigger_sec: float = SUSTAINED_ALERT_SEC,
        warning_min_sec: float = WARNING_MIN_SEC,
        clear_recovery_sec: float = CLEAR_RECOVERY_SEC,
    ) -> None:
        self.threshold = float(threshold)
        self.ema_alpha = float(ema_alpha)
        self.consec_trigger = int(consec_trigger)
        self.consec_clear = int(consec_clear)
        self.hysteresis_margin = float(hysteresis_margin)
        self.sustain_trigger_sec = float(sustain_trigger_sec)
        self.warning_min_sec = float(warning_min_sec)
        self.clear_recovery_sec = float(clear_recovery_sec)
        self.reset()

    def set_threshold(self, threshold: float) -> None:
        self.threshold = float(np.clip(round(float(threshold), 4), 0.05, 0.95))

    def reset(self) -> None:
        self.ema_prob: Optional[float] = None
        self.last_raw_prob: Optional[float] = None
        self.last_eff_raw: Optional[float] = None
        self.state: int = 0
        self.state_level: int = 0  # 0=NORMAL, 1=WARNING, 2=DROWSY_ALERT
        self.high_streak: int = 0
        self.low_streak: int = 0
        self.sustain_sec: float = 0.0
        self.clear_sec: float = 0.0
        self.normal_recovery_streak_s: float = 0.0
        self.closed_eye_hold_s: float = 0.0
        self.recent_peak_raw: float = 0.0
        self.recent_max_ear_win: deque = deque(maxlen=25)

    def update(self, raw_prob: float) -> dict:
        raw_prob = float(raw_prob)
        self.last_raw_prob = raw_prob
        self.ema_prob = raw_prob if self.ema_prob is None else (
            self.ema_alpha * raw_prob + (1.0 - self.ema_alpha) * self.ema_prob
        )
        clear_thr = max(0.0, self.threshold - min(self.hysteresis_margin, 0.25 * self.threshold))
        if self.ema_prob >= self.threshold:
            self.high_streak += 1
            self.low_streak = 0
        elif self.ema_prob < clear_thr:
            self.low_streak += 1
            self.high_streak = 0
        else:
            self.high_streak = 0
            self.low_streak = 0

        if self.state == 0 and self.high_streak >= self.consec_trigger:
            self.state = 1
        elif self.state == 1 and self.low_streak >= self.consec_clear:
            self.state = 0

        gate_state = "DROWSY_ALERT" if self.state == 1 else "NORMAL"
        return {
            "raw_prob": raw_prob,
            "smoothed_prob": float(self.ema_prob),
            "state": int(self.state),
            "class_name": CLASS_NAMES[self.state],
            "banner": ALERT_BANNERS[self.state],
            "gate_state": gate_state,
            "gate_label": GATE_LABELS[gate_state],
            "sustain_sec": 0.0,
            "sustain_progress": 0.0,
        }

    def update_ema_only(self, raw_prob: float) -> float:
        raw_prob = float(raw_prob)
        self.last_raw_prob = raw_prob
        self.ema_prob = raw_prob if self.ema_prob is None else (
            self.ema_alpha * raw_prob + (1.0 - self.ema_alpha) * self.ema_prob
        )
        return float(self.ema_prob)

    def step_safeguards_10hz(
        self,
        dt_sec: float = 0.1,
        raw_prob: Optional[float] = None,
        off_axis: bool = False,
        talking_filtered: bool = False,
        max_ear: Optional[float] = None,
        rel_ear: Optional[float] = None,
        mar: Optional[float] = None,
    ) -> dict:
        if off_axis:
            if self.ema_prob is not None:
                delta = float(np.clip(0.15 - self.ema_prob, -MAX_FALL_PER_SEC * dt_sec, MAX_RISE_PER_SEC * dt_sec))
                self.ema_prob = float(np.clip(self.ema_prob + delta, 0.0, 1.0))
            self.sustain_sec = 0.0
            self.clear_sec = 0.0
            self.state_level = 0
            self.state = 0
            self.normal_recovery_streak_s = 0.0
            self.closed_eye_hold_s = 0.0
            return {
                "raw_prob": self.last_raw_prob,
                "smoothed_prob": None if self.ema_prob is None else float(self.ema_prob),
                "state": 0,
                "class_name": CLASS_NAMES[0],
                "banner": GATE_HEAD_TURNED_BANNER,
                "gate_state": "HEAD_TURNED",
                "gate_label": GATE_LABELS["HEAD_TURNED"],
                "sustain_sec": 0.0,
                "sustain_progress": 0.0,
                "recovery_streak_s": 0.0,
            }

        if raw_prob is not None:
            raw_prob = float(raw_prob)
            self.last_raw_prob = raw_prob
            self.last_eff_raw = min(raw_prob, max(0.15, self.threshold * 0.60)) if talking_filtered else raw_prob
            self.recent_peak_raw = max(raw_prob, self.recent_peak_raw - 0.002)

        if self.last_eff_raw is None:
            gate_state = "TALKING_FILTERED" if talking_filtered else "NORMAL"
            return {
                "raw_prob": self.last_raw_prob,
                "smoothed_prob": None,
                "state": 0,
                "class_name": CLASS_NAMES[0],
                "banner": GATE_TALKING_BANNER if talking_filtered else ALERT_BANNERS[0],
                "gate_state": gate_state,
                "gate_label": GATE_LABELS[gate_state],
                "sustain_sec": 0.0,
                "sustain_progress": 0.0,
                "recovery_streak_s": 0.0,
            }

        if self.ema_prob is None:
            self.ema_prob = float(min(0.20, self.last_eff_raw))

        # Active alert-recovery streak (breaks 30 s sliding-window hangover cleanly)
        no_yawn = (mar is None) or (float(mar) < 0.45)
        if max_ear is not None:
            me = float(max_ear)
            self.recent_max_ear_win.append(me)
            if me < 0.22 and (rel_ear is None or float(rel_ear) < 0.75):
                self.closed_eye_hold_s = min(10.0, self.closed_eye_hold_s + dt_sec)
            else:
                self.closed_eye_hold_s = 0.0
            recent_open_peak = max(self.recent_max_ear_win) if self.recent_max_ear_win else me
            model_falling = (self.last_raw_prob is not None) and ((self.recent_peak_raw - self.last_raw_prob) >= 0.015)
            eyes_open_alert = (me >= 0.24) or (recent_open_peak >= 0.24 and model_falling)
            if (not no_yawn) or (self.closed_eye_hold_s >= 1.0):
                self.normal_recovery_streak_s = 0.0
            elif eyes_open_alert and no_yawn and self.closed_eye_hold_s < 1.0:
                self.normal_recovery_streak_s = min(10.0, self.normal_recovery_streak_s + dt_sec)
            else:
                self.normal_recovery_streak_s = max(0.0, self.normal_recovery_streak_s - 0.5 * dt_sec)

        # Anti-spike EMA (tau_up=1.2s, tau_down=1.4s) + slew-rate limiter (0.20/s rise, 0.18/s fall)
        recovery_active = self.normal_recovery_streak_s >= RECOVERY_STREAK_MIN_SEC
        if talking_filtered:
            target = min(self.last_eff_raw, max(0.15, self.threshold * 0.60))
        elif recovery_active:
            target = min(self.last_eff_raw, RECOVERY_TARGET_FLOOR)
        else:
            target = self.last_eff_raw

        alpha_up = 1.0 - float(np.exp(-dt_sec / EMA_TAU_UP_SEC))
        alpha_down = 1.0 - float(np.exp(-dt_sec / EMA_TAU_DOWN_SEC))
        alpha = alpha_up if target >= self.ema_prob else alpha_down
        delta = alpha * (target - self.ema_prob)
        if recovery_active and self.ema_prob > 0.25 and delta < 0.0:
            delta = min(delta, -0.17 * dt_sec)
        delta = float(np.clip(delta, -MAX_FALL_PER_SEC * dt_sec, MAX_RISE_PER_SEC * dt_sec))
        self.ema_prob = float(np.clip(self.ema_prob + delta, 0.0, 1.0))

        # Balanced attack (1.0s->WARN, 2.8s->DROWSY) / release (thr-0.06) hysteresis
        release_thr = max(0.15, self.threshold - RELEASE_MARGIN)
        if self.state_level == 2:
            if self.ema_prob < release_thr or talking_filtered:
                self.clear_sec = min(10.0, self.clear_sec + dt_sec)
                self.sustain_sec = max(0.0, self.sustain_sec - 2.0 * dt_sec)
                if self.clear_sec >= RELEASE_DROWSY_TO_WARN_SEC:
                    self.state_level = 1
                    self.sustain_sec = 0.0
            else:
                self.clear_sec = 0.0
        else:
            if self.ema_prob >= self.threshold and not talking_filtered:
                self.sustain_sec = min(10.0, self.sustain_sec + dt_sec)
                self.clear_sec = 0.0
            elif self.ema_prob < release_thr or talking_filtered:
                self.sustain_sec = max(0.0, self.sustain_sec - 2.0 * dt_sec)
                self.clear_sec = min(10.0, self.clear_sec + dt_sec)
            else:
                self.sustain_sec = max(0.0, self.sustain_sec - 0.5 * dt_sec)
                self.clear_sec = 0.0

            if self.sustain_sec >= self.sustain_trigger_sec:
                self.state_level = 2
                self.clear_sec = 0.0
            elif self.state_level == 0 and self.sustain_sec >= self.warning_min_sec:
                self.state_level = 1
            elif self.state_level == 1 and (
                self.clear_sec >= self.clear_recovery_sec
                or (self.ema_prob < release_thr and self.clear_sec >= 1.0)
            ):
                self.state_level = 0
                self.sustain_sec = 0.0

        self.state = 1 if self.state_level == 2 else 0

        if self.state_level == 2:
            gate_state, banner = "DROWSY_ALERT", ALERT_BANNERS[1]
        elif self.state_level == 1:
            if self.clear_sec > 0.0:
                gate_state, banner = "WARNING", "WARNING: Recovering alertness — stay focused."
            else:
                gate_state = "WARNING"
                banner = f"WARNING: Drowsiness signs building ({self.sustain_sec:.1f}s / {self.sustain_trigger_sec:.1f}s) — stay alert."
        elif talking_filtered:
            gate_state, banner = "TALKING_FILTERED", GATE_TALKING_BANNER
        else:
            gate_state, banner = "NORMAL", ALERT_BANNERS[0]

        return {
            "raw_prob": self.last_raw_prob,
            "smoothed_prob": float(self.ema_prob),
            "state": int(self.state),
            "class_name": CLASS_NAMES[self.state],
            "banner": banner,
            "gate_state": gate_state,
            "gate_label": GATE_LABELS[gate_state],
            "sustain_sec": round(float(self.sustain_sec), 2),
            "sustain_progress": round(float(min(1.0, self.sustain_sec / max(1e-6, self.sustain_trigger_sec))), 3),
            "recovery_streak_s": round(float(self.normal_recovery_streak_s), 2),
        }


class _BioStreamState:
    """24-feature biometric state matching V2 (Notebook 06/07) and V3-C (Notebook 11)."""

    def __init__(self, seq_len: int = 300) -> None:
        self.seq_len = int(seq_len)
        self.reset()

    def reset(self) -> None:
        self.rel_ear_hist = deque(maxlen=600)
        self.mar_hist = deque(maxlen=600)
        self.pitch_hist = deque(maxlen=600)
        self.buf = deque(maxlen=self.seq_len)
        self.prev_rel_ear: Optional[float] = None
        self.prev_d_rel_ear: float = 0.0
        self.closure_streak: float = 0.0

    def push_step(self, raw15_row: np.ndarray, refs: dict) -> Tuple[float, float]:
        ear_l, ear_r, ear_mean, _, brow_ratio, mar, pitch, yaw, _ = raw15_row[:9]
        eye_contrast_norm, eye_vgrad_norm, eye_dark_iris_ratio, eye_motion_norm, mouth_dark_cavity, fm_valid = raw15_row[9:15]
        ear_ref = refs["ear_ref"]
        rel_ear = float(ear_mean / (ear_ref + 1e-6))
        max_eye_rel_ear = float(max(ear_l, ear_r) / (ear_ref + 1e-6))
        rel_ear_asym = float(abs(ear_l - ear_r) / (ear_ref + 1e-6))
        d_rel_ear = 0.0 if self.prev_rel_ear is None else (rel_ear - self.prev_rel_ear)
        a_rel_ear = d_rel_ear - self.prev_d_rel_ear
        self.prev_rel_ear = rel_ear
        self.prev_d_rel_ear = d_rel_ear
        self.closure_streak = min(10.0, self.closure_streak + 0.1) if rel_ear < 0.80 else 0.0

        self.rel_ear_hist.append(rel_ear)
        self.mar_hist.append(float(mar))
        self.pitch_hist.append(float(pitch))

        rel_arr = np.asarray(self.rel_ear_hist, dtype=np.float32)
        perclos_5s = float(np.mean(rel_arr[-50:] < 0.80))
        perclos_15s = float(np.mean(rel_arr[-150:] < 0.80))
        rel_ear_std_15s = float(np.std(rel_arr[-150:]))
        brow_rel = float(brow_ratio / (refs["brow_ref"] + 1e-6))
        mar_excess = float(max(0.0, mar - refs["mar_ref"]))
        d_mar = 0.0 if len(self.mar_hist) < 2 else float(self.mar_hist[-1] - self.mar_hist[-2])
        pitch_dev = float(pitch - refs["pitch_ref"])
        d_pitch = 0.0 if len(self.pitch_hist) < 2 else float(self.pitch_hist[-1] - self.pitch_hist[-2])
        pitch_std_5s = float(np.std(np.asarray(self.pitch_hist, dtype=np.float32)[-50:]))
        yaw_dev_abs = float(abs(yaw - refs["yaw_ref"]))
        rel_eye_contrast = float(eye_contrast_norm / (refs["contrast_ref"] + 1e-6))

        feat24 = np.nan_to_num(
            np.array(
                [
                    ear_mean, rel_ear, max_eye_rel_ear, rel_ear_asym, d_rel_ear, a_rel_ear,
                    self.closure_streak, perclos_5s, perclos_15s, rel_ear_std_15s, brow_rel, mar,
                    mar_excess, d_mar, pitch_dev, d_pitch, pitch_std_5s, yaw_dev_abs,
                    rel_eye_contrast, eye_vgrad_norm, eye_dark_iris_ratio, eye_motion_norm,
                    mouth_dark_cavity, fm_valid,
                ],
                dtype=np.float32,
            ),
            nan=0.0,
            posinf=6.0,
            neginf=-6.0,
        )
        self.buf.append(feat24)
        return rel_ear, perclos_15s


class _V4BioStreamState:
    """32-feature strict superset (0..23 exact V2 + 24..31 real-drive kinematics) matching Notebook 18."""

    def __init__(self, seq_len: int = 300) -> None:
        self.seq_len = int(seq_len)
        self.reset()

    def reset(self) -> None:
        self.max_ear_hist = deque(maxlen=600)
        self.rel_ear_hist = deque(maxlen=600)
        self.mar_hist = deque(maxlen=600)
        self.pitch_hist = deque(maxlen=600)
        self.yaw_hist = deque(maxlen=600)
        self.buf = deque(maxlen=self.seq_len)
        self.prev_max_ear: Optional[float] = None
        self.prev_rel_ear: Optional[float] = None
        self.prev_d_rel_ear: float = 0.0
        self.closure_streak: float = 0.0

    def push_step(self, raw15_row: np.ndarray, refs: dict) -> Tuple[float, float]:
        ear_l, ear_r, ear_mean, _, brow_ratio, mar, pitch, yaw, _ = raw15_row[:9]
        eye_contrast_norm, eye_vgrad_norm, eye_dark_iris_ratio, eye_motion_norm, mouth_dark_cavity, fm_valid = raw15_row[9:15]
        ear_ref = refs["ear_ref"]
        rel_ear = float(ear_mean / (ear_ref + 1e-6))
        max_eye_rel_ear = float(max(ear_l, ear_r) / (ear_ref + 1e-6))
        rel_ear_asym = float(abs(ear_l - ear_r) / (ear_ref + 1e-6))
        d_rel_ear = 0.0 if self.prev_rel_ear is None else (rel_ear - self.prev_rel_ear)
        a_rel_ear = d_rel_ear - self.prev_d_rel_ear
        self.prev_rel_ear = rel_ear
        self.prev_d_rel_ear = d_rel_ear
        self.closure_streak = min(10.0, self.closure_streak + 0.1) if rel_ear < 0.80 else 0.0

        self.rel_ear_hist.append(rel_ear)
        self.mar_hist.append(float(mar))
        self.pitch_hist.append(float(pitch))
        self.yaw_hist.append(float(yaw))

        rel_arr = np.asarray(self.rel_ear_hist, dtype=np.float32)
        perclos_5s = float(np.mean(rel_arr[-50:] < 0.80))
        perclos_15s = float(np.mean(rel_arr[-150:] < 0.80))
        rel_ear_std_15s = float(np.std(rel_arr[-150:]))
        brow_rel = float(brow_ratio / (refs["brow_ref"] + 1e-6))
        mar_arr = np.asarray(self.mar_hist, dtype=np.float32)
        mar_excess = float(max(0.0, mar - refs["mar_ref"]))
        d_mar = 0.0 if len(mar_arr) < 2 else float(mar_arr[-1] - mar_arr[-2])
        p_arr = np.asarray(self.pitch_hist, dtype=np.float32)
        pitch_dev = float(pitch - refs["pitch_ref"])
        d_pitch = 0.0 if len(p_arr) < 2 else float(p_arr[-1] - p_arr[-2])
        pitch_std_5s = float(np.std(p_arr[-50:]))
        yaw_dev_abs = float(abs(yaw - refs["yaw_ref"]))
        rel_eye_contrast = float(eye_contrast_norm / (refs["contrast_ref"] + 1e-6))

        max_ear = float(max(ear_l, ear_r))
        d_max_ear = 0.0 if self.prev_max_ear is None else (max_ear - self.prev_max_ear)
        self.prev_max_ear = max_ear
        self.max_ear_hist.append(max_ear)
        me_arr = np.asarray(self.max_ear_hist, dtype=np.float32)
        raw_low_5s = float(np.mean(me_arr[-50:] < 0.24))
        raw_low_15s = float(np.mean(me_arr[-150:] < 0.24))
        max_ear_p10_5s = float(np.percentile(me_arr[-50:], 10))
        loc_mar_ref = float(np.percentile(mar_arr[-150:], 20))
        yawn_streak_5s = float(np.mean(mar_arr[-50:] > (loc_mar_ref + 0.12)))
        y_arr = np.asarray(self.yaw_hist, dtype=np.float32)
        d_yaw_abs = 0.0 if len(y_arr) < 2 else float(abs(y_arr[-1] - y_arr[-2]))
        yaw_std_5s = float(np.std(y_arr[-50:]))

        feat32 = np.nan_to_num(
            np.array(
                [
                    ear_mean, rel_ear, max_eye_rel_ear, rel_ear_asym, d_rel_ear, a_rel_ear,
                    self.closure_streak, perclos_5s, perclos_15s, rel_ear_std_15s, brow_rel, mar,
                    mar_excess, d_mar, pitch_dev, d_pitch, pitch_std_5s, yaw_dev_abs,
                    rel_eye_contrast, eye_vgrad_norm, eye_dark_iris_ratio, eye_motion_norm,
                    mouth_dark_cavity, fm_valid,
                    max_ear, d_max_ear, raw_low_5s, raw_low_15s,
                    max_ear_p10_5s, yawn_streak_5s, d_yaw_abs, yaw_std_5s,
                ],
                dtype=np.float32,
            ),
            nan=0.0,
            posinf=6.0,
            neginf=-6.0,
        )
        self.buf.append(feat32)
        return rel_ear, perclos_15s


class ModelRegistry:
    """Singleton holding all 9 frozen checkpoints and thread-safe batched/single forward helpers."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        self.lock = threading.Lock()

        with open(MODELS_DIR / "v4_training_summary.json", "r", encoding="utf-8") as f:
            v4_sum = json.load(f)

        specs = [
            {
                "hotkey": "1",
                "key": "V4-StartupCal30s",
                "family": "v4_bio32",
                "needs_cal": True,
                "zerocal_twin": "V4-ZeroCal",
                "path": MODELS_DIR / "v4_startupcal30s_ensemble_jit.pt",
                "default_threshold": 0.45,
                "oof_tau": float(v4_sum["V4-StartupCal30s"]["calibration"]["tuned_threshold"]),
                "badge": "Calibrated",
                "is_experimental": False,
                "params": "111,313",
                "window": "6-30s",
                "tag": "Multi-Domain (UTA+SUST), 32-Feat Superset | UTA AUC 0.9385, SUST AUC 0.6816",
                "short_tag": "V4 MultiHorizon [Calibrated]",
            },
            {
                "hotkey": "2",
                "key": "V4-ZeroCal",
                "family": "v4_bio32",
                "needs_cal": False,
                "zerocal_twin": "V4-ZeroCal",
                "path": MODELS_DIR / "v4_zerocal_ensemble_jit.pt",
                "default_threshold": 0.50,
                "oof_tau": float(v4_sum["V4-ZeroCal"]["calibration"]["tuned_threshold"]),
                "badge": "Recommended",
                "is_experimental": False,
                "params": "111,313",
                "window": "6-30s",
                "tag": "Default Live / Multi-Domain (UTA+SUST), Best Real-Drive ZeroCal | SUST AUC 0.8140, UTA AUC 0.7699",
                "short_tag": "V4 MultiHorizon [ZeroCal]",
            },
            {
                "hotkey": "3",
                "key": "V3C-StartupCal30s",
                "family": "bio1d",
                "needs_cal": True,
                "zerocal_twin": "V3C-ZeroCal",
                "path": MODELS_DIR / "v3c_startupcal30s_ensemble_jit.pt",
                "default_threshold": 0.45,
                "oof_tau": 0.25,
                "badge": "Calibrated",
                "is_experimental": False,
                "params": "93,553",
                "window": "30.0s",
                "tag": "1D-CNN+LSTM (UTA-RLDD) | 96.0% UTA Fold-5 Vid Acc, ECE 0.0806",
                "short_tag": "V3-C 1D-CNN+LSTM [Cal]",
            },
            {
                "hotkey": "4",
                "key": "V3C-ZeroCal",
                "family": "bio1d",
                "needs_cal": False,
                "zerocal_twin": "V3C-ZeroCal",
                "path": MODELS_DIR / "v3c_zerocal_ensemble_jit.pt",
                "default_threshold": 0.40,
                "oof_tau": 0.40,
                "badge": "Calibration-Free",
                "is_experimental": False,
                "params": "93,553",
                "window": "30.0s",
                "tag": "1D-CNN+LSTM (UTA-RLDD), Calibration-Free | UTA AUC 0.7453",
                "short_tag": "V3-C 1D-CNN+LSTM [ZeroCal]",
            },
            {
                "hotkey": "5",
                "key": "V2-StartupCal30s",
                "family": "bio1d",
                "needs_cal": True,
                "zerocal_twin": "V2-ZeroCal",
                "path": MODELS_DIR / "v2_startupcal30s_ensemble_jit.pt",
                "default_threshold": 0.45,
                "oof_tau": 0.25,
                "badge": "Calibrated",
                "is_experimental": False,
                "params": "98,833",
                "window": "30.0s",
                "tag": "1D-TCN+BiGRU (UTA-RLDD) | 0.9690 UTA Subj AUC (12/12 >= 0.887)",
                "short_tag": "V2 1D-TCN+BiGRU [Cal]",
            },
            {
                "hotkey": "6",
                "key": "V2-ZeroCal",
                "family": "bio1d",
                "needs_cal": False,
                "zerocal_twin": "V2-ZeroCal",
                "path": MODELS_DIR / "v2_zerocal_ensemble_jit.pt",
                "default_threshold": 0.40,
                "oof_tau": 0.40,
                "badge": "Calibration-Free",
                "is_experimental": False,
                "params": "98,833",
                "window": "30.0s",
                "tag": "1D-TCN+BiGRU (UTA-RLDD) | 0.7720 UTA AUC, 0.6289 Zero-Shot SUST",
                "short_tag": "V2 1D-TCN+BiGRU [ZeroCal]",
            },
            {
                "hotkey": "7",
                "key": "V3B-StartupCal30s",
                "family": "patch2d",
                "needs_cal": True,
                "zerocal_twin": "V3B-ZeroCal",
                "path": MODELS_DIR / "v3b_startupcal30s_ensemble_jit.pt",
                "default_threshold": 0.45,
                "oof_tau": 0.25,
                "badge": "Experimental",
                "is_experimental": True,
                "params": "78,529",
                "window": "30.0s",
                "tag": "[Experimental / Session-Template Audit] 2D-CNN+LSTM Eye/Mouth Patches",
                "short_tag": "[Experimental] V3-B 2D [Cal]",
            },
            {
                "hotkey": "8",
                "key": "V3B-ZeroCal",
                "family": "patch2d",
                "needs_cal": False,
                "zerocal_twin": "V3B-ZeroCal",
                "path": MODELS_DIR / "v3b_zerocal_ensemble_jit.pt",
                "default_threshold": 0.40,
                "oof_tau": 0.50,
                "badge": "Experimental",
                "is_experimental": True,
                "params": "78,529",
                "window": "30.0s",
                "tag": "[Experimental / High Cross-Driver Variance] 2D-CNN+LSTM Pixel Patches",
                "short_tag": "[Experimental] V3-B 2D [ZeroCal]",
            },
            {
                "hotkey": "9",
                "key": "V1-Baseline",
                "family": "v1_roi",
                "needs_cal": False,
                "zerocal_twin": "V1-Baseline",
                "path": MODELS_DIR / "best_gray_resnet18_bigru.pt",
                "default_threshold": 0.50,
                "oof_tau": 0.05,
                "badge": "Baseline",
                "is_experimental": False,
                "params": "12.01M",
                "window": "3.0s",
                "tag": "ResNet-18+BiGRU 160x160 Face ROI | UTA Fold-5 AUC 0.5638",
                "short_tag": "V1 ResNet18+BiGRU [3s Face]",
            },
        ]

        self.keys: List[str] = [s["key"] for s in specs]
        self.models: Dict[str, dict] = {}
        self.public_specs: List[dict] = []

        for spec in specs:
            p = spec["path"]
            if not p.exists():
                raise FileNotFoundError(f"Missing frozen model checkpoint: {p}")
            entry = dict(spec)
            if spec["family"] == "v1_roi":
                ck = torch.load(str(p), map_location=self.device, weights_only=False)
                m1 = GrayResNet18_BiGRU_Attn(pretrained=False).to(self.device)
                m1.load_state_dict(ck["model_state_dict"])
                m1.eval()
                entry["model"] = m1
                entry["norm_stats"] = {
                    "mean": float(ck["norm_stats"]["mean"]),
                    "std": float(ck["norm_stats"]["std"]),
                }
            else:
                entry["model"] = torch.jit.load(str(p), map_location=self.device).eval()
                entry["norm_stats"] = None
            self.models[spec["key"]] = entry

            pub = {k: v for k, v in spec.items() if k != "path"}
            pub["filename"] = p.name
            self.public_specs.append(pub)

    def forward_single(self, model_key: str, inputs: Dict[str, Any]) -> Tuple[float, List[float], float]:
        item = self.models[model_key]
        fam = item["family"]
        mdl = item["model"]
        t0 = time.perf_counter()
        with self.lock, torch.no_grad():
            if fam == "v1_roi":
                ns = item["norm_stats"]
                arr = ((inputs["v1_roi"] / 255.0) - ns["mean"]) / ns["std"]
                lg, at = mdl(torch.from_numpy(arr).unsqueeze(0).unsqueeze(2).to(self.device))
            elif fam == "v4_bio32":
                arr = inputs["v4_cal"] if (item["needs_cal"] and inputs["v4_cal"] is not None) else inputs["v4_zero"]
                lg, at = mdl(torch.from_numpy(arr).unsqueeze(0).to(self.device))
            elif fam == "bio1d":
                arr = inputs["bio_cal"] if (item["needs_cal"] and inputs["bio_cal"] is not None) else inputs["bio_zero"]
                lg, at = mdl(torch.from_numpy(arr).unsqueeze(0).to(self.device))
            else:
                xe, xm = (inputs["v3b_cal_xe"], inputs["v3b_cal_xm"]) if (item["needs_cal"] and inputs["v3b_cal_xe"] is not None) else (inputs["v3b_zero_xe"], inputs["v3b_zero_xm"])
                lg, at = mdl(
                    torch.from_numpy(xe).unsqueeze(0).to(self.device),
                    torch.from_numpy(xm).unsqueeze(0).to(self.device),
                )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            prob = float(torch.sigmoid(lg.squeeze()).item())
            attn_30 = _to_attn_30(at[0])
        ms = (time.perf_counter() - t0) * 1000.0
        return prob, attn_30, ms


class UnifiedStreamProcessor:
    """Per-session / per-job 10.0 Hz MediaPipe FaceDetection + FaceMesh & shared multi-model buffer engine."""

    def __init__(
        self,
        registry: ModelRegistry,
        initial_model_key: str = DEFAULT_LIVE_MODEL,
        calib_seconds: float = 25.0,
        roi_size: int = 160,
        seq_len: int = 300,
        v1_seq_len: int = 30,
        infer_every_n: int = 10,
        v3b_ema_alpha: float = 0.005,
        override_threshold: Optional[float] = None,
        enable_live_safeguards: bool = True,
    ) -> None:
        assert initial_model_key in registry.models, f"Unknown model key: {initial_model_key}"
        self.registry = registry
        self.roi_size = int(roi_size)
        self.seq_len = int(seq_len)
        self.v1_seq_len = int(v1_seq_len)
        self.infer_every_n = int(infer_every_n)
        self.calib_seconds = float(calib_seconds)
        self.target_calib_ticks = max(25, int(round(self.calib_seconds * 10.0)))
        self.v3b_ema_alpha = float(v3b_ema_alpha)
        self.enable_live_safeguards = bool(enable_live_safeguards)

        self.model_thresholds: Dict[str, float] = {
            k: float(registry.models[k]["default_threshold"]) for k in registry.keys
        }
        if override_threshold is not None:
            self.model_thresholds[initial_model_key] = float(np.clip(override_threshold, 0.05, 0.95))

        self.smoothers: Dict[str, V2AlertSmoother] = {
            k: V2AlertSmoother(threshold=self.model_thresholds[k]) for k in registry.keys
        }
        self.active_model_key = initial_model_key
        self.talking_filter = TalkingYawnFilter()

        self.mp_fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        self.mp_fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.reset_stream(start_calibration=bool(registry.models[initial_model_key]["needs_cal"]))

    def close(self) -> None:
        if self.mp_fd is not None:
            self.mp_fd.close()
            self.mp_fd = None
        if self.mp_fm is not None:
            self.mp_fm.close()
            self.mp_fm = None

    def set_threshold(self, value: float, model_key: Optional[str] = None) -> float:
        k = model_key or self.active_model_key
        t = float(np.clip(round(float(value), 2), 0.05, 0.95))
        self.model_thresholds[k] = t
        self.smoothers[k].set_threshold(t)
        return t

    def set_safeguards(self, enabled: bool) -> bool:
        self.enable_live_safeguards = bool(enabled)
        for s in self.smoothers.values():
            s.reset()
        self.talking_filter.reset()
        self.was_off_axis = False
        self.force_infer_next_tick = True
        self.last_status = {
            "raw_prob": None,
            "smoothed_prob": None,
            "state": 0,
            "class_name": "NORMAL",
            "banner": ALERT_BANNERS[0],
            "gate_state": "NORMAL",
            "gate_label": GATE_LABELS["NORMAL"],
            "sustain_sec": 0.0,
            "sustain_progress": 0.0,
        }
        return self.enable_live_safeguards

    def start_calibration(self, target_ticks: Optional[int] = None) -> None:
        if target_ticks is not None:
            self.target_calib_ticks = max(20, int(target_ticks))
        self.calibrating = True
        self.is_calibrated = False
        self.ref_stats = None
        self.p_bar_cal_eyes = None
        self.p_bar_cal_mouth = None
        self.calib_raw15_rows: List[np.ndarray] = []
        self.calib_eyes_u8: List[np.ndarray] = []
        self.calib_eyes_f32: List[np.ndarray] = []
        self.calib_mouth_f32: List[np.ndarray] = []
        self.smoothers[self.active_model_key].reset()
        self.last_status = {
            "raw_prob": None,
            "smoothed_prob": None,
            "state": 0,
            "class_name": "NORMAL",
            "banner": ALERT_BANNERS[0],
            "gate_state": "NORMAL",
            "gate_label": GATE_LABELS["NORMAL"],
            "sustain_sec": 0.0,
            "sustain_progress": 0.0,
        }
        self.last_attn_30 = [0.0] * 30

    def reset_stream(self, start_calibration: bool = False) -> None:
        self.ema_box: Optional[Tuple[float, float, float]] = None
        self.miss_streak: int = 0
        for s in self.smoothers.values():
            s.reset()
        self.is_calibrated = False
        self.calibrating = bool(start_calibration)
        self.force_infer_next_tick = False
        self.last_infer_ms = 0.0
        self.ref_stats = None
        self.p_bar_cal_eyes = None
        self.p_bar_cal_mouth = None
        self.calib_raw15_rows = []
        self.calib_eyes_u8 = []
        self.calib_eyes_f32 = []
        self.calib_mouth_f32 = []
        self.last_geom = [0.27, 0.27, 0.27, 0.0, 0.20, 0.02, 0.35, 0.0, 0.0]
        self.last_l_box = np.array([[28.0, 46.0], [68.0, 68.0]], dtype=np.float32)
        self.last_r_box = np.array([[92.0, 46.0], [132.0, 68.0]], dtype=np.float32)
        self.last_m_box = np.array([[52.0, 102.0], [108.0, 130.0]], dtype=np.float32)
        self.last_contours_norm: Dict[str, List[List[float]]] = {"left_eye": [], "right_eye": [], "mouth": []}
        self.prev_eye_pair_bio: Optional[np.ndarray] = None
        self.raw15_hist = deque(maxlen=600)
        self.bio_zero_state = _BioStreamState(self.seq_len)
        self.bio_cal_state = _BioStreamState(self.seq_len)
        self.v4_zero_state = _V4BioStreamState(self.seq_len)
        self.v4_cal_state = _V4BioStreamState(self.seq_len)
        self.v1_roi_buf = deque(maxlen=self.v1_seq_len)
        self.v3b_eyes_norm_buf = deque(maxlen=self.seq_len + 1)
        self.v3b_mouth_norm_buf = deque(maxlen=self.seq_len + 1)
        self.v3b_eyes_ema_buf = deque(maxlen=self.seq_len)
        self.v3b_mouth_ema_buf = deque(maxlen=self.seq_len)
        self.v3b_last_ema_e: Optional[np.ndarray] = None
        self.v3b_last_ema_m: Optional[np.ndarray] = None
        self.last_eyes_u8 = np.zeros((24, 48), dtype=np.uint8)
        self.last_mouth_u8 = np.zeros((16, 24), dtype=np.uint8)
        self.last_quiet_mouth_u8: Optional[np.ndarray] = None
        self.last_valid_frontal_rel_ear: float = 1.0
        self.last_valid_frontal_perclos: float = 0.0
        self.last_yaw_deg: float = 0.0
        self.last_pitch_deg: float = 0.0
        self.was_off_axis: bool = False
        self.frontal_valid_ticks: int = 0
        self.talking_filter.reset()
        self.last_status = {
            "raw_prob": None,
            "smoothed_prob": None,
            "state": 0,
            "class_name": "NORMAL",
            "banner": ALERT_BANNERS[0],
            "gate_state": "NORMAL",
            "gate_label": GATE_LABELS["NORMAL"],
            "sustain_sec": 0.0,
            "sustain_progress": 0.0,
        }
        self.last_attn_30 = [0.0] * 30

    def switch_model(self, new_key: str) -> None:
        if new_key not in self.registry.models:
            return
        self.active_model_key = new_key
        self.smoothers[new_key].reset()
        self.smoothers[new_key].set_threshold(self.model_thresholds[new_key])
        self.last_status = {
            "raw_prob": None,
            "smoothed_prob": None,
            "state": 0,
            "class_name": "NORMAL",
            "banner": ALERT_BANNERS[0],
            "gate_state": "NORMAL",
            "gate_label": GATE_LABELS["NORMAL"],
            "sustain_sec": 0.0,
            "sustain_progress": 0.0,
        }
        needs_cal = bool(self.registry.models[new_key]["needs_cal"])
        if needs_cal and not self.is_calibrated:
            if not self.calibrating:
                self.start_calibration()
        else:
            if not needs_cal:
                self.calibrating = False
            self.force_infer_next_tick = True

    def get_calibration_bundle(self) -> Optional[dict]:
        if not self.is_calibrated or self.ref_stats is None:
            return None
        return {
            "ref_stats": dict(self.ref_stats),
            "p_bar_cal_eyes": self.p_bar_cal_eyes.copy() if self.p_bar_cal_eyes is not None else None,
            "p_bar_cal_mouth": self.p_bar_cal_mouth.copy() if self.p_bar_cal_mouth is not None else None,
            "saved_at": time.time(),
        }

    def set_calibration_bundle(self, bundle: dict) -> None:
        self.ref_stats = dict(bundle["ref_stats"])
        self.p_bar_cal_eyes = (
            bundle["p_bar_cal_eyes"].copy() if bundle.get("p_bar_cal_eyes") is not None else None
        )
        self.p_bar_cal_mouth = (
            bundle["p_bar_cal_mouth"].copy() if bundle.get("p_bar_cal_mouth") is not None else None
        )
        self.bio_cal_state.reset()
        self.v4_cal_state.reset()
        for row in self.raw15_hist:
            self.bio_cal_state.push_step(row, self.ref_stats)
            self.v4_cal_state.push_step(row, self.ref_stats)
        self.is_calibrated = True
        self.calibrating = False
        self.force_infer_next_tick = True

    def ingest_reference_video(self, ref_video_path: Path, max_calib_sec: float = 30.0) -> dict:
        """Compute a unified calibration bundle from an external alert reference video."""
        tmp_fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        tmp_fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        try:
            cap = cv2.VideoCapture(str(ref_video_path))
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open reference video: {ref_video_path}")
            native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ori_prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", 48)
            ori_meta = int(cap.get(ori_prop)) % 360
            cap.release()

            deg = resolve_upright_rotation(ref_video_path, ori_meta, tmp_fd)
            duration = total_frames / max(native_fps, 1.0)
            target_dur = min(max_calib_sec, duration)

            cap = cv2.VideoCapture(str(ref_video_path))
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            ema_box = None
            miss = 0
            last_geom = [0.27, 0.27, 0.27, 0.0, 0.20, 0.02, 0.35, 0.0, 0.0]
            l_box = np.array([[28.0, 46.0], [68.0, 68.0]], dtype=np.float32)
            r_box = np.array([[92.0, 46.0], [132.0, 68.0]], dtype=np.float32)
            m_box = np.array([[52.0, 102.0], [108.0, 130.0]], dtype=np.float32)
            prev_eye = None
            raw15_rows, eyes_u8_l, eyes_f32_l, mouth_f32_l = [], [], [], []

            n_ticks = max(10, int(np.floor(target_dur * 10.0)))
            step_native = native_fps / 10.0
            last_read_idx = -1
            last_fr = None

            for t_i in range(n_ticks):
                f_idx = min(total_frames - 1, int(round(t_i * step_native)))
                if f_idx != last_read_idx:
                    while last_read_idx < f_idx:
                        ret, fr = cap.read()
                        last_read_idx += 1
                        if not ret or fr is None:
                            break
                        last_fr = fr
                if last_fr is None:
                    break
                frame = rotate_frame(last_fr, deg)
                h, w = frame.shape[:2]
                ls = max(h, w)
                sm = frame if ls <= 360 else cv2.resize(frame, (max(1, int(round(w * 360 / ls))), max(1, int(round(h * 360 / ls)))), interpolation=cv2.INTER_AREA)
                res_d = tmp_fd.process(cv2.cvtColor(sm, cv2.COLOR_BGR2RGB))
                valid_fd = 0
                if res_d.detections:
                    rb = max(res_d.detections, key=lambda d: d.score[0]).location_data.relative_bounding_box
                    cx, cy = (rb.xmin + 0.50 * max(0.05, rb.width)) * w, (rb.ymin + 0.45 * max(0.05, rb.height)) * h
                    side = max(rb.width * w, rb.height * h) * 1.25
                    ema_box = (cx, cy, side) if ema_box is None else (0.3 * cx + 0.7 * ema_box[0], 0.3 * cy + 0.7 * ema_box[1], 0.3 * side + 0.7 * ema_box[2])
                    miss, valid_fd = 0, 1
                else:
                    miss += 1
                    if ema_box is None or miss > 15:
                        ema_box = (0.50 * w, 0.45 * h, 0.55 * min(w, h))
                cx, cy, side = ema_box
                half = 0.5 * max(16.0, side)
                x1, y1, x2, y2 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
                pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
                patch = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                if patch.size == 0:
                    patch = frame
                elif pl or pt or pr or pb:
                    patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, borderType=cv2.BORDER_REPLICATE)
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                roi = cv2.resize(gray, (self.roi_size, self.roi_size), interpolation=cv2.INTER_AREA if min(gray.shape[:2]) >= self.roi_size else cv2.INTER_LINEAR)

                res_m = tmp_fm.process(cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB))
                fm_valid = 0.0
                if res_m.multi_face_landmarks:
                    pts = np.array([[p.x, p.y, p.z] for p in res_m.multi_face_landmarks[0].landmark], dtype=np.float32)
                    pts_px = pts[:, :2] * float(self.roi_size)
                    el, er = _ear(pts, L_EYE_IDX), _ear(pts, R_EYE_IDX)
                    em_v, ea = 0.5 * (el + er), abs(el - er)
                    elm, erm = 0.5 * (pts[33, :2] + pts[133, :2]), 0.5 * (pts[362, :2] + pts[263, :2])
                    emid = 0.5 * (elm + erm)
                    ioc = float(np.linalg.norm(erm - elm)) + 1e-6
                    fh = float(np.linalg.norm(pts[152, :2] - emid)) + 1e-6
                    brow = float(0.5 * (abs(pts[105, 1] - pts[159, 1]) + abs(pts[334, 1] - pts[386, 1])) / fh)
                    mv = float(np.mean([np.linalg.norm(pts[a, :2] - pts[b, :2]) for a, b in MOUTH_V_PAIRS]))
                    mh = float(np.linalg.norm(pts[MOUTH_H_PAIR[0], :2] - pts[MOUTH_H_PAIR[1], :2])) + 1e-6
                    last_geom = [el, er, em_v, ea, brow, mv / mh, float((pts[1, 1] - emid[1]) / fh), float((pts[1, 0] - emid[0]) / ioc), float(np.arctan2(erm[1] - elm[1], erm[0] - elm[0] + 1e-6))]
                    l_box, r_box, m_box = pts_px[L_EYE_BOX_IDX], pts_px[R_EYE_BOX_IDX], pts_px[MOUTH_BOX_IDX]
                    fm_valid = 1.0

                fp10, fp20, fp25, fp90 = np.percentile(roi, [10, 20, 25, 90])
                fdyn = max(12.0, float(fp90 - fp10))
                ep_bio = np.concatenate([_crop_patch_u8(roi, l_box, 4.0, 4.0, (24, 16)), _crop_patch_u8(roi, r_box, 4.0, 4.0, (24, 16))], axis=1).astype(np.float32)
                ep10, ep90 = np.percentile(ep_bio, [10, 90])
                ec = float(ep90 - ep10) / fdyn
                ev = float(np.mean(np.abs(cv2.Sobel(ep_bio, cv2.CV_32F, 0, 1, ksize=3)))) / fdyn
                ed = float(np.mean(ep_bio < fp25))
                em = 0.0 if prev_eye is None else float(np.mean(np.abs(ep_bio - prev_eye))) / fdyn
                prev_eye = ep_bio
                mc = float(np.mean(_crop_patch_u8(roi, m_box, 5.0, 5.0, (32, 20)) < fp20))
                row = np.array(last_geom + [ec, ev, ed, em, mc, fm_valid], dtype=np.float32)

                eyes_u8 = np.concatenate([_crop_patch_u8(roi, l_box, 4.0, 4.0, (24, 24)), _crop_patch_u8(roi, r_box, 4.0, 4.0, (24, 24))], axis=1)
                mouth_u8 = _crop_patch_u8(roi, m_box, 5.0, 5.0, (24, 16))
                if valid_fd == 1 and fm_valid > 0.5:
                    raw15_rows.append(row)
                    eyes_u8_l.append(eyes_u8)
                    eyes_f32_l.append(_normalize_patch_f32(eyes_u8))
                    mouth_f32_l.append(_normalize_patch_f32(mouth_u8))
            cap.release()

            if len(raw15_rows) < 15:
                raise RuntimeError(f"Insufficient valid face frames ({len(raw15_rows)}) in reference video.")

            w_mat = np.asarray(raw15_rows, dtype=np.float32)
            ref_stats = self._v2_refs_from_mat(w_mat)
            eyes_u8_arr = np.stack(eyes_u8_l, axis=0)
            eyes_f32_arr = np.stack(eyes_f32_l, axis=0)
            mouth_f32_arr = np.stack(mouth_f32_l, axis=0)
            vgrad = np.abs(np.diff(eyes_u8_arr.astype(np.float32), axis=1)).mean(axis=(1, 2))
            keep = vgrad >= float(np.percentile(vgrad, 25))
            if int(keep.sum()) < max(5, min(15, len(vgrad))):
                keep = np.ones((len(vgrad),), dtype=bool)
            bundle = {
                "ref_stats": ref_stats,
                "p_bar_cal_eyes": np.median(eyes_f32_arr[keep], axis=0).astype(np.float32),
                "p_bar_cal_mouth": np.median(mouth_f32_arr[keep], axis=0).astype(np.float32),
                "n_valid_frames": len(raw15_rows),
            }
            self.set_calibration_bundle(bundle)
            return bundle
        finally:
            tmp_fd.close()
            tmp_fm.close()

    def _detect_face_crop(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        long_s = max(h, w)
        small = (
            frame_bgr
            if long_s <= 360
            else cv2.resize(
                frame_bgr,
                (max(1, int(round(w * 360 / long_s))), max(1, int(round(h * 360 / long_s)))),
                interpolation=cv2.INTER_AREA,
            )
        )
        res = self.mp_fd.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        source, is_valid = "central_prior", 0
        if res.detections:
            rb = max(res.detections, key=lambda d: d.score[0]).location_data.relative_bounding_box
            cx = (rb.xmin + 0.50 * max(0.05, rb.width)) * w
            cy = (rb.ymin + 0.45 * max(0.05, rb.height)) * h
            side = max(rb.width * w, rb.height * h) * 1.25
            a = 0.30
            if self.ema_box is None:
                self.ema_box = (cx, cy, side)
            else:
                self.ema_box = (
                    a * cx + (1.0 - a) * self.ema_box[0],
                    a * cy + (1.0 - a) * self.ema_box[1],
                    a * side + (1.0 - a) * self.ema_box[2],
                )
            self.miss_streak = 0
            source, is_valid = "mediapipe", 1
        else:
            self.miss_streak += 1
            if self.ema_box is not None and self.miss_streak <= 15:
                source = "ema_hold"
            else:
                self.ema_box = (0.50 * w, 0.45 * h, 0.55 * min(w, h))

        cx, cy, side = self.ema_box
        half = 0.5 * max(16.0, side)
        x1, y1, x2, y2 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
        pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
        patch = frame_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if patch.size == 0:
            patch = frame_bgr
            x1, y1, x2, y2 = 0, 0, w, h
        elif pl or pt or pr or pb:
            patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, borderType=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(
            gray,
            (self.roi_size, self.roi_size),
            interpolation=cv2.INTER_AREA if min(gray.shape[:2]) >= self.roi_size else cv2.INTER_LINEAR,
        )
        return roi, (x1, y1, x2, y2), (w, h), is_valid, source

    @staticmethod
    def _v2_refs_from_mat(mat: np.ndarray) -> dict:
        return {
            "ear_ref": max(0.20, float(np.percentile(mat[:, 2], 85))),
            "mar_ref": float(np.percentile(mat[:, 5], 20)),
            "brow_ref": max(0.10, float(np.percentile(mat[:, 4], 50))),
            "contrast_ref": max(0.15, float(np.percentile(mat[:, 9], 85))),
            "pitch_ref": float(np.percentile(mat[:, 6], 50)),
            "yaw_ref": float(np.percentile(mat[:, 7], 50)),
        }

    def _finalize_unified_calibration(self) -> None:
        w = np.asarray(self.calib_raw15_rows, dtype=np.float32)
        self.ref_stats = self._v2_refs_from_mat(w)
        self.bio_cal_state.reset()
        self.v4_cal_state.reset()
        for row in self.raw15_hist:
            self.bio_cal_state.push_step(row, self.ref_stats)
            self.v4_cal_state.push_step(row, self.ref_stats)

        eyes_u8_arr = np.stack(self.calib_eyes_u8, axis=0)
        eyes_f32_arr = np.stack(self.calib_eyes_f32, axis=0)
        mouth_f32_arr = np.stack(self.calib_mouth_f32, axis=0)
        vgrad = np.abs(np.diff(eyes_u8_arr.astype(np.float32), axis=1)).mean(axis=(1, 2))
        keep = vgrad >= float(np.percentile(vgrad, 25))
        if int(keep.sum()) < max(5, min(15, len(vgrad))):
            keep = np.ones((len(vgrad),), dtype=bool)
        self.p_bar_cal_eyes = np.median(eyes_f32_arr[keep], axis=0).astype(np.float32)
        self.p_bar_cal_mouth = np.median(mouth_f32_arr[keep], axis=0).astype(np.float32)
        self.is_calibrated = True
        self.calibrating = False
        self.smoothers[self.active_model_key].reset()
        self.force_infer_next_tick = True

    def _is_model_buffer_ready(self, model_key: str) -> bool:
        spec = self.registry.models[model_key]
        if spec["needs_cal"] and (self.calibrating or not self.is_calibrated):
            return False
        fam = spec["family"]
        min_ticks = MIN_WARMUP_TICKS if self.enable_live_safeguards else 30
        if fam == "v1_roi":
            if self.enable_live_safeguards and self.frontal_valid_ticks < MIN_WARMUP_TICKS:
                return False
            return len(self.v1_roi_buf) >= self.v1_seq_len
        if fam == "patch2d":
            return len(self.v3b_eyes_norm_buf) >= (min_ticks + 1) and len(self.v3b_eyes_ema_buf) >= min_ticks
        if fam == "v4_bio32":
            return len(self.v4_zero_state.buf) >= min_ticks
        return len(self.bio_zero_state.buf) >= min_ticks

    def _prepare_model_inputs(self, need_v1: bool, need_bio: bool, need_v4: bool, need_v3b: bool) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "v1_roi": None,
            "bio_zero": None,
            "bio_cal": None,
            "v4_zero": None,
            "v4_cal": None,
            "v3b_zero_xe": None,
            "v3b_zero_xm": None,
            "v3b_cal_xe": None,
            "v3b_cal_xm": None,
        }
        if need_v1 and len(self.v1_roi_buf) >= self.v1_seq_len:
            out["v1_roi"] = np.asarray(self.v1_roi_buf, dtype=np.float32)
        if need_v4 and len(self.v4_zero_state.buf) >= 30:
            az = np.asarray(self.v4_zero_state.buf, dtype=np.float32)
            if len(az) < self.seq_len:
                pad = np.median(az, axis=0, keepdims=True)
                az = np.concatenate([np.repeat(pad, self.seq_len - len(az), axis=0), az], axis=0)
            out["v4_zero"] = az
            if self.ref_stats is not None:
                ac = np.asarray(self.v4_cal_state.buf, dtype=np.float32)
                if len(ac) < self.seq_len:
                    pad_c = np.median(ac, axis=0, keepdims=True)
                    ac = np.concatenate([np.repeat(pad_c, self.seq_len - len(ac), axis=0), ac], axis=0)
                out["v4_cal"] = ac
        if need_bio and len(self.bio_zero_state.buf) >= 30:
            az = np.asarray(self.bio_zero_state.buf, dtype=np.float32)
            if len(az) < self.seq_len:
                pad = np.median(az, axis=0, keepdims=True)
                az = np.concatenate([np.repeat(pad, self.seq_len - len(az), axis=0), az], axis=0)
            out["bio_zero"] = az
            if self.ref_stats is not None:
                ac = np.asarray(self.bio_cal_state.buf, dtype=np.float32)
                if len(ac) < self.seq_len:
                    pad_c = np.median(ac, axis=0, keepdims=True)
                    ac = np.concatenate([np.repeat(pad_c, self.seq_len - len(ac), axis=0), ac], axis=0)
                out["bio_cal"] = ac
        if need_v3b and len(self.v3b_eyes_norm_buf) >= 31 and len(self.v3b_eyes_ema_buf) >= 30:
            e_raw = np.asarray(self.v3b_eyes_norm_buf, dtype=np.float32)
            m_raw = np.asarray(self.v3b_mouth_norm_buf, dtype=np.float32)
            if len(e_raw) < self.seq_len + 1:
                pn = (self.seq_len + 1) - len(e_raw)
                e_med = np.median(e_raw, axis=0, keepdims=True)
                m_med = np.median(m_raw, axis=0, keepdims=True)
                e_301 = np.concatenate([np.repeat(e_med, pn, axis=0), e_raw], axis=0)
                m_301 = np.concatenate([np.repeat(m_med, pn, axis=0), m_raw], axis=0)
            else:
                e_301 = e_raw[-(self.seq_len + 1) :]
                m_301 = m_raw[-(self.seq_len + 1) :]

            ee = np.asarray(self.v3b_eyes_ema_buf, dtype=np.float32)
            me = np.asarray(self.v3b_mouth_ema_buf, dtype=np.float32)
            if len(ee) < self.seq_len:
                pe = self.seq_len - len(ee)
                ez_ref = np.concatenate([np.repeat(np.median(ee, axis=0, keepdims=True), pe, axis=0), ee], axis=0)
                mz_ref = np.concatenate([np.repeat(np.median(me, axis=0, keepdims=True), pe, axis=0), me], axis=0)
            else:
                ez_ref, mz_ref = ee[-self.seq_len :], me[-self.seq_len :]
            out["v3b_zero_xe"] = np.stack([e_301[1:], e_301[1:] - e_301[:-1], e_301[1:] - ez_ref], axis=1).astype(np.float32)
            out["v3b_zero_xm"] = np.stack([m_301[1:], m_301[1:] - m_301[:-1], m_301[1:] - mz_ref], axis=1).astype(np.float32)

            if self.p_bar_cal_eyes is not None and self.p_bar_cal_mouth is not None:
                out["v3b_cal_xe"] = np.stack([e_301[1:], e_301[1:] - e_301[:-1], e_301[1:] - self.p_bar_cal_eyes[None, :, :]], axis=1).astype(np.float32)
                out["v3b_cal_xm"] = np.stack([m_301[1:], m_301[1:] - m_301[:-1], m_301[1:] - self.p_bar_cal_mouth[None, :, :]], axis=1).astype(np.float32)
        return out

    def process_frame_10hz(
        self,
        frame_bgr: np.ndarray,
        tick_idx: int,
        compare_models: Optional[List[str]] = None,
        return_images: bool = True,
    ) -> dict:
        roi_gray, (x1, y1, x2, y2), (fw, fh), face_valid, face_src = self._detect_face_crop(frame_bgr)
        fm_res = self.mp_fm.process(cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2RGB))

        if fm_res.multi_face_landmarks:
            pts = np.array([[p.x, p.y, p.z] for p in fm_res.multi_face_landmarks[0].landmark], dtype=np.float32)
            pts_px = pts[:, :2] * float(self.roi_size)
            ear_l, ear_r = _ear(pts, L_EYE_IDX), _ear(pts, R_EYE_IDX)
            ear_mean, ear_asym = 0.5 * (ear_l + ear_r), abs(ear_l - ear_r)
            el_m, er_m = 0.5 * (pts[33, :2] + pts[133, :2]), 0.5 * (pts[362, :2] + pts[263, :2])
            e_mid = 0.5 * (el_m + er_m)
            inter_oc = float(np.linalg.norm(er_m - el_m)) + 1e-6
            face_h = float(np.linalg.norm(pts[152, :2] - e_mid)) + 1e-6
            brow_ratio = float(0.5 * (abs(pts[105, 1] - pts[159, 1]) + abs(pts[334, 1] - pts[386, 1])) / face_h)
            mv = float(np.mean([np.linalg.norm(pts[a, :2] - pts[b, :2]) for a, b in MOUTH_V_PAIRS]))
            mh = float(np.linalg.norm(pts[MOUTH_H_PAIR[0], :2] - pts[MOUTH_H_PAIR[1], :2])) + 1e-6
            mar = mv / mh
            pitch = float((pts[1, 1] - e_mid[1]) / face_h)
            yaw = float((pts[1, 0] - e_mid[0]) / inter_oc)
            roll = float(np.arctan2(er_m[1] - el_m[1], er_m[0] - el_m[0] + 1e-6))
            yaw_deg, pitch_deg = _estimate_head_pose_deg(pts, self.roi_size, yaw_ratio=yaw, pitch_ratio=pitch)
            self.last_geom = [ear_l, ear_r, ear_mean, ear_asym, brow_ratio, mar, pitch, yaw, roll]
            self.last_l_box = pts_px[L_EYE_BOX_IDX]
            self.last_r_box = pts_px[R_EYE_BOX_IDX]
            self.last_m_box = pts_px[MOUTH_BOX_IDX]
            bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
            self.last_contours_norm = {
                "left_eye": [[round(float((x1 + pts[i, 0] * bw) / fw), 4), round(float((y1 + pts[i, 1] * bh) / fh), 4)] for i in L_EYE_IDX],
                "right_eye": [[round(float((x1 + pts[i, 0] * bw) / fw), 4), round(float((y1 + pts[i, 1] * bh) / fh), 4)] for i in R_EYE_IDX],
                "mouth": [[round(float((x1 + pts[i, 0] * bw) / fw), 4), round(float((y1 + pts[i, 1] * bh) / fh), 4)] for i in MOUTH_CONTOUR_IDX],
            }
            fm_valid = 1.0
        else:
            fm_valid = 0.0
            yaw_deg, pitch_deg = self.last_yaw_deg, self.last_pitch_deg

        fp10, fp20, fp25, fp90 = np.percentile(roi_gray, [10, 20, 25, 90])
        fdyn = max(12.0, float(fp90 - fp10))
        eye_pair_bio = np.concatenate(
            [
                _crop_patch_u8(roi_gray, self.last_l_box, 4.0, 4.0, (24, 16)),
                _crop_patch_u8(roi_gray, self.last_r_box, 4.0, 4.0, (24, 16)),
            ],
            axis=1,
        ).astype(np.float32)
        ep10, ep90 = np.percentile(eye_pair_bio, [10, 90])
        ec = float(ep90 - ep10) / fdyn
        ev = float(np.mean(np.abs(cv2.Sobel(eye_pair_bio, cv2.CV_32F, 0, 1, ksize=3)))) / fdyn
        ed = float(np.mean(eye_pair_bio < fp25))
        em = 0.0 if self.prev_eye_pair_bio is None else float(np.mean(np.abs(eye_pair_bio - self.prev_eye_pair_bio))) / fdyn
        self.prev_eye_pair_bio = eye_pair_bio
        mc = float(np.mean(_crop_patch_u8(roi_gray, self.last_m_box, 5.0, 5.0, (32, 20)) < fp20))
        raw15_row = np.array(self.last_geom + [ec, ev, ed, em, mc, fm_valid], dtype=np.float32)

        eyes_u8 = np.concatenate(
            [
                _crop_patch_u8(roi_gray, self.last_l_box, 4.0, 4.0, (24, 24)),
                _crop_patch_u8(roi_gray, self.last_r_box, 4.0, 4.0, (24, 24)),
            ],
            axis=1,
        )
        mouth_u8 = _crop_patch_u8(roi_gray, self.last_m_box, 5.0, 5.0, (24, 16))
        contours_out = self.last_contours_norm if fm_valid > 0.5 else {"left_eye": [], "right_eye": [], "mouth": []}

        return self._process_extracted_tick(
            raw15_row=raw15_row,
            roi_gray=roi_gray,
            eyes_u8=eyes_u8,
            mouth_u8=mouth_u8,
            xyxy=(x1, y1, x2, y2),
            frame_wh=(fw, fh),
            contours_norm=contours_out,
            face_valid=face_valid,
            face_src=face_src,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            tick_idx=tick_idx,
            compare_models=compare_models,
            return_images=return_images,
        )

    def _process_extracted_tick(
        self,
        raw15_row: np.ndarray,
        roi_gray: np.ndarray,
        eyes_u8: np.ndarray,
        mouth_u8: np.ndarray,
        xyxy: Tuple[int, int, int, int],
        frame_wh: Tuple[int, int],
        contours_norm: Dict[str, List[List[float]]],
        face_valid: int,
        face_src: str,
        yaw_deg: float,
        pitch_deg: float,
        tick_idx: int,
        compare_models: Optional[List[str]] = None,
        return_images: bool = True,
    ) -> dict:
        x1, y1, x2, y2 = xyxy
        fw, fh = frame_wh
        fm_valid = float(raw15_row[14])
        self.last_yaw_deg = float(yaw_deg)
        self.last_pitch_deg = float(pitch_deg)
        self.last_eyes_u8, self.last_mouth_u8 = eyes_u8, mouth_u8

        off_axis = bool(
            self.enable_live_safeguards
            and (
                face_valid == 0
                or fm_valid < 0.5
                or abs(yaw_deg) > POSE_YAW_MAX_DEG
                or abs(pitch_deg) > POSE_PITCH_MAX_DEG
            )
        )

        spec = self.registry.models[self.active_model_key]
        eval_keys = [self.active_model_key]
        if compare_models:
            for ck in compare_models:
                if ck in self.registry.models and ck not in eval_keys:
                    eval_keys.append(ck)

        just_finished_cal = False
        ran_infer = False
        talking_filtered = False
        is_yawning = False
        compare_probs: Dict[str, Optional[float]] = {}

        if off_axis:
            # Head-pose / FaceMesh-loss gate: pause calibration & freeze biometric/patch buffers
            self.was_off_axis = True
            re_d, pe_d = self.last_valid_frontal_rel_ear, self.last_valid_frontal_perclos
            for k in eval_keys:
                st = self.smoothers[k].step_safeguards_10hz(dt_sec=0.1, raw_prob=None, off_axis=True, talking_filtered=False)
                if k == self.active_model_key:
                    self.last_status = st
                if st["smoothed_prob"] is not None:
                    compare_probs[k] = round(float(st["smoothed_prob"]), 4)
            ready = self._is_model_buffer_ready(self.active_model_key)
        else:
            if self.was_off_axis:
                self.force_infer_next_tick = True
                self.was_off_axis = False

            if self.enable_live_safeguards:
                est_ear_ref = (
                    self.ref_stats["ear_ref"]
                    if (spec["needs_cal"] and self.ref_stats is not None)
                    else (
                        max(0.20, float(np.percentile(np.asarray(self.raw15_hist, dtype=np.float32)[:, 2], 85)))
                        if len(self.raw15_hist) >= 5
                        else max(0.20, float(raw15_row[2]))
                    )
                )
                est_rel_ear = float(raw15_row[2] / (est_ear_ref + 1e-6))
                talking_filtered, is_yawning, q_mar, q_mc = self.talking_filter.update(
                    mar=float(raw15_row[5]),
                    mouth_dark_cavity=float(raw15_row[13]),
                    max_ear=float(max(raw15_row[0], raw15_row[1])),
                    rel_ear=est_rel_ear,
                    perclos_15s=self.last_valid_frontal_perclos,
                )
                if talking_filtered:
                    feed_raw15 = raw15_row.copy()
                    feed_raw15[5] = min(float(feed_raw15[5]), q_mar)
                    feed_raw15[13] = min(float(feed_raw15[13]), q_mc)
                    mouth_for_v3b = self.last_quiet_mouth_u8 if self.last_quiet_mouth_u8 is not None else mouth_u8
                else:
                    feed_raw15 = raw15_row.copy()
                    mouth_for_v3b = mouth_u8
                    self.last_quiet_mouth_u8 = mouth_u8.copy()
            else:
                feed_raw15 = raw15_row
                mouth_for_v3b = mouth_u8

            self.v1_roi_buf.append(roi_gray.copy())
            self.raw15_hist.append(feed_raw15)
            if (not self.enable_live_safeguards) or (face_valid == 1 and fm_valid > 0.5):
                self.frontal_valid_ticks += 1

            ef32, mf32 = _normalize_patch_f32(eyes_u8), _normalize_patch_f32(mouth_for_v3b)
            self.v3b_eyes_norm_buf.append(ef32)
            self.v3b_mouth_norm_buf.append(mf32)
            ae = self.v3b_ema_alpha
            self.v3b_last_ema_e = ef32.copy() if self.v3b_last_ema_e is None else (ae * ef32 + (1.0 - ae) * self.v3b_last_ema_e)
            self.v3b_last_ema_m = mf32.copy() if self.v3b_last_ema_m is None else (ae * mf32 + (1.0 - ae) * self.v3b_last_ema_m)
            self.v3b_eyes_ema_buf.append(self.v3b_last_ema_e)
            self.v3b_mouth_ema_buf.append(self.v3b_last_ema_m)

            if self.calibrating:
                if face_valid == 1 and fm_valid > 0.5:
                    self.calib_raw15_rows.append(feed_raw15)
                    self.calib_eyes_u8.append(eyes_u8)
                    self.calib_eyes_f32.append(ef32)
                    self.calib_mouth_f32.append(mf32)
                if len(self.calib_raw15_rows) >= self.target_calib_ticks:
                    self._finalize_unified_calibration()
                    just_finished_cal = True

            raw_mat = np.asarray(self.raw15_hist, dtype=np.float32)
            z_refs = self._v2_refs_from_mat(raw_mat)
            c_refs = self.ref_stats if self.ref_stats is not None else z_refs
            z24_r, z24_p = self.bio_zero_state.push_step(feed_raw15, z_refs)
            c24_r, c24_p = self.bio_cal_state.push_step(feed_raw15, c_refs)
            z32_r, z32_p = self.v4_zero_state.push_step(feed_raw15, z_refs)
            c32_r, c32_p = self.v4_cal_state.push_step(feed_raw15, c_refs)

            use_c = bool(spec["needs_cal"] and (self.ref_stats is not None))
            if spec["family"] == "v4_bio32":
                re_d, pe_d = (c32_r, c32_p) if use_c else (z32_r, z32_p)
            else:
                re_d, pe_d = (c24_r, c24_p) if use_c else (z24_r, z24_p)
            self.last_valid_frontal_rel_ear = float(re_d)
            self.last_valid_frontal_perclos = float(pe_d)

            ready = self._is_model_buffer_ready(self.active_model_key)
            raw_probs_by_key: Dict[str, float] = {}
            if self.force_infer_next_tick or ((tick_idx + 1) % self.infer_every_n == 0):
                ready_keys = [k for k in eval_keys if self._is_model_buffer_ready(k)]
                if ready_keys:
                    fams = {self.registry.models[k]["family"] for k in ready_keys}
                    inputs = self._prepare_model_inputs(
                        need_v1=("v1_roi" in fams),
                        need_bio=("bio1d" in fams),
                        need_v4=("v4_bio32" in fams),
                        need_v3b=("patch2d" in fams),
                    )
                    for k in ready_keys:
                        rp, at30, ims = self.registry.forward_single(k, inputs)
                        raw_probs_by_key[k] = rp
                        if k == self.active_model_key:
                            self.last_attn_30 = at30
                            self.last_infer_ms = ims
                            self.force_infer_next_tick = False
                            ran_infer = True

            if self.enable_live_safeguards:
                if ready:
                    for k in eval_keys:
                        if self._is_model_buffer_ready(k):
                            st = self.smoothers[k].step_safeguards_10hz(
                                dt_sec=0.1,
                                raw_prob=raw_probs_by_key.get(k),
                                off_axis=False,
                                talking_filtered=talking_filtered,
                                max_ear=float(max(raw15_row[0], raw15_row[1])),
                                rel_ear=float(re_d),
                                mar=float(raw15_row[5]),
                            )
                            if k == self.active_model_key:
                                self.last_status = st
                            if st["smoothed_prob"] is not None:
                                compare_probs[k] = round(float(st["smoothed_prob"]), 4)
                elif not self.calibrating:
                    w_sec = min(MIN_WARMUP_TICKS / 10.0, len(self.raw15_hist) / 10.0)
                    self.last_status = {
                        "raw_prob": None,
                        "smoothed_prob": None,
                        "state": 0,
                        "class_name": CLASS_NAMES[0],
                        "banner": f"WARMING UP ({w_sec:.1f}s / {MIN_WARMUP_TICKS / 10.0:.1f}s) — Look naturally at camera...",
                        "gate_state": "WARMUP",
                        "gate_label": GATE_LABELS["WARMUP"],
                        "sustain_sec": 0.0,
                        "sustain_progress": 0.0,
                    }
            else:
                for k, rp in raw_probs_by_key.items():
                    st = self.smoothers[k].update(rp)
                    if k == self.active_model_key:
                        self.last_status = st
                    compare_probs[k] = round(float(st["smoothed_prob"]), 4)

        payload = {
            "tick": int(tick_idx),
            "active_model": self.active_model_key,
            "active_hotkey": spec["hotkey"],
            "active_family": spec["family"],
            "active_short_tag": spec["short_tag"],
            "threshold": float(self.smoothers[self.active_model_key].threshold),
            "xyxy_norm": [round(x1 / fw, 4), round(y1 / fh, 4), round(x2 / fw, 4), round(y2 / fh, 4)],
            "contours_norm": contours_norm,
            "face_valid": int(face_valid),
            "fm_valid": int(fm_valid),
            "face_source": face_src,
            "calibrating": bool(self.calibrating),
            "is_calibrated": bool(self.is_calibrated),
            "just_finished_cal": just_finished_cal,
            "calib_progress": round(float(len(self.calib_raw15_rows) / max(1, self.target_calib_ticks)), 4),
            "calib_secs_left": round(max(0.0, (self.target_calib_ticks - len(self.calib_raw15_rows)) / 10.0), 1),
            "ear_mean": round(float(raw15_row[2]), 4),
            "mar": round(float(raw15_row[5]), 4),
            "rel_ear": round(float(re_d), 4),
            "perclos_15s": round(float(pe_d), 4),
            "buffer_ready": bool(ready),
            "ran_infer": ran_infer,
            "infer_ms": round(float(self.last_infer_ms), 2),
            "attn_30": self.last_attn_30,
            "compare_probs": compare_probs,
            "safeguards_enabled": bool(self.enable_live_safeguards),
            "head_turned": bool(off_axis),
            "talking_filtered": bool(talking_filtered),
            "is_yawning": bool(is_yawning),
            "yaw_deg": round(float(yaw_deg), 1),
            "pitch_deg": round(float(pitch_deg), 1),
            "warmup_progress": round(min(1.0, len(self.raw15_hist) / float(MIN_WARMUP_TICKS)), 3),
            **self.last_status,
        }
        if return_images:
            payload.update(encode_insets_b64(roi_gray, eyes_u8, mouth_u8))
        else:
            payload["_roi_gray"] = roi_gray
            payload["_eyes_u8"] = eyes_u8
            payload["_mouth_u8"] = mouth_u8
        return payload


def discover_unseen_samples() -> List[dict]:
    """Locate unseen Fold-5 real-drive (SUST) & UTA clips locally without touching Folds 1-4 training data."""
    samples: List[dict] = []

    sust_manifest = DATA_DIR / "processed" / "sust_ddd" / "sust_video_manifest.csv"
    sust_raw = DATA_DIR / "raw" / "SUST_DDD"
    if sust_manifest.exists() and sust_raw.exists():
        try:
            sdf = pd.read_csv(sust_manifest)
            # Pick strictly locked SUST Fold 5 drivers (sust_p03 & sust_p08)
            for pid, label_int, tag, clip_hint in [
                ("sust_p03", 1, "DROWSY", 120),
                ("sust_p03", 0, "NORMAL", 190),
                ("sust_p08", 1, "DROWSY", 415),
                ("sust_p08", 0, "NORMAL", 425),
            ]:
                sub_g = sdf[(sdf["person_id"] == pid) & (sdf["binary_label"] == label_int) & (~sdf["is_startup_cal_ref"])]
                if not sub_g.empty:
                    idx = (sub_g["clip_num"] - clip_hint).abs().idxmin()
                    row = sub_g.loc[idx]
                    sub_folder = "drowsiness" if label_int == 1 else "not drowsiness"
                    vpath = sust_raw / sub_folder / str(row["filename"])
                    ref_g = sdf[(sdf["person_id"] == pid) & (sdf["is_startup_cal_ref"])]
                    ref_path = None
                    if not ref_g.empty:
                        cand = sust_raw / "not drowsiness" / str(ref_g.iloc[0]["filename"])
                        if cand.exists():
                            ref_path = str(cand)
                    if vpath.exists():
                        samples.append({
                            "sample_id": f"sust_{row['clip_id']}",
                            "label": f"SUST Fold 5 ({pid} | {tag} | {row['duration_sec']:.0f}s Real-Drive)",
                            "domain": "SUST-DDD Fold 5",
                            "true_class": tag,
                            "duration_sec": float(row["duration_sec"]),
                            "video_path": str(vpath),
                            "paired_ref_path": ref_path,
                            "recommended_model": "V4-ZeroCal",
                        })
        except Exception:
            pass

    uta_raw = DATA_DIR / "raw" / "UTA_RLDD"
    if uta_raw.exists():
        # Include two unseen Fold 5 H.264 .mp4 videos for long-horizon StartupCal30s testing
        for sid, cls_fn, tag in [
            ("51", "0.mp4", "NORMAL"),
            ("51", "10.mp4", "DROWSY"),
        ]:
            matches = list(uta_raw.glob(f"Fold5*/{sid}/{cls_fn}"))
            if matches and matches[0].exists():
                samples.append({
                    "sample_id": f"uta_f5_s{sid}_{tag.lower()}",
                    "label": f"UTA Fold 5 (Subject {sid} | {tag} | Full Session)",
                    "domain": "UTA-RLDD Fold 5",
                    "true_class": tag,
                    "duration_sec": 600.0,
                    "video_path": str(matches[0]),
                    "paired_ref_path": None,
                    "recommended_model": "V4-StartupCal30s",
                })

    demo_dir = OUTPUTS_DIR / "demo_videos"
    if demo_dir.exists() and not samples:
        for fn, tag in [
            ("v2_demo_drowsy_unseen_test.mp4", "DROWSY"),
            ("v2_demo_normal_unseen_test.mp4", "NORMAL"),
        ]:
            p = demo_dir / fn
            if p.exists():
                samples.append({
                    "sample_id": f"demo_{p.stem}",
                    "label": f"Unseen Fold 5 Rendered Clip ({tag}, 30s)",
                    "domain": "Demo Clip",
                    "true_class": tag,
                    "duration_sec": 30.0,
                    "video_path": str(p),
                    "paired_ref_path": None,
                    "recommended_model": "V4-ZeroCal",
                })

    return samples


def run_video_analysis_job(
    registry: ModelRegistry,
    job_dir: Path,
    video_path: Path,
    primary_model: str,
    compare_models: List[str],
    threshold: Optional[float],
    calib_mode: str,
    ref_video_path: Optional[Path],
    live_cal_bundle: Optional[dict],
    progress_cb: Optional[Callable[[float, str], None]] = None,
    enable_live_safeguards: bool = True,
) -> dict:
    """Offline 10.0 Hz batch analysis of an uploaded video with Smart Calibration Guard & CSV export."""
    t_job0 = time.perf_counter()
    if progress_cb:
        progress_cb(0.02, "Inspecting video stream & upright orientation...")

    cap_meta = cv2.VideoCapture(str(video_path))
    cap_meta.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    if not cap_meta.isOpened():
        raise RuntimeError(f"Unable to open uploaded video: {video_path.name}")
    native_fps = float(cap_meta.get(cv2.CAP_PROP_FPS)) or 25.0
    total_frames = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT))
    width_raw = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_raw = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ori_prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", 48)
    orientation_meta = int(cap_meta.get(ori_prop)) % 360
    cap_meta.release()

    duration_sec = round(total_frames / max(native_fps, 1.0), 2)
    n_ticks = max(1, int(np.floor(duration_sec * 10.0)))

    # Resolve effective calibration & Smart Guard before building processor
    effective_model = primary_model
    primary_spec = registry.models[primary_model]
    effective_compare = [m for m in compare_models if m in registry.models and m != primary_model]
    calibration_note = ""
    calibration_warning = ""
    start_cal_from_self = False

    if calib_mode == "force_zerocal":
        if primary_spec["needs_cal"]:
            effective_model = primary_spec["zerocal_twin"]
            calibration_note = f"Calibration-free mode active: switched {primary_model} -> {effective_model}."
    elif calib_mode == "reuse_live":
        if live_cal_bundle is not None:
            calibration_note = "Reusing completed 25s Live Webcam unified calibration baseline."
        elif primary_spec["needs_cal"]:
            effective_model = primary_spec["zerocal_twin"]
            calibration_warning = f"No completed live calibration found; auto-switched {primary_model} -> {effective_model}."
    elif calib_mode == "reference_video":
        if ref_video_path is not None and ref_video_path.exists():
            calibration_note = f"Calibrating baselines from uploaded alert reference clip ({ref_video_path.name})."
        elif primary_spec["needs_cal"]:
            effective_model = primary_spec["zerocal_twin"]
            calibration_warning = f"Alert reference clip missing; auto-switched {primary_model} -> {effective_model}."
    elif calib_mode == "first_25s":
        start_cal_from_self = True
        if duration_sec < 45.0:
            calibration_warning = (
                f"Forced first-frames calibration on a short {duration_sec:.1f}s clip: ensure the beginning of the clip is alert driving."
            )
        else:
            calibration_note = "Calibrating unified baseline from the video's first 25.0s."
    else:  # "auto" Smart Calibration Guard
        if ref_video_path is not None and ref_video_path.exists():
            calibration_note = f"Auto-calibrated from paired alert reference clip ({ref_video_path.name})."
        elif primary_spec["needs_cal"]:
            if duration_sec >= 45.0:
                start_cal_from_self = True
                calibration_note = "Smart Guard: calibrating unified baseline from the first 25.0s of this >=45s video."
            else:
                effective_model = primary_spec["zerocal_twin"]
                calibration_warning = (
                    f"Short clip ({duration_sec:.1f}s < 45s) without an alert reference clip: auto-switched "
                    f"{primary_model} -> {effective_model} so drowsy clips cannot calibrate on themselves."
                )

    processor = UnifiedStreamProcessor(
        registry=registry,
        initial_model_key=effective_model,
        calib_seconds=25.0 if duration_sec >= 45.0 else max(3.0, min(15.0, 0.35 * duration_sec)),
        infer_every_n=5,  # 0.5s temporal resolution on offline uploads
        override_threshold=threshold if effective_model == primary_model else None,
        enable_live_safeguards=enable_live_safeguards,
    )

    try:
        upright_deg = resolve_upright_rotation(video_path, orientation_meta, processor.mp_fd)

        if calib_mode == "reuse_live" and live_cal_bundle is not None:
            processor.set_calibration_bundle(live_cal_bundle)
        elif ref_video_path is not None and ref_video_path.exists() and calib_mode in ("auto", "reference_video"):
            if progress_cb:
                progress_cb(0.06, "Extracting unified baseline from alert reference clip...")
            processor.ingest_reference_video(ref_video_path, max_calib_sec=30.0)
            processor.switch_model(effective_model)
        elif not start_cal_from_self:
            processor.calibrating = False

        # Disable calibrated compare models if no calibration is available
        active_compare: List[str] = []
        for ck in effective_compare:
            cspec = registry.models[ck]
            if cspec["needs_cal"] and not (processor.is_calibrated or start_cal_from_self):
                twin = cspec["zerocal_twin"]
                if twin != effective_model and twin not in active_compare:
                    active_compare.append(twin)
            else:
                active_compare.append(ck)

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        step_native = native_fps / 10.0
        last_read_idx = -1
        last_fr = None
        upright_w, upright_h = width_raw, height_raw

        timeline_rows: List[dict] = []
        insets_by_tick: Dict[str, dict] = {}
        eval_keys = [effective_model] + active_compare
        compare_series: Dict[str, List[Optional[float]]] = {k: [] for k in eval_keys}

        for tick_idx in range(n_ticks):
            f_idx = min(total_frames - 1, int(round(tick_idx * step_native)))
            if f_idx != last_read_idx:
                while last_read_idx < f_idx:
                    ret, fr = cap.read()
                    last_read_idx += 1
                    if not ret or fr is None:
                        break
                    last_fr = fr
            if last_fr is None:
                break

            frame_u = rotate_frame(last_fr, upright_deg)
            upright_h, upright_w = frame_u.shape[:2]
            need_img = (tick_idx % 5 == 0) or (tick_idx == n_ticks - 1)
            res = processor.process_frame_10hz(
                frame_u,
                tick_idx=tick_idx,
                compare_models=active_compare,
                return_images=need_img,
            )

            t_sec = round(tick_idx / 10.0, 2)
            row = {
                "tick": tick_idx,
                "time_sec": t_sec,
                "model_key": effective_model,
                "calibrating": res["calibrating"],
                "is_calibrated": res["is_calibrated"],
                "buffer_ready": res["buffer_ready"],
                "face_valid": res["face_valid"],
                "fm_valid": res["fm_valid"],
                "ear_mean": res["ear_mean"],
                "mar": res["mar"],
                "rel_ear": res["rel_ear"],
                "perclos_15s": res["perclos_15s"],
                "raw_prob": res["raw_prob"],
                "smoothed_prob": res["smoothed_prob"],
                "threshold": res["threshold"],
                "state": res["state"],
                "class_name": res["class_name"],
                "gate_state": res["gate_state"],
                "gate_label": res["gate_label"],
                "head_turned": res["head_turned"],
                "talking_filtered": res["talking_filtered"],
                "yaw_deg": res["yaw_deg"],
                "pitch_deg": res["pitch_deg"],
                "sustain_sec": res["sustain_sec"],
                "banner": res["banner"],
                "xyxy_norm": res["xyxy_norm"],
                "attn_30": res["attn_30"] if (res["ran_infer"] or tick_idx == n_ticks - 1) else None,
            }
            if res["compare_probs"]:
                for k, pv in res["compare_probs"].items():
                    compare_series[k].append(pv)
            else:
                for k in eval_keys:
                    prev = compare_series[k][-1] if compare_series[k] else None
                    compare_series[k].append(prev)
            row["compare_probs"] = {k: compare_series[k][-1] for k in eval_keys}
            timeline_rows.append(row)

            if need_img:
                insets_by_tick[str(tick_idx)] = {
                    "roi_b64": res.get("roi_b64", ""),
                    "eyes_b64": res.get("eyes_b64", ""),
                    "mouth_b64": res.get("mouth_b64", ""),
                    "contours_norm": res["contours_norm"],
                }

            if progress_cb and (tick_idx % 20 == 0 or tick_idx == n_ticks - 1):
                pct = 0.08 + 0.88 * ((tick_idx + 1) / float(n_ticks))
                progress_cb(pct, f"Analyzing 10.0 Hz frames ({tick_idx + 1}/{n_ticks})...")

        cap.release()
    finally:
        processor.close()

    df_tl = pd.DataFrame(timeline_rows)
    csv_path = job_dir / "timeline.csv"
    csv_cols = [
        "tick", "time_sec", "model_key", "calibrating", "is_calibrated", "face_valid",
        "fm_valid", "ear_mean", "mar", "rel_ear", "perclos_15s", "raw_prob", "smoothed_prob",
        "threshold", "state", "class_name", "gate_state", "gate_label", "yaw_deg", "pitch_deg",
        "talking_filtered", "sustain_sec",
    ]
    for ck in eval_keys:
        df_tl[f"prob_{ck}"] = [r["compare_probs"].get(ck) for r in timeline_rows]
        if f"prob_{ck}" not in csv_cols:
            csv_cols.append(f"prob_{ck}")
    df_tl[csv_cols].to_csv(csv_path, index=False)

    mon = df_tl[~df_tl["calibrating"] & df_tl["smoothed_prob"].notna()]
    drowsy_ticks = int((mon["state"] == 1).sum()) if not mon.empty else 0
    mon_secs = round(len(mon) / 10.0, 1)
    drowsy_secs = round(drowsy_ticks / 10.0, 1)
    drowsy_pct = round(100.0 * drowsy_ticks / max(1, len(mon)), 1) if not mon.empty else 0.0
    alert_episodes = int((mon["state"].diff().fillna(mon["state"].iloc[0] if not mon.empty else 0) == 1).sum()) if not mon.empty else 0
    peak_prob = round(float(mon["smoothed_prob"].max()), 4) if not mon.empty else 0.0
    mean_prob = round(float(mon["smoothed_prob"].mean()), 4) if not mon.empty else 0.0
    mean_rel_ear = round(float(df_tl["rel_ear"].mean()), 4) if not df_tl.empty else 1.0
    peak_perclos = round(float(df_tl["perclos_15s"].max()), 4) if not df_tl.empty else 0.0
    verdict = "DROWSY DETECTED" if (drowsy_ticks > 0 or mean_prob >= float(processor.smoothers[effective_model].threshold)) else "NORMAL"

    compare_summary = []
    for k in eval_keys:
        probs_k = pd.Series(compare_series[k]).dropna()
        thr_k = float(processor.smoothers[k].threshold)
        mean_k = float(probs_k.mean()) if not probs_k.empty else 0.0
        max_k = float(probs_k.max()) if not probs_k.empty else 0.0
        pct_k = 100.0 * float((probs_k >= thr_k).mean()) if not probs_k.empty else 0.0
        compare_summary.append({
            "model_key": k,
            "threshold": thr_k,
            "mean_prob": round(mean_k, 4),
            "peak_prob": round(max_k, 4),
            "pct_above_thr": round(pct_k, 1),
            "verdict": "DROWSY" if pct_k >= 10.0 or mean_k >= thr_k else "NORMAL",
        })

    elapsed = max(1e-3, time.perf_counter() - t_job0)
    summary = {
        "requested_model": primary_model,
        "effective_model": effective_model,
        "threshold": float(processor.smoothers[effective_model].threshold),
        "calibration_note": calibration_note,
        "calibration_warning": calibration_warning,
        "duration_sec": duration_sec,
        "n_ticks": int(len(timeline_rows)),
        "upright_deg": int(upright_deg),
        "orientation_meta": int(orientation_meta),
        "upright_size": [int(upright_w), int(upright_h)],
        "monitored_sec": mon_secs,
        "drowsy_sec": drowsy_secs,
        "drowsy_pct": drowsy_pct,
        "alert_episodes": alert_episodes,
        "peak_prob": peak_prob,
        "mean_prob": mean_prob,
        "mean_rel_ear": mean_rel_ear,
        "peak_perclos_15s": peak_perclos,
        "verdict": verdict,
        "processing_sec": round(elapsed, 2),
        "processing_fps": round(len(timeline_rows) / elapsed, 1),
        "compare_summary": compare_summary,
    }

    result_payload = {
        "summary": summary,
        "timeline": timeline_rows,
        "insets": insets_by_tick,
    }
    with open(job_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f)
    if progress_cb:
        progress_cb(1.0, "Completed analysis.")
    return result_payload


def render_annotated_mp4(job_dir: Path, video_path: Path) -> Path:
    """Render a compact 960x540 10.0 FPS annotated MP4 report from a completed upload job."""
    out_mp4 = job_dir / f"annotated_{job_dir.name}.mp4"
    if out_mp4.exists() and out_mp4.stat().st_size > 1024:
        return out_mp4

    with open(job_dir / "result.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    summary = res["summary"]
    timeline = res["timeline"]
    upright_deg = int(summary.get("upright_deg", 0))
    model_lbl = summary["effective_model"]

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step_native = native_fps / 10.0

    w, h = 960, 540
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not initialize MP4 VideoWriter.")

    last_read_idx = -1
    last_fr = None
    try:
        for row in timeline:
            t_idx = int(row["tick"])
            f_idx = min(total_frames - 1, int(round(t_idx * step_native)))
            if f_idx != last_read_idx:
                while last_read_idx < f_idx:
                    ret, fr = cap.read()
                    last_read_idx += 1
                    if not ret or fr is None:
                        break
                    last_fr = fr
            if last_fr is None:
                break

            frame = rotate_frame(last_fr, upright_deg)
            canvas = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
            bh = 46
            sp = row["smoothed_prob"]
            thr = float(row["threshold"])
            if row["calibrating"]:
                bcol, btxt, box_col = (165, 105, 18), "CALIBRATING BASELINE...", (240, 190, 40)
            elif not row["buffer_ready"]:
                bcol, btxt, box_col = (70, 75, 85), "WARMING UP TEMPORAL BUFFER...", (220, 180, 50)
            elif row.get("gate_state") == "HEAD_TURNED":
                bcol, btxt, box_col = (130, 72, 58), GATE_HEAD_TURNED_BANNER, (220, 140, 110)
            elif int(row["state"]) == 1:
                bcol, btxt, box_col = (28, 28, 195), ALERT_BANNERS[1], (45, 45, 240)
            elif row.get("gate_state") == "WARNING":
                bcol, btxt, box_col = (22, 115, 185), row.get("banner") or "WARNING: Drowsiness signs building...", (45, 185, 245)
            elif row.get("gate_state") == "TALKING_FILTERED":
                bcol, btxt, box_col = (128, 92, 24), GATE_TALKING_BANNER, (240, 195, 65)
            else:
                bcol, btxt, box_col = (34, 118, 48), ALERT_BANNERS[0], (60, 215, 85)

            cv2.rectangle(canvas, (0, 0), (w, bh), bcol, -1)
            cv2.putText(canvas, btxt, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

            # Video viewport on left
            px, py, pw, ph = 14, bh + 12, 560, h - bh - 44
            cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (10, 12, 16), -1)
            ih, iw = frame.shape[:2]
            sc = min(pw / float(iw), ph / float(ih))
            nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
            ox, oy = px + (pw - nw) // 2, py + (ph - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

            bx1, by1, bx2, by2 = row["xyxy_norm"]
            cv2.rectangle(
                canvas,
                (max(px, int(ox + bx1 * nw)), max(py, int(oy + by1 * nh))),
                (min(px + pw - 1, int(ox + bx2 * nw)), min(py + ph - 1, int(oy + by2 * nh))),
                box_col,
                2,
            )

            # Telemetry panel on right
            rx, rw = px + pw + 14, w - (px + pw + 28)
            cv2.rectangle(canvas, (rx, py), (rx + rw, py + ph), (28, 34, 44), -1)
            lines = [
                f"Model     : {model_lbl}",
                f"Time      : {row['time_sec']:.1f} s  (State: {row['class_name']})",
                f"P(DROWSY) : {sp:.3f}  |  Thr: {thr:.2f}" if sp is not None else f"P(DROWSY) : ---  |  Thr: {thr:.2f}",
                f"rel_ear   : {row['rel_ear']:.2f}  |  PERCLOS_15s: {row['perclos_15s']:.2f}",
                f"Verdict   : {summary['verdict']} ({summary['drowsy_pct']:.1f}%)",
            ]
            ty = py + 36
            for ln in lines:
                cv2.putText(canvas, ln, (rx + 14, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
                ty += 34

            # Probability bar
            pbar_x, pbar_y, pbar_w, pbar_h = rx + 14, ty + 18, rw - 28, 28
            cv2.rectangle(canvas, (pbar_x, pbar_y), (pbar_x + pbar_w, pbar_y + pbar_h), (16, 18, 24), -1)
            if sp is not None and not row["calibrating"]:
                fill_col = (40, 40, 220) if sp >= thr else (60, 195, 85)
                cv2.rectangle(canvas, (pbar_x, pbar_y), (pbar_x + int(round(max(0.0, min(1.0, sp)) * pbar_w)), pbar_y + pbar_h), fill_col, -1)
            tx = pbar_x + int(round(thr * pbar_w))
            cv2.line(canvas, (tx, pbar_y - 5), (tx, pbar_y + pbar_h + 5), (0, 230, 255), 2)
            cv2.rectangle(canvas, (pbar_x, pbar_y), (pbar_x + pbar_w, pbar_y + pbar_h), (140, 150, 165), 1)
            cv2.putText(canvas, "P(DROWSY) vs Threshold", (pbar_x + 8, pbar_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 244, 250), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Academic Research Prototype Only -- Not a Certified Automotive Safety System", (14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 182, 195), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        cap.release()
        writer.release()
    return out_mp4
