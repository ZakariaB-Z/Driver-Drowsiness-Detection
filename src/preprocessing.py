"""Orientation-normalized UTA-RLDD discovery, MediaPipe face ROI cropping, and atomic .npy export."""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from .config import (
    EXCLUDED_NATIVE_LABEL,
    NATIVE_TO_BINARY,
    RAW_DATA_DIR,
    ROI_SIZE,
    TARGET_FPS,
    TEST_FOLDS,
    TRAIN_FOLDS,
    VAL_FOLDS,
)

_WORKER_MP_DETECTOR = None
_WORKER_HAAR = None

_VALID_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def _get_haar_cascade() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    return cv2.CascadeClassifier(cascade_path)


def _create_mp_face_detector():
    return mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5,
    )


def _init_preprocess_worker() -> None:
    """Initialize MediaPipe and Haar detectors once per ProcessPoolExecutor worker."""
    global _WORKER_MP_DETECTOR, _WORKER_HAAR
    _WORKER_MP_DETECTOR = _create_mp_face_detector()
    _WORKER_HAAR = _get_haar_cascade()


def rotate_frame(frame: np.ndarray, deg: int) -> np.ndarray:
    """Rotate frame clockwise by 0, 90, 180, or 270 degrees."""
    deg = int(deg) % 360
    if deg == 0:
        return frame
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _assign_split(fold: str, native_label: int) -> str:
    if native_label == EXCLUDED_NATIVE_LABEL:
        return "excluded_class_5"
    if fold in TRAIN_FOLDS:
        return "train"
    if fold in VAL_FOLDS:
        return "val"
    if fold in TEST_FOLDS:
        return "test"
    raise ValueError(f"Unexpected fold '{fold}'")


def discover_uta_rldd_videos(raw_root: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Scan UTA_RLDD fold folders and inspect video metadata without modifying raw files."""
    records: List[Dict] = []
    raw_root = Path(raw_root)

    for dirpath, _, filenames in os.walk(raw_root):
        for fn in sorted(filenames):
            ext = os.path.splitext(fn)[1]
            if ext.lower() not in _VALID_EXTENSIONS:
                continue

            fp = Path(dirpath) / fn
            rel_parts = fp.relative_to(raw_root).parts
            if len(rel_parts) < 3:
                continue

            fold_part = rel_parts[0]
            fold = fold_part.split("_")[0]
            subject_id = str(rel_parts[1]).zfill(2)
            stem = fp.stem
            native_label = int(stem.split("_")[0])
            binary_label = NATIVE_TO_BINARY.get(native_label, -1)
            split = _assign_split(fold, native_label)
            video_id = f"{fold}_s{subject_id}_{stem}"

            cap = cv2.VideoCapture(str(fp))
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            ok_open = bool(cap.isOpened())
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            native_fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ori_prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", 48)
            orientation_meta = int(cap.get(ori_prop)) % 360
            ret, first_frame = cap.read()
            is_readable = bool(ok_open and ret and first_frame is not None and frame_count > 0 and native_fps > 0)
            cap.release()

            duration_sec = round(frame_count / native_fps, 2) if native_fps > 0 else 0.0
            records.append(
                {
                    "video_id": video_id,
                    "fold": fold,
                    "fold_part": fold_part,
                    "subject_id": subject_id,
                    "filename": fn,
                    "extension": ext,
                    "stem": stem,
                    "native_label": native_label,
                    "binary_label": binary_label,
                    "split": split,
                    "filepath": str(fp),
                    "file_size_mb": round(fp.stat().st_size / 1e6, 2),
                    "width": width,
                    "height": height,
                    "native_fps": round(native_fps, 3),
                    "frame_count": frame_count,
                    "duration_sec": duration_sec,
                    "orientation_meta": orientation_meta,
                    "is_readable": is_readable,
                }
            )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["fold", "subject_id", "native_label", "filename"]).reset_index(drop=True)
    return df


def _downscale_for_detection(frame_bgr: np.ndarray, max_side: int = 360) -> Tuple[np.ndarray, float]:
    h, w = frame_bgr.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return frame_bgr, 1.0
    scale = max_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def resolve_upright_rotation(
    video_path: Path,
    orientation_meta: int,
    mp_detector,
) -> int:
    """Verify upright orientation using metadata first, then a 5-frame multi-angle probe."""
    orientation_meta = int(orientation_meta) % 360
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    probe_frames: List[np.ndarray] = []
    for frac in (0.10, 0.30, 0.50, 0.70, 0.90):
        idx = max(0, min(total_frames - 1, int(total_frames * frac)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            small, _ = _downscale_for_detection(frame, max_side=360)
            probe_frames.append(small)
    cap.release()

    if not probe_frames:
        return orientation_meta

    def _score_angle(deg: int) -> Tuple[int, float]:
        hits = 0
        conf_sum = 0.0
        for fr in probe_frames:
            rot = rotate_frame(fr, deg)
            rgb = cv2.cvtColor(rot, cv2.COLOR_BGR2RGB)
            res = mp_detector.process(rgb)
            if res.detections:
                best_det = max(res.detections, key=lambda d: d.score[0])
                hits += 1
                conf_sum += float(best_det.score[0])
        return hits, conf_sum

    meta_hits, meta_sum = _score_angle(orientation_meta)
    meta_mean = meta_sum / max(1, meta_hits)
    if meta_hits >= min(3, len(probe_frames)) and meta_mean >= 0.70:
        return orientation_meta

    best_deg = orientation_meta
    best_score = meta_sum
    for deg in (0, 90, 180, 270):
        if deg == orientation_meta:
            continue
        _, s = _score_angle(deg)
        if s > best_score + 0.15:
            best_score = s
            best_deg = deg
    return best_deg


class FaceROICropper:
    """Temporal EMA-smoothed face detector with Haar, occlusion hold, and central-prior fallbacks."""

    def __init__(
        self,
        mp_detector,
        haar_cascade: cv2.CascadeClassifier,
        roi_size: int = ROI_SIZE,
        ema_alpha: float = 0.30,
        max_hold_frames: int = 15,
    ) -> None:
        self.mp_detector = mp_detector
        self.haar_cascade = haar_cascade
        self.roi_size = int(roi_size)
        self.ema_alpha = float(ema_alpha)
        self.max_hold_frames = int(max_hold_frames)

        self.ema_box: Optional[Tuple[float, float, float]] = None
        self.miss_streak: int = 0

    def _update_ema(self, cx: float, cy: float, side: float) -> Tuple[float, float, float]:
        if self.ema_box is None:
            self.ema_box = (cx, cy, side)
        else:
            a = self.ema_alpha
            px, py, ps = self.ema_box
            self.ema_box = (
                a * cx + (1.0 - a) * px,
                a * cy + (1.0 - a) * py,
                a * side + (1.0 - a) * ps,
            )
        self.miss_streak = 0
        return self.ema_box

    def detect_box(self, upright_bgr: np.ndarray) -> Tuple[Tuple[float, float, float], int, str]:
        """Detect or fallback-estimate square face ROI (cx, cy, side) on upright frame."""
        h, w = upright_bgr.shape[:2]
        small, _ = _downscale_for_detection(upright_bgr, max_side=360)

        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res = self.mp_detector.process(rgb_small)
        if res.detections:
            det = max(res.detections, key=lambda d: d.score[0])
            rbox = det.location_data.relative_bounding_box
            bw = max(0.05, float(rbox.width))
            bh = max(0.05, float(rbox.height))
            xmin = float(rbox.xmin)
            ymin = float(rbox.ymin)
            cx = (xmin + 0.50 * bw) * w
            cy = (ymin + 0.45 * bh) * h
            side = max(bw * w, bh * h) * 1.25
            return self._update_ema(cx, cy, side), 1, "mediapipe"

        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sh, sw = gray_small.shape[:2]
        min_dim = max(24, int(round(0.12 * min(sh, sw))))
        faces = self.haar_cascade.detectMultiScale(
            gray_small,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_dim, min_dim),
        )
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            sx = w / float(sw)
            sy = h / float(sh)
            cx = (x + 0.50 * fw) * sx
            cy = (y + 0.45 * fh) * sy
            side = max(fw * sx, fh * sy) * 1.25
            return self._update_ema(cx, cy, side), 1, "haar"

        self.miss_streak += 1
        if self.ema_box is not None and self.miss_streak <= self.max_hold_frames:
            return self.ema_box, 0, "ema_hold"

        fallback_box = (0.50 * w, 0.45 * h, 0.55 * min(w, h))
        return fallback_box, 0, "central_prior"

    def crop_and_resize_gray(
        self,
        upright_bgr: np.ndarray,
        box: Tuple[float, float, float],
    ) -> np.ndarray:
        """Crop square ROI with border replication, convert to BT.601 grayscale, and resize."""
        h, w = upright_bgr.shape[:2]
        cx, cy, side = box
        side = max(16.0, float(side))
        half = 0.5 * side

        x1 = int(round(cx - half))
        y1 = int(round(cy - half))
        x2 = int(round(cx + half))
        y2 = int(round(cy + half))

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)

        cx1 = max(0, x1)
        cy1 = max(0, y1)
        cx2 = min(w, x2)
        cy2 = min(h, y2)

        patch = upright_bgr[cy1:cy2, cx1:cx2]
        if patch.size == 0:
            patch = upright_bgr
        elif pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            patch = cv2.copyMakeBorder(
                patch,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REPLICATE,
            )

        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        interp = cv2.INTER_AREA if min(gray.shape[:2]) >= self.roi_size else cv2.INTER_LINEAR
        return cv2.resize(gray, (self.roi_size, self.roi_size), interpolation=interp)

    def process_frame(self, upright_bgr: np.ndarray) -> Tuple[np.ndarray, int, Tuple[int, int, int, int], str]:
        """Run detection + grayscale crop; returns (gray_roi, is_valid, xyxy_box, source)."""
        box, is_valid, source = self.detect_box(upright_bgr)
        roi = self.crop_and_resize_gray(upright_bgr, box)
        cx, cy, side = box
        half = 0.5 * side
        xyxy = (
            int(round(cx - half)),
            int(round(cy - half)),
            int(round(cx + half)),
            int(round(cy + half)),
        )
        return roi, is_valid, xyxy, source


def extract_preview_crops(
    video_path: Path,
    orientation_meta: int,
    frame_fractions: Tuple[float, ...] = (0.20, 0.50, 0.80),
    roi_size: int = ROI_SIZE,
) -> Dict:
    """Extract upright BGR frames, bounding boxes, and grayscale ROIs for visual inspection."""
    mp_det = _create_mp_face_detector()
    haar = _get_haar_cascade()
    try:
        upright_deg = resolve_upright_rotation(Path(video_path), orientation_meta, mp_det)
        cropper = FaceROICropper(mp_det, haar, roi_size=roi_size)

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        samples = []
        for frac in frame_fractions:
            idx = max(0, min(total_frames - 1, int(total_frames * frac)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, raw_bgr = cap.read()
            if not ret or raw_bgr is None:
                continue
            upright_bgr = rotate_frame(raw_bgr, upright_deg)
            roi_gray, is_valid, xyxy, source = cropper.process_frame(upright_bgr)
            samples.append(
                {
                    "frame_idx": idx,
                    "fraction": frac,
                    "raw_bgr": raw_bgr,
                    "upright_bgr": upright_bgr,
                    "roi_gray": roi_gray,
                    "is_valid": is_valid,
                    "xyxy": xyxy,
                    "source": source,
                }
            )
        cap.release()
    finally:
        mp_det.close()

    return {"upright_deg": upright_deg, "samples": samples}


def process_single_video(task: Dict) -> Dict:
    """Extract 10-FPS 160x160 uint8 grayscale ROI sequence atomically with resume support."""
    video_id = task["video_id"]
    video_path = Path(task["filepath"])
    seq_dir = Path(task["seq_dir"])
    roi_size = int(task.get("roi_size", ROI_SIZE))
    target_fps = float(task.get("target_fps", TARGET_FPS))
    orientation_meta = int(task["orientation_meta"])

    npy_path = seq_dir / f"{video_id}.npy"
    valid_path = seq_dir / f"{video_id}_valid.npy"
    meta_path = seq_dir / f"{video_id}_meta.json"

    if npy_path.exists() and valid_path.exists() and meta_path.exists():
        try:
            arr = np.load(str(npy_path), mmap_mode="r")
            val_arr = np.load(str(valid_path), mmap_mode="r")
            if arr.ndim == 3 and arr.shape[1:] == (roi_size, roi_size) and len(val_arr) == arr.shape[0]:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta["resumed"] = True
                return meta
        except Exception:
            pass

    mp_det = _WORKER_MP_DETECTOR
    haar = _WORKER_HAAR
    own_detector = mp_det is None
    if own_detector:
        mp_det = _create_mp_face_detector()
        haar = _get_haar_cascade()

    try:
        upright_deg = resolve_upright_rotation(video_path, orientation_meta, mp_det)
        cropper = FaceROICropper(mp_det, haar, roi_size=roi_size)

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        step_ratio = native_fps / target_fps
        n_expected = int(np.floor((max(1, frame_count) - 1) / step_ratio)) + 1
        target_indices = [int(round(k * step_ratio)) for k in range(n_expected)]

        frames_out = np.empty((len(target_indices), roi_size, roi_size), dtype=np.uint8)
        valid_out = np.empty((len(target_indices),), dtype=np.uint8)

        source_counts = {"mediapipe": 0, "haar": 0, "ema_hold": 0, "central_prior": 0}
        raw_idx = 0
        out_idx = 0
        next_target = target_indices[0] if target_indices else -1

        while out_idx < len(target_indices):
            grabbed = cap.grab()
            if not grabbed:
                break
            if raw_idx == next_target:
                ret, raw_bgr = cap.retrieve()
                if not ret or raw_bgr is None:
                    break
                upright_bgr = rotate_frame(raw_bgr, upright_deg)
                roi, is_valid, _, source = cropper.process_frame(upright_bgr)
                frames_out[out_idx] = roi
                valid_out[out_idx] = is_valid
                source_counts[source] += 1
                out_idx += 1
                while out_idx < len(target_indices) and target_indices[out_idx] <= raw_idx:
                    # Guard against duplicate target indices if native_fps < target_fps
                    frames_out[out_idx] = roi
                    valid_out[out_idx] = is_valid
                    out_idx += 1
                next_target = target_indices[out_idx] if out_idx < len(target_indices) else -1
            raw_idx += 1

        cap.release()
    finally:
        if own_detector:
            mp_det.close()

    frames_out = frames_out[:out_idx]
    valid_out = valid_out[:out_idx]

    meta = {
        "video_id": video_id,
        "fold": task["fold"],
        "subject_id": task["subject_id"],
        "native_label": int(task["native_label"]),
        "binary_label": int(task["binary_label"]),
        "split": task["split"],
        "native_fps": round(native_fps, 3),
        "orientation_meta": orientation_meta,
        "resolved_rotation": int(upright_deg),
        "n_sampled_frames": int(out_idx),
        "valid_face_ratio": round(float(valid_out.mean()), 4) if out_idx > 0 else 0.0,
        "source_counts": source_counts,
        "npy_file": npy_path.name,
        "npy_size_mb": round(frames_out.nbytes / 1e6, 2),
        "resumed": False,
    }

    # Atomic writes: temp filenames MUST end in .npy so np.save does not append another .npy
    tmp_valid = seq_dir / f"{video_id}_valid.tmp.npy"
    tmp_meta = seq_dir / f"{video_id}_meta.tmp.json"
    tmp_npy = seq_dir / f"{video_id}.tmp.npy"

    np.save(str(tmp_valid), valid_out)
    os.replace(str(tmp_valid), str(valid_path))

    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(str(tmp_meta), str(meta_path))

    np.save(str(tmp_npy), frames_out)
    os.replace(str(tmp_npy), str(npy_path))

    return meta
