"""Modular streaming inference pipeline and dashboard frame renderer for unseen videos and webcams."""

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch

from .config import ALERT_BANNERS, CLASS_NAMES, CLIP_LEN, ROI_SIZE, TARGET_FPS
from .explainability import TemporalAlertSmoother
from .preprocessing import (
    FaceROICropper,
    _create_mp_face_detector,
    _get_haar_cascade,
    resolve_upright_rotation,
    rotate_frame,
)


class StreamingDrowsinessPipeline:
    """
    O(1)-per-frame streaming drowsiness detector using a rolling 30-frame embedding
    ring buffer, single-frame 1-channel ResNet-18 encoding, BiGRU+Attention inference,
    and EMA + consecutive-window hysteresis alert smoothing.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        norm_stats: Dict[str, float],
        threshold: float,
        roi_size: int = ROI_SIZE,
        clip_len: int = CLIP_LEN,
        infer_every_n_frames: int = 10,
        ema_alpha: float = 0.40,
        consec_trigger: int = 3,
        consec_clear: int = 2,
        hysteresis_margin: float = 0.05,
        device: str = "cuda",
    ) -> None:
        self.model = model
        self.model.eval()
        self.mean = float(norm_stats["mean"])
        self.std = float(norm_stats["std"])
        self.threshold = float(threshold)
        self.roi_size = int(roi_size)
        self.clip_len = int(clip_len)
        self.infer_every_n_frames = int(infer_every_n_frames)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.mp_detector = _create_mp_face_detector()
        self.haar_cascade = _get_haar_cascade()
        self.cropper = FaceROICropper(self.mp_detector, self.haar_cascade, roi_size=self.roi_size)
        self.smoother = TemporalAlertSmoother(
            threshold=self.threshold,
            ema_alpha=ema_alpha,
            consec_trigger=consec_trigger,
            consec_clear=consec_clear,
            hysteresis_margin=hysteresis_margin,
        )
        self.emb_buffer: deque = deque(maxlen=self.clip_len)
        self.last_status: Dict = {
            "raw_prob": np.nan,
            "smoothed_prob": np.nan,
            "state": 0,
            "class_name": CLASS_NAMES[0],
            "banner": ALERT_BANNERS[0],
        }

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self.mp_detector is not None:
            self.mp_detector.close()
            self.mp_detector = None

    def reset(self) -> None:
        """Reset cropper, embedding ring buffer, and alert smoother for a new stream."""
        self.cropper.ema_box = None
        self.cropper.miss_streak = 0
        self.smoother.reset()
        self.emb_buffer.clear()
        self.last_status = {
            "raw_prob": np.nan,
            "smoothed_prob": np.nan,
            "state": 0,
            "class_name": CLASS_NAMES[0],
            "banner": ALERT_BANNERS[0],
        }

    def process_upright_frame(self, upright_bgr: np.ndarray, sample_idx: int) -> Dict:
        """Process one upright BGR frame at 10-FPS cadence and update alert state."""
        roi_gray, is_valid, xyxy, detector_source = self.cropper.process_frame(upright_bgr)

        x = torch.from_numpy(roi_gray).to(device=self.device, dtype=torch.float32)
        x = ((x / 255.0) - self.mean) / self.std
        x_4d = x.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    emb = self.model.encode_frames(x_4d)
            else:
                emb = self.model.encode_frames(x_4d)
        self.emb_buffer.append(emb.squeeze(0).float())

        buffer_ready = len(self.emb_buffer) == self.clip_len
        updated_this_step = False
        if buffer_ready and ((sample_idx + 1 - self.clip_len) % self.infer_every_n_frames == 0):
            emb_3d = torch.stack(list(self.emb_buffer), dim=0).unsqueeze(0)  # [1, T, 512]
            with torch.no_grad():
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, _ = self.model.forward_from_embeddings(emb_3d)
                else:
                    logits, _ = self.model.forward_from_embeddings(emb_3d)
                raw_prob = float(torch.sigmoid(logits.squeeze()).item())
            self.last_status = self.smoother.update(raw_prob)
            updated_this_step = True

        return {
            "roi_gray": roi_gray,
            "xyxy": xyxy,
            "is_valid": int(is_valid),
            "detector_source": detector_source,
            "buffer_ready": buffer_ready,
            "updated_this_step": updated_this_step,
            "raw_prob": self.last_status["raw_prob"],
            "smoothed_prob": self.last_status["smoothed_prob"],
            "state": int(self.last_status["state"]),
            "class_name": self.last_status["class_name"],
            "banner": self.last_status["banner"],
        }

    def run_on_video_file(
        self,
        video_path: Path,
        orientation_meta: int = 0,
        start_sec: float = 0.0,
        max_seconds: Optional[float] = 90.0,
        target_fps: float = TARGET_FPS,
        collect_frames: bool = False,
        render_stride: int = 1,
    ) -> Dict:
        """Stream an unseen video file end-to-end from start_sec for max_seconds."""
        self.reset()
        video_path = Path(video_path)
        upright_deg = resolve_upright_rotation(video_path, orientation_meta, self.mp_detector)

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start_raw = max(0, int(round(start_sec * native_fps)))
        if start_raw > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_raw)

        avail_sec = max(0.0, (total_frames - start_raw) / max(1e-3, native_fps))
        run_sec = avail_sec if max_seconds is None else min(float(max_seconds), avail_sec)
        n_target = max(1, int(np.floor(run_sec * target_fps)))
        step_ratio = native_fps / target_fps
        target_offsets = [int(round(k * step_ratio)) for k in range(n_target)]

        timeline_rows: List[Dict] = []
        rendered_frames: List[np.ndarray] = []
        raw_offset = 0
        sample_idx = 0

        while sample_idx < len(target_offsets):
            grabbed = cap.grab()
            if not grabbed:
                break
            if raw_offset == target_offsets[sample_idx]:
                ret, raw_bgr = cap.retrieve()
                if not ret or raw_bgr is None:
                    break
                upright_bgr = rotate_frame(raw_bgr, upright_deg)
                step_info = self.process_upright_frame(upright_bgr, sample_idx)
                time_sec = round(start_sec + (sample_idx / target_fps), 2)
                timeline_rows.append(
                    {
                        "sample_idx": sample_idx,
                        "time_sec": time_sec,
                        "is_valid": step_info["is_valid"],
                        "detector_source": step_info["detector_source"],
                        "buffer_ready": step_info["buffer_ready"],
                        "updated_this_step": step_info["updated_this_step"],
                        "raw_prob": step_info["raw_prob"],
                        "smoothed_prob": step_info["smoothed_prob"],
                        "state": step_info["state"],
                        "class_name": step_info["class_name"],
                        "banner": step_info["banner"],
                    }
                )
                if collect_frames and (sample_idx % max(1, render_stride) == 0):
                    rendered_frames.append(
                        render_annotated_dashboard_frame(
                            upright_bgr=upright_bgr,
                            step_info=step_info,
                            threshold=self.threshold,
                            time_sec=time_sec,
                        )
                    )
                sample_idx += 1
                while sample_idx < len(target_offsets) and target_offsets[sample_idx] <= raw_offset:
                    sample_idx += 1
            raw_offset += 1

        cap.release()
        timeline_df = pd.DataFrame(timeline_rows)
        return {
            "video_path": str(video_path),
            "upright_deg": upright_deg,
            "native_fps": round(native_fps, 2),
            "timeline_df": timeline_df,
            "rendered_frames": rendered_frames,
        }


def render_annotated_dashboard_frame(
    upright_bgr: np.ndarray,
    step_info: Dict,
    threshold: float,
    time_sec: Optional[float] = None,
    canvas_width: int = 960,
    canvas_height: int = 560,
) -> np.ndarray:
    """Compose a fixed-size annotated BGR dashboard frame with ROI inset and exact alert banner."""
    canvas = np.full((canvas_height, canvas_width, 3), (24, 28, 36), dtype=np.uint8)

    banner_h = 54
    footer_h = 30
    state = int(step_info["state"])
    ready = bool(step_info["buffer_ready"])

    if not ready:
        banner_color = (70, 75, 85)
        banner_text = "BUFFERING 3.0s TEMPORAL WINDOW (WARMING UP)..."
        box_color = (220, 180, 50)
    elif state == 1:
        banner_color = (28, 28, 195)  # High-contrast red in BGR
        banner_text = ALERT_BANNERS[1]
        box_color = (40, 40, 240)
    else:
        banner_color = (34, 118, 48)  # Dark green in BGR
        banner_text = ALERT_BANNERS[0]
        box_color = (60, 215, 85)

    cv2.rectangle(canvas, (0, 0), (canvas_width, banner_h), banner_color, -1)
    cv2.putText(
        canvas,
        banner_text,
        (16, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Left panel: letterboxed upright driver view with face ROI box
    panel_x, panel_y = 14, banner_h + 12
    panel_w, panel_h = 576, canvas_height - banner_h - footer_h - 24
    cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (12, 14, 18), -1)

    fh, fw = upright_bgr.shape[:2]
    scale = min(panel_w / float(fw), panel_h / float(fh))
    nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
    resized = cv2.resize(upright_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    ox = panel_x + (panel_w - nw) // 2
    oy = panel_y + (panel_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    x1, y1, x2, y2 = step_info["xyxy"]
    rx1 = max(panel_x, min(panel_x + panel_w - 1, int(round(ox + x1 * scale))))
    ry1 = max(panel_y, min(panel_y + panel_h - 1, int(round(oy + y1 * scale))))
    rx2 = max(panel_x, min(panel_x + panel_w - 1, int(round(ox + x2 * scale))))
    ry2 = max(panel_y, min(panel_y + panel_h - 1, int(round(oy + y2 * scale))))
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), box_color, 2)

    # Right telemetry panel
    right_x = panel_x + panel_w + 18
    right_w = canvas_width - right_x - 14
    cv2.rectangle(canvas, (right_x, panel_y), (right_x + right_w, panel_y + panel_h), (34, 40, 50), -1)

    roi_bgr = cv2.cvtColor(step_info["roi_gray"], cv2.COLOR_GRAY2BGR)
    roi_disp = cv2.resize(roi_bgr, (184, 184), interpolation=cv2.INTER_NEAREST)
    roi_x = right_x + (right_w - 184) // 2
    roi_y = panel_y + 34
    cv2.putText(
        canvas,
        "Model Input: 160x160 1-Ch Gray ROI",
        (right_x + 22, panel_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (220, 225, 235),
        1,
        cv2.LINE_AA,
    )
    canvas[roi_y : roi_y + 184, roi_x : roi_x + 184] = roi_disp
    cv2.rectangle(canvas, (roi_x, roi_y), (roi_x + 184, roi_y + 184), box_color, 2)

    raw_p = step_info["raw_prob"]
    smooth_p = step_info["smoothed_prob"]
    raw_str = f"{raw_p:.3f}" if np.isfinite(raw_p) else "---"
    smooth_str = f"{smooth_p:.3f}" if np.isfinite(smooth_p) else "---"
    time_str = f"{time_sec:.1f}s" if time_sec is not None else "---"

    ty = roi_y + 215
    lines = [
        f"Predicted State : {step_info['class_name'] if ready else 'BUFFERING'}",
        f"Smoothed P(DRW) : {smooth_str}  (thr={threshold:.2f})",
        f"Raw Clip P(DRW) : {raw_str}",
        f"Face Detector   : {step_info['detector_source']} (valid={step_info['is_valid']})",
        f"Stream Time     : {time_str}",
    ]
    for ln in lines:
        cv2.putText(canvas, ln, (right_x + 16, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
        ty += 28

    # Probability bar
    bar_x, bar_y, bar_w, bar_h = right_x + 16, ty + 6, right_w - 32, 24
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (18, 20, 26), -1)
    if np.isfinite(smooth_p):
        fill_w = int(round(max(0.0, min(1.0, float(smooth_p))) * bar_w))
        fill_col = (40, 40, 220) if smooth_p >= threshold else (60, 195, 85)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_col, -1)
    thr_x = bar_x + int(round(threshold * bar_w))
    cv2.line(canvas, (thr_x, bar_y - 5), (thr_x, bar_y + bar_h + 5), (0, 230, 255), 2)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (150, 160, 175), 1)

    cv2.putText(
        canvas,
        "Research Prototype Only (UTA-RLDD) - Not a certified automotive safety system.",
        (16, canvas_height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (165, 172, 185),
        1,
        cv2.LINE_AA,
    )
    return canvas
