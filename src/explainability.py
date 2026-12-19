"""Spatial Grad-CAM (defaulting to ResNet18 layer3), temporal alert smoothing, and subject-balanced metrics."""

from collections import deque
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import ALERT_BANNERS, CLASS_NAMES


class SpatialGradCAM:
    """
    Native PyTorch Grad-CAM targeting ResNet18 layer3 (10x10 spatial grid at 160x160 input)
    for crisp eye, brow, and mouth localization without external wrapper dependencies.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.backbone.layer3
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_hook = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output) -> None:
        self._activations = output

    def _save_gradient(self, _module, _grad_inp, grad_out) -> None:
        self._gradients = grad_out[0]

    def remove_hooks(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def generate(self, clip_tensor: torch.Tensor) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Compute per-frame Grad-CAM heatmaps [T, H, W] in [0, 1], predicted DROWSY probability,
        and temporal attention weights [T] for a single clip [1, T, 1, H, W].
        """
        if clip_tensor.ndim == 4:
            clip_tensor = clip_tensor.unsqueeze(0)
        device = next(self.model.parameters()).device
        clip_tensor = clip_tensor.to(device)

        was_training = self.model.training
        prev_reqs = [p.requires_grad for p in self.target_layer.parameters()]
        for p in self.target_layer.parameters():
            p.requires_grad_(True)

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            logits, attn_weights = self.model(clip_tensor)
            logit = logits.squeeze()
            prob = float(torch.sigmoid(logit).item())
            logit.backward()

        acts = self._activations.detach()  # [T, C, h_f, w_f]
        grads = self._gradients.detach()   # [T, C, h_f, w_f]
        weights = grads.mean(dim=(2, 3), keepdim=True)  # [T, C, 1, 1]
        cam = torch.relu((weights * acts).sum(dim=1))  # [T, h_f, w_f]

        _, t_len, _, h_in, w_in = clip_tensor.shape
        cams_np = cam.cpu().numpy()
        heatmaps = np.empty((t_len, h_in, w_in), dtype=np.float32)
        for t in range(t_len):
            hm = cv2.resize(cams_np[t], (w_in, h_in), interpolation=cv2.INTER_CUBIC)
            hm = np.maximum(hm, 0.0)
            hm_max = hm.max()
            if hm_max > 1e-8:
                hm = hm / hm_max
            heatmaps[t] = hm

        for p, req in zip(self.target_layer.parameters(), prev_reqs):
            p.requires_grad_(req)
        if was_training:
            self.model.train()

        return heatmaps, prob, attn_weights.detach().squeeze(0).cpu().numpy()


class TemporalAlertSmoother:
    """EMA + consecutive-window hysteresis alert gate for video streams and live webcams."""

    def __init__(
        self,
        threshold: float = 0.50,
        ema_alpha: float = 0.40,
        consec_trigger: int = 3,
        consec_clear: int = 2,
        hysteresis_margin: float = 0.05,
    ) -> None:
        self.threshold = float(threshold)
        self.ema_alpha = float(ema_alpha)
        self.consec_trigger = int(consec_trigger)
        self.consec_clear = int(consec_clear)
        self.hysteresis_margin = float(hysteresis_margin)

        self.ema_prob: Optional[float] = None
        self.active_state: int = 0
        self.high_streak: int = 0
        self.low_streak: int = 0
        self.history = deque(maxlen=600)

    def reset(self) -> None:
        self.ema_prob = None
        self.active_state = 0
        self.high_streak = 0
        self.low_streak = 0
        self.history.clear()

    def update(self, raw_prob: float) -> Dict:
        raw_prob = float(raw_prob)
        if self.ema_prob is None:
            self.ema_prob = raw_prob
        else:
            self.ema_prob = self.ema_alpha * raw_prob + (1.0 - self.ema_alpha) * self.ema_prob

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

        if self.active_state == 0 and self.high_streak >= self.consec_trigger:
            self.active_state = 1
        elif self.active_state == 1 and self.low_streak >= self.consec_clear:
            self.active_state = 0

        status = {
            "raw_prob": raw_prob,
            "smoothed_prob": float(self.ema_prob),
            "state": self.active_state,
            "class_name": CLASS_NAMES[self.active_state],
            "banner": ALERT_BANNERS[self.active_state],
        }
        self.history.append(status)
        return status


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_drowsy": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_drowsy": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity_normal": specificity,
        "f1_drowsy": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2_drowsy": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_subject_balanced_metrics(
    df_preds: pd.DataFrame,
    threshold: float = 0.50,
    prob_col: str = "prob_drowsy",
    label_col: str = "binary_label",
) -> Dict:
    """
    Compute clip-level, video-level, and subject-level macro-averaged metrics
    (giving equal weight to every subject regardless of recording length).
    """
    clip_metrics = _binary_metrics(
        df_preds[label_col].to_numpy(dtype=int),
        df_preds[prob_col].to_numpy(dtype=float),
        threshold,
    )

    per_subject_rows = []
    for subj_id, grp in df_preds.groupby("subject_id", sort=True):
        m = _binary_metrics(
            grp[label_col].to_numpy(dtype=int),
            grp[prob_col].to_numpy(dtype=float),
            threshold,
        )
        m["subject_id"] = subj_id
        per_subject_rows.append(m)
    per_subject_df = pd.DataFrame(per_subject_rows)

    metric_keys = [
        "accuracy",
        "precision_drowsy",
        "recall_drowsy",
        "specificity_normal",
        "f1_drowsy",
        "f2_drowsy",
        "roc_auc",
    ]
    subject_macro = {
        k: float(per_subject_df[k].mean(skipna=True)) for k in metric_keys
    }
    subject_macro["n_subjects"] = int(len(per_subject_df))

    video_agg = (
        df_preds.groupby(["video_id", "subject_id", label_col], as_index=False)[prob_col]
        .mean()
    )
    video_metrics = _binary_metrics(
        video_agg[label_col].to_numpy(dtype=int),
        video_agg[prob_col].to_numpy(dtype=float),
        threshold,
    )

    return {
        "threshold": float(threshold),
        "clip_level": clip_metrics,
        "subject_macro": subject_macro,
        "video_level": video_metrics,
        "per_subject_df": per_subject_df,
    }
