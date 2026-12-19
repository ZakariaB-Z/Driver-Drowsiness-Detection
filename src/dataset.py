"""Clip manifest generation, Train-only normalization statistics, and memmap PyTorch Dataset."""

import json
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from .config import (
    CLIP_LEN,
    CLIP_STRIDE,
    MAX_TRAIN_CLIPS_PER_SUBJECT_CLASS,
    MIN_TRAIN_VALID_FACE_RATIO,
    NORM_STATS_PATH,
    SEED,
    SEQ_DIR,
)


def build_clips_manifest(
    video_meta_df: pd.DataFrame,
    seq_dir: Path = SEQ_DIR,
    clip_len: int = CLIP_LEN,
    stride: int = CLIP_STRIDE,
    min_train_face_ratio: float = MIN_TRAIN_VALID_FACE_RATIO,
    max_train_clips_per_subj_cls: int = MAX_TRAIN_CLIPS_PER_SUBJECT_CLASS,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, Dict]:
    """Build subject-independent Train/Val/Test clip index with Train dead-clip filtering."""
    seq_dir = Path(seq_dir)
    raw_clips = []

    for _, row in video_meta_df.iterrows():
        video_id = row["video_id"]
        split = row["split"]
        if split not in ("train", "val", "test"):
            continue

        valid_arr = np.load(str(seq_dir / f"{video_id}_valid.npy"), mmap_mode="r")
        n_frames = int(len(valid_arr))
        if n_frames < clip_len:
            continue

        for start_idx in range(0, n_frames - clip_len + 1, stride):
            end_idx = start_idx + clip_len
            face_ratio = float(valid_arr[start_idx:end_idx].mean())
            raw_clips.append(
                {
                    "clip_id": f"{video_id}_f{start_idx:05d}",
                    "video_id": video_id,
                    "fold": row["fold"],
                    "subject_id": str(row["subject_id"]).zfill(2),
                    "split": split,
                    "native_label": int(row["native_label"]),
                    "binary_label": int(row["binary_label"]),
                    "start_idx": int(start_idx),
                    "end_idx": int(end_idx),
                    "n_video_frames": n_frames,
                    "valid_face_ratio": round(face_ratio, 4),
                    "npy_file": row["npy_file"],
                }
            )

    df_all = pd.DataFrame(raw_clips)

    train_df = df_all[df_all["split"] == "train"].copy()
    val_df = df_all[df_all["split"] == "val"].copy()
    test_df = df_all[df_all["split"] == "test"].copy()

    # Safeguard #3: drop dead/occluded clips from Train only; keep Val and Test 100% unfiltered.
    train_raw_count = len(train_df)
    low_face_mask = train_df["valid_face_ratio"] < float(min_train_face_ratio)
    train_dropped_low_face = int(low_face_mask.sum())
    train_filtered = train_df[~low_face_mask].copy()

    # Subject-duration cap: uniformly sample at most max_train_clips_per_subj_cls per (subject, class)
    capped_groups = []
    train_dropped_subject_cap = 0
    for (_, _), grp in train_filtered.groupby(["subject_id", "binary_label"], sort=True):
        grp = grp.sort_values(["video_id", "start_idx"]).reset_index(drop=True)
        if len(grp) > max_train_clips_per_subj_cls:
            sel_idx = np.linspace(0, len(grp) - 1, max_train_clips_per_subj_cls, dtype=int)
            train_dropped_subject_cap += len(grp) - len(sel_idx)
            grp = grp.iloc[sel_idx]
        capped_groups.append(grp)
    train_final = pd.concat(capped_groups, ignore_index=True) if capped_groups else train_filtered

    # Leakage verification across official folds
    train_subjs = set(train_final["subject_id"].unique())
    val_subjs = set(val_df["subject_id"].unique())
    test_subjs = set(test_df["subject_id"].unique())
    assert train_subjs.isdisjoint(val_subjs), "Subject leakage between Train and Val!"
    assert train_subjs.isdisjoint(test_subjs), "Subject leakage between Train and Test!"
    assert val_subjs.isdisjoint(test_subjs), "Subject leakage between Val and Test!"

    final_df = pd.concat([train_final, val_df, test_df], ignore_index=True)
    final_df = final_df.sort_values(["split", "fold", "subject_id", "binary_label", "video_id", "start_idx"]).reset_index(drop=True)

    summary_stats = {
        "train_raw_clips": int(train_raw_count),
        "train_dropped_low_face_ratio": int(train_dropped_low_face),
        "train_after_face_filter": int(len(train_filtered)),
        "train_dropped_subject_cap": int(train_dropped_subject_cap),
        "train_final_clips": int(len(train_final)),
        "val_clips_unfiltered": int(len(val_df)),
        "val_low_face_ratio_count": int((val_df["valid_face_ratio"] < min_train_face_ratio).sum()),
        "test_clips_unfiltered": int(len(test_df)),
        "test_low_face_ratio_count": int((test_df["valid_face_ratio"] < min_train_face_ratio).sum()),
        "train_subjects": len(train_subjs),
        "val_subjects": len(val_subjs),
        "test_subjects": len(test_subjs),
        "seed": seed,
    }
    return final_df, summary_stats


def compute_train_norm_stats(
    clips_df: pd.DataFrame,
    seq_dir: Path = SEQ_DIR,
    save_path: Optional[Path] = NORM_STATS_PATH,
) -> Dict[str, float]:
    """Compute exact grayscale [0, 1] mean and std strictly across Train split sequences."""
    seq_dir = Path(seq_dir)
    train_videos = clips_df[clips_df["split"] == "train"]["npy_file"].unique()

    total_sum = 0.0
    total_sq_sum = 0.0
    total_pixels = 0

    for npy_name in train_videos:
        arr = np.load(str(seq_dir / npy_name), mmap_mode="r")
        arr_f = np.asarray(arr, dtype=np.float64) / 255.0
        total_sum += float(arr_f.sum())
        total_sq_sum += float(np.square(arr_f).sum())
        total_pixels += int(arr_f.size)

    mean = total_sum / total_pixels
    var = max(1e-8, (total_sq_sum / total_pixels) - (mean ** 2))
    std = float(np.sqrt(var))

    stats = {
        "mean": round(float(mean), 6),
        "std": round(std, 6),
        "n_train_videos": int(len(train_videos)),
        "n_train_pixels": int(total_pixels),
    }
    if save_path is not None:
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    return stats


class DrowsinessSequenceDataset(Dataset):
    """Zero-copy memmap grayscale sequence Dataset with clip-consistent temporal/spatial augmentations."""

    def __init__(
        self,
        clips_df: pd.DataFrame,
        seq_dir: Path = SEQ_DIR,
        mean: float = 0.5,
        std: float = 0.25,
        clip_len: int = CLIP_LEN,
        stride: int = CLIP_STRIDE,
        is_train: bool = False,
        return_meta: bool = False,
    ) -> None:
        self.df = clips_df.reset_index(drop=True)
        self.seq_dir = Path(seq_dir)
        self.mean = float(mean)
        self.std = float(std)
        self.clip_len = int(clip_len)
        self.stride = int(stride)
        self.is_train = bool(is_train)
        self.return_meta = bool(return_meta)
        self._mmap_cache: Dict[str, np.ndarray] = {}

        self.npy_files = self.df["npy_file"].tolist()
        self.start_indices = self.df["start_idx"].astype(int).tolist()
        self.n_video_frames = self.df["n_video_frames"].astype(int).tolist()
        self.labels = self.df["binary_label"].astype(np.float32).tolist()

    def _get_memmap(self, npy_file: str) -> np.ndarray:
        if npy_file not in self._mmap_cache:
            self._mmap_cache[npy_file] = np.load(str(self.seq_dir / npy_file), mmap_mode="r")
        return self._mmap_cache[npy_file]

    def __len__(self) -> int:
        return len(self.df)

    def _augment_clip(self, clip: torch.Tensor) -> torch.Tensor:
        """Apply identical spatial & photometric transforms across all T frames of clip [T, H, W]."""
        _, h, w = clip.shape

        if random.random() < 0.5:
            clip = TF.hflip(clip)

        # Mild spatial affine (scale 0.90-1.08, translate +-5%, rotate +-8 deg)
        if random.random() < 0.8:
            angle = random.uniform(-8.0, 8.0)
            scale = random.uniform(0.92, 1.08)
            tx = int(round(random.uniform(-0.05, 0.05) * w))
            ty = int(round(random.uniform(-0.05, 0.05) * h))
            clip = TF.affine(
                clip,
                angle=angle,
                translate=[tx, ty],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.BILINEAR,
                fill=0.0,
            )

        # Photometric jitter locked across all T frames
        if random.random() < 0.8:
            contrast = random.uniform(0.85, 1.15)
            brightness_shift = random.uniform(-0.12, 0.12)
            clip_mean = clip.mean()
            clip = (clip - clip_mean) * contrast + clip_mean + brightness_shift
            clip = clip.clamp(0.0, 1.0)

        if random.random() < 0.5:
            gamma = random.uniform(0.85, 1.15)
            clip = clip.clamp(1e-5, 1.0).pow(gamma)

        if random.random() < 0.35:
            noise_std = random.uniform(0.005, 0.020)
            clip = (clip + torch.randn_like(clip) * noise_std).clamp(0.0, 1.0)

        return clip

    def __getitem__(self, idx: int):
        npy_file = self.npy_files[idx]
        arr = self._get_memmap(npy_file)
        n_total = len(arr)
        start = self.start_indices[idx]

        if self.is_train and self.stride > 1:
            max_start = max(0, n_total - self.clip_len)
            jitter = random.randint(0, self.stride - 1)
            start = min(max_start, start + jitter)

        clip_u8 = np.array(arr[start : start + self.clip_len], copy=True)
        clip = torch.from_numpy(clip_u8).float().div_(255.0)  # [T, H, W]

        if self.is_train:
            clip = self._augment_clip(clip)

        clip = (clip - self.mean) / self.std
        clip = clip.unsqueeze(1)  # [T, 1, H, W]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        if self.return_meta:
            row = self.df.iloc[idx].to_dict()
            return clip, label, row
        return clip, label
