"""Central project paths, experiment constants, seeding, and environment verification."""

import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(r"C:\drowsiness-detection")
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "UTA_RLDD"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SEQ_DIR = PROCESSED_DIR / "sequences_uint8"
VIDEO_MANIFEST_PATH = PROCESSED_DIR / "video_manifest.csv"
CLIPS_MANIFEST_PATH = PROCESSED_DIR / "clips_manifest.csv"
NORM_STATS_PATH = PROCESSED_DIR / "norm_stats.json"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_CKPT_PATH = MODELS_DIR / "best_gray_resnet18_bigru.pt"
HISTORY_PATH = MODELS_DIR / "training_history.json"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
EVAL_SUMMARY_PATH = OUTPUTS_DIR / "evaluation_summary.json"

SEED = 42

NATIVE_LABELS = (0, 5, 10)
NATIVE_TO_BINARY = {0: 0, 10: 1}
EXCLUDED_NATIVE_LABEL = 5

CLASS_NAMES = {0: "NORMAL", 1: "DROWSY"}
ALERT_BANNERS = {
    0: "NORMAL STATE: No signs of drowsiness detected.",
    1: "WARNING: DROWSINESS DETECTED! Please stop driving in a safe place and take a rest.",
}

TARGET_FPS = 10.0
CLIP_LEN = 30
CLIP_STRIDE = 30
ROI_SIZE = 160

MIN_TRAIN_VALID_FACE_RATIO = 0.50
MAX_TRAIN_CLIPS_PER_SUBJECT_CLASS = 220

TRAIN_FOLDS = ("Fold1", "Fold2", "Fold3")
VAL_FOLDS = ("Fold4",)
TEST_FOLDS = ("Fold5",)


def seed_everything(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def verify_environment(require_cuda: bool = True) -> Dict[str, Any]:
    """Verify the active interpreter belongs to drowsiness-detection and report hardware stats."""
    exe_path = sys.executable
    if "drowsiness-detection" not in exe_path.lower():
        raise RuntimeError(
            f"Expected 'drowsiness-detection' Conda Python, but active interpreter is: {exe_path}"
        )

    cuda_avail = torch.cuda.is_available()
    if require_cuda and not cuda_avail:
        raise RuntimeError("CUDA GPU is required for this notebook, but torch.cuda.is_available() is False.")

    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "None"
    vram_total_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if cuda_avail
        else 0.0
    )

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(str(PROJECT_ROOT))

    for directory in (PROCESSED_DIR, SEQ_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR):
        os.makedirs(directory, exist_ok=True)

    return {
        "python_executable": exe_path,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "ram_available_gb": round(vm.available / (1024 ** 3), 2),
        "disk_free_gb": round(disk.free / 1e9, 2),
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
    }
