from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_demo_config() -> dict:
    config_path = project_root() / "demo_config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def bootstrap_vendor_ultralytics() -> Path:
    vendor_root = project_root() / "vendor" / "ultralytics_yolo26"
    vendor_root_str = str(vendor_root)
    if vendor_root_str not in sys.path:
        sys.path.insert(0, vendor_root_str)
    return vendor_root


def ensure_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def is_video_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


def sample_video_frames(video_path: str | Path, num_segments: int = 8, image_size: int = 224) -> torch.Tensor:
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Unable to read video frames from: {video_path}")

    indices = np.linspace(0, total_frames - 1, num_segments).astype(int)
    frames = []
    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (image_size, image_size))
        frame_tensor = torch.from_numpy(frame).float().permute(2, 0, 1) / 255.0
        frames.append(frame_tensor)
    cap.release()
    return torch.stack(frames, dim=0)


def read_label_map(label_map_path: str | Path) -> list[str]:
    path = Path(label_map_path)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
