from __future__ import annotations

from pathlib import Path

import torch

from src.common import bootstrap_vendor_ultralytics, load_demo_config, project_root, sample_video_frames

bootstrap_vendor_ultralytics()

from src.mmaction_compat import prepare_mmaction_registry
from src.temporal_models.encoder_yolo import YOLOEncoder
from src.temporal_models.yolo_tsn import TSNWithYOLO


class CoarseActionClassifier:
    def __init__(
        self,
        config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        yolo_bootstrap_path: str | Path | None = None,
        device: str = "cuda:0",
    ) -> None:
        cfg = load_demo_config()["dynamic_coarse_mmaction2"]
        root = project_root()
        self.config_path = Path(config_path) if config_path else root / cfg["config"]
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else root / cfg["checkpoint"]
        self.yolo_bootstrap_path = Path(yolo_bootstrap_path) if yolo_bootstrap_path else root / cfg["yolo_bootstrap"]
        self.labels = list(cfg["labels"])
        self.num_segments = int(cfg["num_segments"])
        self.image_size = int(cfg["image_size"])
        self.device = device

        prepare_mmaction_registry(init_default_scope=True)
        self.model = TSNWithYOLO(
            mmaction_cfg_path=str(self.config_path),
            yolo_encoding_dim=128,
            device=device,
            freeze_tsn_backbone=False,
            mmaction_ckpt_path=None,
        ).to(device)
        self.yolo_encoder = YOLOEncoder(
            yolo_weights_path=str(self.yolo_bootstrap_path),
            device=device,
            freeze_yolo=True,
        ).to(device)

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self._load_yolo_encoder_state(checkpoint["yolo_encoder_state_dict"])
        self.model.eval()
        self.yolo_encoder.eval()

    def _load_yolo_encoder_state(self, state_dict: dict) -> None:
        try:
            self.yolo_encoder.load_state_dict(state_dict, strict=True)
            return
        except RuntimeError:
            pass

        compatible_state = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("yolo_model.model.")
        }
        missing_keys, unexpected_keys = self.yolo_encoder.load_state_dict(compatible_state, strict=False)
        meaningful_missing = [key for key in missing_keys if not key.startswith("yolo_model.model.")]
        if meaningful_missing or unexpected_keys:
            raise RuntimeError(
                "Unable to load the coarse-classifier checkpoint cleanly. "
                f"Missing non-detector keys: {meaningful_missing[:10]}, "
                f"unexpected keys: {unexpected_keys[:10]}"
            )
        self.detector_load_note = (
            "Loaded checkpoint with bootstrap YOLO detector weights and restored the temporal/fusion "
            "layers from the trained coarse-classifier checkpoint."
        )

    def classify(self, video_path: str | Path) -> dict:
        frames = sample_video_frames(video_path, num_segments=self.num_segments, image_size=self.image_size)
        frames = frames.to(self.device)
        with torch.no_grad():
            yolo_encodings = self.yolo_encoder(frames)
            logits = self.model(frames.unsqueeze(0), yolo_encodings.unsqueeze(0))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
        pred_idx = int(max(range(len(probs)), key=lambda idx: probs[idx]))
        return {
            "source": str(video_path),
            "checkpoint": str(self.checkpoint_path),
            "predicted_index": pred_idx,
            "predicted_label": self.labels[pred_idx] if pred_idx < len(self.labels) else f"class_{pred_idx}",
            "scores": {
                self.labels[idx] if idx < len(self.labels) else f"class_{idx}": float(score)
                for idx, score in enumerate(probs)
            },
            "notes": getattr(
                self,
                "detector_load_note",
                "Loaded the trained coarse classifier checkpoint.",
            ),
        }
