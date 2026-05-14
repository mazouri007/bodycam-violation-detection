from __future__ import annotations

from pathlib import Path

from src.common import bootstrap_vendor_ultralytics, ensure_dir, load_demo_config, project_root

bootstrap_vendor_ultralytics()

from ultralytics import YOLO


class StaticViolationDetector:
    def __init__(self, weights_path: str | Path | None = None, device: str = "cuda:0") -> None:
        cfg = load_demo_config()["static_yolo"]
        self.weights_path = Path(weights_path) if weights_path else project_root() / cfg["weights"]
        self.device = device
        self.imgsz = int(cfg["imgsz"])
        self.conf = float(cfg["conf"])
        self.iou = float(cfg["iou"])
        self.model = YOLO(str(self.weights_path))

    def predict(self, source: str | Path, output_dir: str | Path) -> dict:
        output_dir = ensure_dir(output_dir)
        results = self.model.predict(
            source=str(source),
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            save=True,
            project=str(output_dir.parent),
            name=output_dir.name,
            exist_ok=True,
            verbose=False,
        )
        save_dir = Path(results[0].save_dir).resolve() if results else output_dir.resolve()
        return {
            "weights": str(self.weights_path),
            "source": str(source),
            "save_dir": str(save_dir),
            "items": len(results),
            "boxes_per_item": [len(r.boxes) for r in results],
            "class_names": self.model.names,
        }
