from __future__ import annotations

import json
from pathlib import Path

from src.coarse_action_classifier import CoarseActionClassifier
from src.fine_action_detector import FineActionDetector
from src.static_detector import StaticViolationDetector


def main() -> None:
    root = Path(__file__).resolve().parent
    summary = {
        "root": str(root),
        "checks": {},
    }

    static_model = StaticViolationDetector(device="cpu")
    summary["checks"]["static_model_load"] = {
        "ok": True,
        "weights": str(static_model.weights_path),
        "class_names": static_model.model.names,
    }

    coarse_model = CoarseActionClassifier(device="cpu")
    summary["checks"]["coarse_model_load"] = {
        "ok": True,
        "checkpoint": str(coarse_model.checkpoint_path),
        "labels": coarse_model.labels,
    }

    fine_model = FineActionDetector(device="cpu")
    fine_paths = {
        "config": fine_model.config_path,
        "checkpoint": fine_model.checkpoint_path,
        "det_config": fine_model.det_config_path,
        "det_checkpoint": fine_model.det_checkpoint_path,
        "label_map": fine_model.label_map_path,
        "infer_script": fine_model.infer_script,
    }
    summary["checks"]["fine_files"] = {
        "ok": all(path.exists() for path in fine_paths.values()),
        "paths": {name: str(path) for name, path in fine_paths.items()},
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
