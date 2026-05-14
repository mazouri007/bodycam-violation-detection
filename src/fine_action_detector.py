from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.common import ensure_dir, load_demo_config, project_root


class FineActionDetector:
    """Run the bundled SlowOnly spatio-temporal action detector."""

    def __init__(self, device: str = "cuda:0") -> None:
        cfg = load_demo_config()["dynamic_fine_slowonly"]
        root = project_root()
        self.device = device
        self.config_path = root / cfg["config"]
        self.checkpoint_path = root / cfg["checkpoint"]
        self.det_config_path = root / cfg["det_config"]
        self.det_checkpoint_path = root / cfg["det_checkpoint"]
        self.label_map_path = root / cfg["label_map"]
        self.action_score_thr = float(cfg["action_score_thr"])
        self.det_score_thr = float(cfg["det_score_thr"])
        self.max_num_labels = int(cfg["max_num_labels"])
        self.output_fps = int(cfg["output_fps"])
        self.infer_script = root / "src" / "fine_slowonly_infer.py"

    def predict(self, video_path: str | Path, output_dir: str | Path, result_json: str | Path | None = None) -> dict:
        output_dir = ensure_dir(output_dir)
        video_path = Path(video_path)
        out_video = output_dir / f"{video_path.stem}_fine_slowonly.mp4"

        cmd = [
            sys.executable,
            str(self.infer_script),
            str(video_path),
            str(out_video),
            "--config",
            str(self.config_path),
            "--checkpoint",
            str(self.checkpoint_path),
            "--det-config",
            str(self.det_config_path),
            "--det-checkpoint",
            str(self.det_checkpoint_path),
            "--label-map",
            str(self.label_map_path),
            "--device",
            self.device,
            "--action-score-thr",
            str(self.action_score_thr),
            "--det-score-thr",
            str(self.det_score_thr),
            "--max-num-labels",
            str(self.max_num_labels),
            "--output-fps",
            str(self.output_fps),
        ]
        if result_json is not None:
            cmd.extend(["--result-json", str(result_json)])
        completed = subprocess.run(
            cmd,
            cwd=str(project_root()),
            check=True,
            text=True,
            capture_output=True,
        )
        return {
            "source": str(video_path),
            "config": str(self.config_path),
            "checkpoint": str(self.checkpoint_path),
            "det_config": str(self.det_config_path),
            "det_checkpoint": str(self.det_checkpoint_path),
            "label_map": str(self.label_map_path),
            "output_video": str(out_video),
            "result_json": str(result_json) if result_json is not None else None,
            "stdout_tail": completed.stdout[-4000:],
            "stderr_tail": completed.stderr[-4000:],
        }
