from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.common import ensure_dir, is_video_file, project_root
from src.coarse_action_classifier import CoarseActionClassifier
from src.fine_action_detector import FineActionDetector
from src.static_detector import StaticViolationDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bodycam violation detection demo")
    parser.add_argument("--source", type=Path, required=True, help="Image or video path.")
    parser.add_argument(
        "--only",
        default="all",
        choices=("all", "static", "coarse", "fine"),
        help="Select which stage to run.",
    )
    parser.add_argument("--device", default="cuda:0", help="Inference device, e.g. cuda:0 or cpu.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root() / "outputs",
        help="Directory where demo outputs will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    output_dir = ensure_dir(args.output_dir)
    summary: dict[str, object] = {
        "source": str(source),
        "mode": args.only,
        "device": args.device,
    }

    run_static = args.only in ("all", "static")
    run_coarse = args.only in ("all", "coarse")
    run_fine = args.only in ("all", "fine")

    if run_static:
        static_detector = StaticViolationDetector(device=args.device)
        summary["static"] = static_detector.predict(source, output_dir / "static_predictions")

    if run_coarse:
        if not is_video_file(source):
            raise ValueError("Dynamic coarse classification expects a video source.")
        coarse_classifier = CoarseActionClassifier(device=args.device)
        summary["coarse"] = coarse_classifier.classify(source)

    if run_fine:
        if not is_video_file(source):
            raise ValueError("Dynamic fine detection expects a video source.")
        fine_detector = FineActionDetector(device=args.device)
        summary["fine"] = fine_detector.predict(source, output_dir / "fine_predictions")

    summary_path = output_dir / "demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[INFO] Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
