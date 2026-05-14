from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from backend.report import generate_report_html, read_json, write_json
from src.coarse_action_classifier import CoarseActionClassifier
from src.common import load_demo_config, project_root
from src.fine_action_detector import FineActionDetector
from src.static_detector import StaticViolationDetector


CLIP_SECONDS = 10.0
CLIP_OVERLAP_SECONDS = 2.0
STATIC_SAMPLE_FPS = 2.0
STATIC_CONF_THRESHOLD = 0.60
COARSE_FIGHT_THRESHOLD = 0.60
MAX_DURATION_SECONDS = 30 * 60


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def media_url(job_id: str, path: Path, job_dir: Path) -> str:
    rel = path.resolve().relative_to(job_dir.resolve()).as_posix()
    return f"/media/{job_id}/{rel}"


def get_video_info(video_path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video metadata: {video_path}")
    return VideoInfo(
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        duration_sec=frame_count / fps,
    )


def build_segments(duration_sec: float) -> list[dict]:
    step = CLIP_SECONDS - CLIP_OVERLAP_SECONDS
    segments = []
    start = 0.0
    index = 0
    while start < duration_sec:
        end = min(duration_sec, start + CLIP_SECONDS)
        if end - start >= 1.0:
            segments.append(
                {
                    "clip_id": f"clip_{index:04d}",
                    "index": index,
                    "start_sec": round(start, 3),
                    "end_sec": round(end, 3),
                    "duration_sec": round(end - start, 3),
                }
            )
            index += 1
        if end >= duration_sec:
            break
        start += step
    return segments


def write_clip(source: Path, output: Path, info: VideoInfo, start_sec: float, end_sec: float) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(math.floor(start_sec * info.fps)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, info.fps, (info.width, info.height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to create clip: {output}")
    start_frame = int(math.floor(start_sec * info.fps))
    end_frame = min(int(math.ceil(end_sec * info.fps)), info.frame_count)
    written = 0
    for _ in range(start_frame, end_frame):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    writer.release()
    cap.release()
    if written == 0:
        raise RuntimeError(f"Clip has no frames: {output}")
    return written


def sample_static_frames(source: Path, output_dir: Path, info: VideoInfo, segment: dict) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    sample_step = 1.0 / STATIC_SAMPLE_FPS
    times = np.arange(float(segment["start_sec"]), float(segment["end_sec"]), sample_step)
    samples = []
    for index, timestamp in enumerate(times):
        frame_idx = min(int(round(timestamp * info.fps)), info.frame_count - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        frame_path = output_dir / f"{segment['clip_id']}_sample_{index:03d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        samples.append(
            {
                "sample_index": index,
                "timestamp_sec": round(float(timestamp), 3),
                "frame_index": frame_idx,
                "path": frame_path,
            }
        )
    cap.release()
    return samples


class ViolationPipeline:
    def __init__(self, job_id: str, job_dir: Path, device: str = "cuda:0", static_conf: float = STATIC_CONF_THRESHOLD) -> None:
        self.job_id = job_id
        self.job_dir = job_dir
        self.device = device
        self.static_conf = float(static_conf)
        self.config = load_demo_config()
        self.static_detector: StaticViolationDetector | None = None
        self.coarse_classifier: CoarseActionClassifier | None = None
        self.fine_detector: FineActionDetector | None = None

    def _load_models(self, status: Callable[[dict], None]) -> None:
        status({"stage": "loading_static", "message": "加载静态抽烟检测模型"})
        self.static_detector = StaticViolationDetector(device=self.device)
        self.static_detector.conf = self.static_conf

        status({"stage": "loading_coarse", "message": "加载动态粗分类模型"})
        self.coarse_classifier = CoarseActionClassifier(device=self.device)

        status({"stage": "ready", "message": "模型加载完成"})

    def _run_static(self, samples: list[dict], segment: dict) -> dict:
        assert self.static_detector is not None
        if not samples:
            return {
                "sampled_frame_count": 0,
                "hit_frame_count": 0,
                "total_boxes": 0,
                "max_confidence": None,
                "hit_frames": [],
            }
        sample_paths = [str(sample["path"]) for sample in samples]
        results = self.static_detector.model.predict(
            source=sample_paths,
            imgsz=self.static_detector.imgsz,
            conf=self.static_conf,
            iou=self.static_detector.iou,
            device=self.device,
            save=False,
            verbose=False,
        )
        keyframe_dir = self.job_dir / "keyframes" / segment["clip_id"]
        keyframe_dir.mkdir(parents=True, exist_ok=True)
        hit_frames = []
        total_boxes = 0
        max_confidence = None
        for sample, result in zip(samples, results):
            boxes = result.boxes
            box_count = int(len(boxes))
            total_boxes += box_count
            if box_count <= 0:
                continue
            confidences = boxes.conf.detach().cpu().tolist() if boxes.conf is not None else []
            sample_max_conf = max(confidences) if confidences else None
            if sample_max_conf is not None:
                max_confidence = sample_max_conf if max_confidence is None else max(max_confidence, sample_max_conf)
            annotated_path = keyframe_dir / f"{Path(sample['path']).stem}_annotated.jpg"
            cv2.imwrite(str(annotated_path), result.plot())
            hit_frames.append(
                {
                    "timestamp_sec": sample["timestamp_sec"],
                    "frame_index": sample["frame_index"],
                    "box_count": box_count,
                    "max_confidence": sample_max_conf,
                    "image_url": media_url(self.job_id, sample["path"], self.job_dir),
                    "annotated_url": media_url(self.job_id, annotated_path, self.job_dir),
                    "boxes": [
                        {
                            "xyxy": [float(x) for x in xyxy],
                            "confidence": float(conf),
                            "class_id": int(cls),
                            "class_name": self.static_detector.model.names.get(int(cls), str(int(cls))),
                        }
                        for xyxy, conf, cls in zip(
                            boxes.xyxy.detach().cpu().tolist(),
                            confidences,
                            boxes.cls.detach().cpu().tolist(),
                        )
                    ],
                }
            )
        return {
            "sampled_frame_count": len(samples),
            "hit_frame_count": len(hit_frames),
            "total_boxes": total_boxes,
            "max_confidence": max_confidence,
            "hit_frames": hit_frames,
        }

    def _run_coarse(self, clip_path: Path) -> dict:
        assert self.coarse_classifier is not None
        result = self.coarse_classifier.classify(clip_path)
        fight_score = float(result["scores"].get("fight", 0.0))
        return {
            "predicted_label": result["predicted_label"],
            "scores": result["scores"],
            "is_violation_candidate": fight_score >= COARSE_FIGHT_THRESHOLD,
        }

    def _run_fine(self, clip_path: Path) -> dict:
        if self.fine_detector is None:
            self.fine_detector = FineActionDetector(device=self.device)
        output_dir = self.job_dir / "fine_predictions"
        result_json = output_dir / f"{clip_path.stem}_fine_slowonly.json"
        result = self.fine_detector.predict(clip_path, output_dir, result_json=result_json)
        structured = read_json(result_json) if result_json.exists() else {}
        top_labels = []
        for entry in structured.get("entries", []):
            for person in entry.get("persons", []):
                for label in person.get("labels", []):
                    top_labels.append(
                        {
                            "timestamp_sec": entry.get("timestamp_sec"),
                            "label": label.get("label"),
                            "score": float(label.get("score", 0.0)),
                        }
                    )
        top_labels.sort(key=lambda item: item["score"], reverse=True)
        output_video = Path(result["output_video"])
        if not output_video.is_absolute():
            output_video = (project_root() / output_video).resolve()
        return {
            "output_video": str(output_video),
            "output_video_url": media_url(self.job_id, output_video, self.job_dir),
            "result_json": str(result_json),
            "result_json_url": media_url(self.job_id, result_json, self.job_dir),
            "summary": structured.get("summary", {}),
            "top_labels": top_labels[:10],
        }

    def run_initial(self, source_video: Path, update_status: Callable[[dict], None]) -> dict:
        started = time.time()
        info = get_video_info(source_video)
        if info.duration_sec > MAX_DURATION_SECONDS:
            raise ValueError("第一版仅支持 30 分钟以内的视频。")
        segments = build_segments(info.duration_sec)
        if not segments:
            raise ValueError("视频过短或无法切片。")

        self._load_models(update_status)

        clips_dir = self.job_dir / "clips"
        samples_dir = self.job_dir / "static_samples"
        report_segments = []
        total = len(segments)

        for idx, segment in enumerate(segments, start=1):
            update_status(
                {
                    "stage": "processing_clip",
                    "current_clip": idx,
                    "total_clips": total,
                    "message": f"处理 {segment['clip_id']}",
                }
            )
            clip_path = clips_dir / f"{segment['clip_id']}.mp4"
            frame_count = write_clip(source_video, clip_path, info, segment["start_sec"], segment["end_sec"])
            samples = sample_static_frames(source_video, samples_dir / segment["clip_id"], info, segment)
            static_result = self._run_static(samples, segment)
            coarse_result = self._run_coarse(clip_path)

            report_segments.append(
                {
                    **segment,
                    "clip_video": str(clip_path),
                    "clip_video_url": media_url(self.job_id, clip_path, self.job_dir),
                    "frame_count": frame_count,
                    "static": static_result,
                    "coarse": coarse_result,
                    "fine": None,
                }
            )

            partial = self._build_report(source_video, info, report_segments, started, status="running")
            write_json(self.job_dir / "report.json", partial)

        report = self._build_report(source_video, info, report_segments, started, status="review_ready")
        write_json(self.job_dir / "report.json", report)
        generate_report_html(report, self.job_dir / "report.html")
        return report

    def run_fine_review(self, update_status: Callable[[dict], None]) -> dict:
        report_path = self.job_dir / "report.json"
        if not report_path.exists():
            raise FileNotFoundError("Report is not available. Run static/coarse analysis first.")

        report = read_json(report_path)
        segments = report.get("segments", [])
        candidates = [
            segment
            for segment in segments
            if segment.get("coarse", {}).get("is_violation_candidate") and not segment.get("fine")
        ]
        if not candidates:
            report["status"] = "completed"
            report["summary"]["elapsed_sec"] = report["summary"].get("elapsed_sec", 0)
            write_json(report_path, report)
            generate_report_html(report, self.job_dir / "report.html")
            return report

        total = len(candidates)
        started = time.time()
        for idx, segment in enumerate(candidates, start=1):
            update_status(
                {
                    "stage": "fine_review",
                    "current_clip": idx,
                    "total_clips": total,
                    "message": f"精细复核 {segment['clip_id']}",
                }
            )
            segment["fine"] = self._run_fine(Path(segment["clip_video"]))
            report["status"] = "fine_running"
            report["risk_stats"]["fine_reviewed_segments"] = sum(1 for item in segments if item.get("fine"))
            write_json(report_path, report)

        report["status"] = "completed"
        report["summary"]["fine_elapsed_sec"] = round(time.time() - started, 3)
        report["risk_stats"]["fine_reviewed_segments"] = sum(1 for item in segments if item.get("fine"))
        write_json(report_path, report)
        generate_report_html(report, self.job_dir / "report.html")
        return report

    def _build_report(
        self,
        source_video: Path,
        info: VideoInfo,
        segments: list[dict],
        started: float,
        status: str,
    ) -> dict:
        static_segments = sum(1 for segment in segments if segment["static"]["hit_frame_count"] > 0)
        dynamic_segments = sum(1 for segment in segments if segment["coarse"]["is_violation_candidate"])
        fine_segments = sum(1 for segment in segments if segment.get("fine"))
        highest = None
        for segment in segments:
            static_score = segment["static"].get("max_confidence") or 0.0
            fight_score = segment["coarse"]["scores"].get("fight", 0.0)
            risk_score = max(float(static_score), float(fight_score))
            segment["risk_score"] = risk_score
            if highest is None or risk_score > highest["risk_score"]:
                highest = {
                    "clip_id": segment["clip_id"],
                    "start_sec": segment["start_sec"],
                    "end_sec": segment["end_sec"],
                    "risk_score": risk_score,
                }
        return {
            "job_id": self.job_id,
            "status": status,
            "created_at": now_iso(),
            "summary": {
                "source_name": source_video.name,
                "source_video": str(source_video),
                "source_video_url": media_url(self.job_id, source_video, self.job_dir),
                "duration_sec": info.duration_sec,
                "fps": info.fps,
                "frame_count": info.frame_count,
                "width": info.width,
                "height": info.height,
                "segment_count": len(build_segments(info.duration_sec)),
                "processed_segment_count": len(segments),
                "elapsed_sec": round(time.time() - started, 3),
                "device": self.device,
            },
            "thresholds": {
                "static_conf": self.static_conf,
                "static_sample_fps": STATIC_SAMPLE_FPS,
                "coarse_fight": COARSE_FIGHT_THRESHOLD,
                "clip_seconds": CLIP_SECONDS,
                "clip_overlap_seconds": CLIP_OVERLAP_SECONDS,
            },
            "models": {
                "static_weights": str(project_root() / self.config["static_yolo"]["weights"]),
                "coarse_checkpoint": str(project_root() / self.config["dynamic_coarse_mmaction2"]["checkpoint"]),
                "fine_checkpoint": str(project_root() / self.config["dynamic_fine_slowonly"]["checkpoint"]),
                "fine_detector_checkpoint": str(project_root() / self.config["dynamic_fine_slowonly"]["det_checkpoint"]),
            },
            "risk_stats": {
                "static_smoking_segments": static_segments,
                "dynamic_candidate_segments": dynamic_segments,
                "fine_reviewed_segments": fine_segments,
                "highest_risk_segment": highest,
            },
            "segments": segments,
        }


def prepare_job_dir(job_dir: Path, source_name: str, source_file) -> Path:
    if job_dir.exists():
        shutil.rmtree(job_dir)
    originals = job_dir / "original"
    originals.mkdir(parents=True, exist_ok=True)
    target = originals / Path(source_name).name
    with target.open("wb") as f:
        shutil.copyfileobj(source_file, f)
    return target
