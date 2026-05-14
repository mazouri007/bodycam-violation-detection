from __future__ import annotations

import queue
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.pipeline import ViolationPipeline, now_iso, prepare_job_dir
from backend.report import read_json, write_json
from src.common import project_root


ROOT = project_root()
JOBS_DIR = ROOT / "workdir" / "jobs"
STATUS_FILE = "status.json"

app = FastAPI(title="Bodycam Violation Detection System")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(JOBS_DIR)), name="media")

job_queue: queue.Queue[dict] = queue.Queue()
worker_started = False
worker_lock = threading.Lock()


def status_path(job_id: str) -> Path:
    return JOBS_DIR / job_id / STATUS_FILE


def save_status(job_id: str, data: dict) -> None:
    path = status_path(job_id)
    current = {}
    if path.exists():
        current = read_json(path)
    current.update(data)
    current["updated_at"] = now_iso()
    write_json(path, current)


def load_status(job_id: str) -> dict:
    path = status_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    return read_json(path)


def summarize_job(job_id: str) -> dict:
    status = load_status(job_id)
    report_path = JOBS_DIR / job_id / "report.json"
    if report_path.exists():
        report = read_json(report_path)
        status["risk_stats"] = report.get("risk_stats")
        status["summary"] = report.get("summary")
    return status


def worker_loop() -> None:
    while True:
        item = job_queue.get()
        job_id = item["job_id"]
        action = item.get("action", "initial")
        job_dir = JOBS_DIR / job_id
        try:
            status = load_status(job_id)
            source_video = Path(status["source_video"])
            static_conf = float(status.get("static_conf", 0.6))

            def update_progress(progress: dict) -> None:
                save_status(job_id, {"progress": progress})

            pipeline = ViolationPipeline(
                job_id=job_id,
                job_dir=job_dir,
                device=status.get("device", "cuda:0"),
                static_conf=static_conf,
            )

            if action == "fine_review":
                save_status(
                    job_id,
                    {
                        "status": "fine_running",
                        "progress": {
                            "stage": "fine_review",
                            "current_clip": 0,
                            "total_clips": None,
                            "message": "准备执行精细复核",
                        },
                        "error": None,
                    },
                )
                report = pipeline.run_fine_review(update_progress)
                save_status(
                    job_id,
                    {
                        "status": "completed",
                        "progress": {
                            "stage": "completed",
                            "current_clip": report["risk_stats"]["fine_reviewed_segments"],
                            "total_clips": report["risk_stats"]["dynamic_candidate_segments"],
                            "message": "精细复核完成",
                        },
                        "report_url": f"/api/jobs/{job_id}/report",
                        "report_html_url": f"/api/jobs/{job_id}/report.html",
                    },
                )
            else:
                save_status(
                    job_id,
                    {
                        "status": "running",
                        "progress": {
                            "stage": "starting",
                            "current_clip": 0,
                            "total_clips": None,
                            "message": "任务启动",
                        },
                        "error": None,
                    },
                )
                report = pipeline.run_initial(source_video, update_progress)
                save_status(
                    job_id,
                    {
                        "status": "review_ready",
                        "progress": {
                            "stage": "review_ready",
                            "current_clip": report["summary"]["processed_segment_count"],
                            "total_clips": report["summary"]["segment_count"],
                            "message": "静态检测和粗识别完成，等待选择是否精细复核",
                        },
                        "report_url": f"/api/jobs/{job_id}/report",
                        "report_html_url": f"/api/jobs/{job_id}/report.html",
                    },
                )
        except Exception as exc:
            save_status(
                job_id,
                {
                    "status": "failed",
                    "error": str(exc),
                    "progress": {
                        "stage": "failed",
                        "message": str(exc),
                    },
                },
            )
        finally:
            job_queue.task_done()


def ensure_worker() -> None:
    global worker_started
    with worker_lock:
        if worker_started:
            return
        thread = threading.Thread(target=worker_loop, daemon=True)
        thread.start()
        worker_started = True


@app.on_event("startup")
def startup() -> None:
    ensure_worker()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "jobs_dir": str(JOBS_DIR)}


@app.post("/api/jobs")
def create_job(file: UploadFile = File(...), device: str = "cuda:0", static_conf: float = Form(0.6)) -> dict:
    ensure_worker()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}:
        raise HTTPException(status_code=400, detail="Unsupported video format")
    if static_conf < 0.05 or static_conf > 0.95:
        raise HTTPException(status_code=400, detail="static_conf must be between 0.05 and 0.95")
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    source_video = prepare_job_dir(job_dir, file.filename, file.file)
    save_status(
        job_id,
        {
            "job_id": job_id,
            "status": "queued",
            "created_at": now_iso(),
            "source_name": file.filename,
            "source_video": str(source_video),
            "device": device,
            "static_conf": static_conf,
            "progress": {
                "stage": "queued",
                "current_clip": 0,
                "total_clips": None,
                "message": "等待分析",
            },
            "error": None,
        },
    )
    job_queue.put({"job_id": job_id, "action": "initial"})
    return {"job_id": job_id}


@app.post("/api/jobs/{job_id}/fine-review")
def start_fine_review(job_id: str) -> dict:
    ensure_worker()
    status = load_status(job_id)
    if status["status"] in {"queued", "running", "fine_running"}:
        raise HTTPException(status_code=409, detail="Job is already running")
    report_path = JOBS_DIR / job_id / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not available")
    report = read_json(report_path)
    candidates = [
        segment
        for segment in report.get("segments", [])
        if segment.get("coarse", {}).get("is_violation_candidate") and not segment.get("fine")
    ]
    if not candidates:
        raise HTTPException(status_code=400, detail="No candidate segments need fine review")
    save_status(
        job_id,
        {
            "status": "queued",
            "progress": {
                "stage": "queued_fine_review",
                "current_clip": 0,
                "total_clips": len(candidates),
                "message": "精细复核已加入队列",
            },
            "error": None,
        },
    )
    job_queue.put({"job_id": job_id, "action": "fine_review"})
    return {"job_id": job_id, "queued": True, "candidate_count": len(candidates)}


@app.get("/api/jobs")
def list_jobs():
    jobs = []
    for status_file in sorted(JOBS_DIR.glob(f"*/{STATUS_FILE}"), key=lambda p: p.stat().st_mtime, reverse=True):
        jobs.append(summarize_job(status_file.parent.name))
    return jobs


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return summarize_job(job_id)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    status = load_status(job_id)
    if status["status"] in {"queued", "running", "fine_running"}:
        raise HTTPException(status_code=409, detail="Running jobs cannot be deleted")
    job_dir = (JOBS_DIR / job_id).resolve()
    jobs_root = JOBS_DIR.resolve()
    if jobs_root not in job_dir.parents:
        raise HTTPException(status_code=400, detail="Invalid job path")
    if job_dir.exists():
        shutil.rmtree(job_dir)
    return {"job_id": job_id, "deleted": True}


@app.get("/api/jobs/{job_id}/report")
def get_report(job_id: str) -> dict:
    report_path = JOBS_DIR / job_id / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not available")
    return read_json(report_path)


@app.get("/api/jobs/{job_id}/report.html")
def get_report_html(job_id: str):
    report_path = JOBS_DIR / job_id / "report.html"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="HTML report not available")
    return FileResponse(str(report_path), media_type="text/html", filename=f"{job_id}_report.html")
