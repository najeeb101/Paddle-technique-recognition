"""FastAPI server for the phone app (design.md sections 3.5 and 8). Start it with `py -m padel.server`.

Jobs run one at a time in a background thread. Uploaded copies are deleted after processing;
generated results expire after 24 hours without use. Explicit `keep_uploads` debug mode retains both.
"""
from __future__ import annotations

import os
import queue
import shutil
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .cleanup import RESULT_TTL_S, cleanup_expired, touch_result

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).parent / "static"
HANDS, STROKES = ("right", "left"), ("forehand", "backhand")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".3gp"}


class _ResultFileResponse(FileResponse):
    """Keep result files protected through the complete response, including disconnects."""
    def __init__(self, path, *, release, **kwargs):
        super().__init__(path, **kwargs)
        self.release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.release()


def default_analyzer(weights):
    """The real analysis: pose, swings, scores (analyze_clip), then the overlay video."""
    def run(video, hand, stroke_type, job_dir, progress, skeleton_only=False):
        from padel.analyze import analyze_clip
        from padel.overlay import render_overlay

        result, kp = analyze_clip(video, hand, stroke_type, weights, progress=progress)
        if kp is None:
            return result, None
        progress("overlay")
        t0 = time.perf_counter()
        overlay = render_overlay(video, kp, result, job_dir / "overlay.mp4", blank=skeleton_only)
        result.setdefault("timings_s", {})["overlay"] = round(time.perf_counter() - t0, 2)
        return result, overlay
    return run


def create_app(analyzer=None, workdir=None, keep_uploads: bool = False, *,
               result_ttl_s: float = RESULT_TTL_S, cleanup_interval_s: float = 600) -> FastAPI:
    """`analyzer(video, hand, stroke_type, job_dir, progress, skeleton_only) -> (result dict, overlay path or None)`."""
    workdir = Path(workdir or ROOT / "data" / "jobs")
    if result_ttl_s <= 0 or cleanup_interval_s <= 0:
        raise ValueError("Result retention and cleanup interval must be positive")
    if analyzer is None:
        analyzer = default_analyzer(os.environ.get("PADEL_WEIGHTS", ROOT.parent / "models" / "yolo11m-pose.pt"))
    jobs: dict[str, dict] = {}
    todo: queue.Queue = queue.Queue()
    lock = threading.Lock()
    serving: dict[str, int] = {}
    stop_cleanup = threading.Event()

    def expire_results():
        # Explicit debug retention keeps uploads and their associated outputs.
        if keep_uploads:
            return
        with lock:
            protected = {job for job, data in jobs.items() if data["state"] in {"queued", "running"}}
            protected.update(job for job, count in serving.items() if count)
            for job in cleanup_expired(workdir, protected, ttl_s=result_ttl_s):
                jobs.pop(job, None)

    def cleanup_worker():
        while not stop_cleanup.wait(cleanup_interval_s):
            expire_results()

    def update(job, **fields):
        with lock:
            jobs[job].update(fields)
            if fields.get("state") in {"done", "error"}:
                touch_result(workdir / job)

    def worker():
        while (item := todo.get()) is not None:
            job, video, hand, stroke_type, skeleton_only, recording_name = item
            update(job, state="running", stage="starting")
            try:
                result, overlay = analyzer(video, hand, stroke_type, workdir / job, lambda s: update(job, stage=s),
                                           skeleton_only=skeleton_only)
                result["recording_name"] = recording_name
                result["analysed_at"] = datetime.now(timezone.utc).isoformat()
                outcome = dict(state="done", stage=None, result=result, video=str(overlay) if overlay else None)
            except Exception:  # any crash becomes a readable job error, never a dead server
                traceback.print_exc()  # full details stay in the server window
                outcome = dict(state="error", stage=None, message="The laptop could not read or process this video. "
                               "Try recording it again, or check the server window for details.")
            if not keep_uploads:
                video.unlink(missing_ok=True)
            update(job, **outcome)

    @asynccontextmanager
    async def lifespan(app):
        expire_results()
        threading.Thread(target=worker, daemon=True).start()
        cleaner = threading.Thread(target=cleanup_worker, daemon=True)
        cleaner.start()
        try:
            yield
        finally:
            stop_cleanup.set()
            cleaner.join()
            todo.put(None)

    app = FastAPI(title="Padel technique", lifespan=lifespan)

    def get(job: str) -> dict:
        with lock:
            if job not in jobs:
                raise HTTPException(404, "Unknown job")
            touch_result(workdir / job)
            return dict(jobs[job])

    def serve_file(job: str, path: Path, **kwargs):
        with lock:
            if job not in jobs:
                raise HTTPException(404, "Unknown job")
            serving[job] = serving.get(job, 0) + 1
            touch_result(workdir / job)

        def release():
            with lock:
                count = serving[job] - 1
                if count:
                    serving[job] = count
                else:
                    serving.pop(job)
                touch_result(workdir / job)

        return _ResultFileResponse(path, release=release, **kwargs)

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    @app.post("/analyze")
    def analyze(video: UploadFile = File(...), hand: str = Form(...), stroke_type: str = Form(...),
                skeleton_only: bool = Form(False)):
        if hand not in HANDS:
            raise HTTPException(400, "hand must be right or left")
        if stroke_type not in STROKES:
            raise HTTPException(400, "stroke_type must be forehand or backhand")
        ext = Path(video.filename or "").suffix.lower()
        if not ((video.content_type or "").startswith("video/") or ext in VIDEO_EXT):
            raise HTTPException(400, "Please upload a video file.")
        expire_results()
        job = uuid.uuid4().hex[:12]
        (workdir / job).mkdir(parents=True, exist_ok=True)
        path = workdir / job / f"upload{ext or '.mp4'}"
        with open(path, "wb") as fh:
            shutil.copyfileobj(video.file, fh)
        with lock:
            jobs[job] = dict(state="queued", stage=None)
        todo.put((job, path, hand, stroke_type, skeleton_only, Path(video.filename or "clip").name))
        return {"job_id": job}

    @app.get("/status/{job}")
    def status(job: str):
        j = get(job)
        return {"state": j["state"], "stage": j.get("stage"), "message": j.get("message")}

    @app.get("/result/{job}")
    def result(job: str):
        j = get(job)
        if j["state"] != "done":
            raise HTTPException(409, "Result not ready")
        return j["result"]

    @app.get("/video/{job}")
    def overlay(job: str):
        j = get(job)
        if j["state"] != "done" or not j.get("video"):
            raise HTTPException(404, "No overlay video for this job")
        return serve_file(job, j["video"], media_type="video/mp4")

    @app.get("/download/video/{job}")
    def download_video(job: str):
        j = get(job)
        if j["state"] != "done" or not j.get("video"):
            raise HTTPException(404, "No overlay video for this job")
        return serve_file(job, j["video"], media_type="video/mp4", filename=f"padel-{job}.mp4")

    @app.get("/report/{job}")
    def report(job: str):
        j = get(job)
        if j["state"] != "done":
            raise HTTPException(409, "Result not ready")
        if j["result"].get("failure") or not j["result"].get("strokes"):
            raise HTTPException(404, "No scored stroke available for this report")
        target = workdir / job / "report.pdf"
        if not target.exists():
            from padel.report import build_report
            # Concurrent downloads use distinct temporary files, then atomically publish the PDF.
            temporary = target.with_name(f"report-{uuid.uuid4().hex}.tmp")
            try:
                build_report(j["result"], temporary)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        return serve_file(job, target, media_type="application/pdf", filename=f"padel-{job}.pdf")

    return app
