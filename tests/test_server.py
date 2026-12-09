import time
import os
import threading
import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from padel.server.app import create_app

RESULT = {"clip": "c.mp4", "hand": "right", "stroke_type": "forehand", "strokes": [], "warnings": [], "failure": None}


def fake_analyzer(video, hand, stroke_type, job_dir, progress, skeleton_only=False):
    progress("pose")
    out = job_dir / "overlay.mp4"
    out.write_bytes(b"fake mp4")
    return {**RESULT, "hand": hand, "stroke_type": stroke_type, "skeleton_only": skeleton_only}, out


def broken_analyzer(video, hand, stroke_type, job_dir, progress, skeleton_only=False):
    raise RuntimeError(f"cannot open video {video}")


def client(tmp_path, analyzer=fake_analyzer):
    return TestClient(create_app(analyzer=analyzer, workdir=tmp_path))


def upload(c, hand="right", stroke_type="forehand", name="clip.mp4", ctype="video/mp4"):
    return c.post("/analyze", data={"hand": hand, "stroke_type": stroke_type}, files={"video": (name, b"\x00" * 100, ctype)})


def wait_until_finished(c, job):
    for _ in range(200):
        s = c.get(f"/status/{job}").json()
        if s["state"] in ("done", "error"):
            return s
        time.sleep(0.02)
    raise AssertionError("job never finished")


def test_upload_runs_a_job_and_serves_result_and_video(tmp_path):
    with client(tmp_path) as c:
        r = upload(c, hand="left", stroke_type="backhand")
        assert r.status_code == 200
        job = r.json()["job_id"]
        assert wait_until_finished(c, job)["state"] == "done"
        res = c.get(f"/result/{job}").json()
        assert res["hand"] == "left" and res["stroke_type"] == "backhand"
        assert c.get(f"/video/{job}").content == b"fake mp4"


def test_skeleton_only_choice_reaches_the_analyzer(tmp_path):
    with client(tmp_path) as c:
        on = c.post("/analyze", data={"hand": "right", "stroke_type": "forehand", "skeleton_only": "true"},
                    files={"video": ("clip.mp4", b"\x00" * 100, "video/mp4")}).json()["job_id"]
        off = upload(c).json()["job_id"]
        wait_until_finished(c, on), wait_until_finished(c, off)
        assert c.get(f"/result/{on}").json()["skeleton_only"] is True
        assert c.get(f"/result/{off}").json()["skeleton_only"] is False


def test_uploaded_video_is_deleted_after_processing(tmp_path):
    with client(tmp_path) as c:
        job = upload(c).json()["job_id"]
        wait_until_finished(c, job)
        assert not list(tmp_path.rglob("upload*"))


def test_analyzer_crash_becomes_a_readable_error(tmp_path):
    with client(tmp_path, broken_analyzer) as c:
        job = upload(c).json()["job_id"]
        s = wait_until_finished(c, job)
        assert s["state"] == "error" and "could not read or process" in s["message"]
        assert str(tmp_path) not in s["message"]                          # no laptop paths shown to the player


def test_bad_inputs_are_refused(tmp_path):
    with client(tmp_path) as c:
        assert upload(c, hand="middle").status_code == 400
        assert upload(c, stroke_type="smash").status_code == 400
        assert upload(c, name="notes.txt", ctype="text/plain").status_code == 400


def test_unknown_job_is_404(tmp_path):
    with client(tmp_path) as c:
        assert c.get("/status/nope").status_code == 404
        assert c.get("/result/nope").status_code == 404


def test_phone_page_is_served(tmp_path):
    with client(tmp_path) as c:
        r = c.get("/")
        assert r.status_code == 200 and "<html" in r.text.lower()


def make_old(folder):
    past = time.time() - 7200
    for path in folder.iterdir():
        os.utime(path, (past, past))
    os.utime(folder, (past, past))


def test_startup_removes_abandoned_expired_results(tmp_path):
    old = tmp_path / ("a" * 12)
    old.mkdir()
    (old / "overlay.mp4").write_bytes(b"old")
    make_old(old)
    with TestClient(create_app(analyzer=fake_analyzer, workdir=tmp_path, result_ttl_s=60)):
        assert not old.exists()


def test_access_refreshes_retention_while_idle_completed_results_expire(tmp_path):
    app = create_app(analyzer=fake_analyzer, workdir=tmp_path, result_ttl_s=60, cleanup_interval_s=3600)
    with TestClient(app) as c:
        viewed, idle = upload(c).json()["job_id"], upload(c).json()["job_id"]
        wait_until_finished(c, viewed), wait_until_finished(c, idle)
        make_old(tmp_path / viewed), make_old(tmp_path / idle)
        assert c.get(f"/result/{viewed}").status_code == 200
        new = upload(c).json()["job_id"]
        wait_until_finished(c, new)
        assert (tmp_path / viewed).exists() and not (tmp_path / idle).exists()
        assert c.get(f"/status/{idle}").status_code == 404
        assert c.get(f"/download/video/{viewed}").content == b"fake mp4"


def test_background_cleanup_expires_idle_results_without_a_new_upload(tmp_path):
    app = create_app(analyzer=fake_analyzer, workdir=tmp_path, result_ttl_s=60, cleanup_interval_s=.02)
    with TestClient(app) as c:
        job = upload(c).json()["job_id"]
        wait_until_finished(c, job)
        make_old(tmp_path / job)
        until = time.monotonic() + 2
        while (tmp_path / job).exists() and time.monotonic() < until:
            time.sleep(.01)
        assert not (tmp_path / job).exists()
        assert c.get(f"/status/{job}").status_code == 404


def test_running_and_queued_uploads_are_not_deleted(tmp_path):
    started, proceed = threading.Event(), threading.Event()
    def slow_analyzer(*args, **kwargs):
        started.set()
        assert proceed.wait(3)
        return fake_analyzer(*args, **kwargs)
    app = create_app(analyzer=slow_analyzer, workdir=tmp_path, result_ttl_s=60)
    with TestClient(app) as c:
        running = upload(c).json()["job_id"]
        assert started.wait(2)
        try:
            queued = upload(c).json()["job_id"]
            make_old(tmp_path / running), make_old(tmp_path / queued)
            third = upload(c).json()["job_id"]
            assert (tmp_path / running / "upload.mp4").exists()
            assert (tmp_path / queued / "upload.mp4").exists()
        finally:
            proceed.set()
        for job in (running, queued, third):
            assert wait_until_finished(c, job)["state"] == "done"


def test_download_protects_files_until_the_response_finishes(tmp_path, monkeypatch):
    from fastapi.responses import FileResponse
    original = FileResponse.__call__
    started, proceed = threading.Event(), threading.Event()
    async def slow_response(self, *args):
        started.set()
        assert await asyncio.to_thread(proceed.wait, 3)
        await original(self, *args)
    monkeypatch.setattr(FileResponse, "__call__", slow_response)
    app = create_app(analyzer=fake_analyzer, workdir=tmp_path, result_ttl_s=60)
    with TestClient(app) as c, ThreadPoolExecutor() as pool:
        job = upload(c).json()["job_id"]
        wait_until_finished(c, job)
        downloading = pool.submit(c.get, f"/download/video/{job}")
        assert started.wait(2)
        try:
            make_old(tmp_path / job)
            other = upload(c).json()["job_id"]
            assert (tmp_path / job / "overlay.mp4").exists()
        finally:
            proceed.set()
        assert downloading.result(timeout=3).content == b"fake mp4"
        wait_until_finished(c, other)


def test_failed_file_response_releases_cleanup_protection(tmp_path, monkeypatch):
    from fastapi.responses import FileResponse
    async def broken_response(self, *args):
        raise RuntimeError("disconnected")
    monkeypatch.setattr(FileResponse, "__call__", broken_response)
    app = create_app(analyzer=fake_analyzer, workdir=tmp_path, result_ttl_s=60)
    with TestClient(app, raise_server_exceptions=False) as c:
        job = upload(c).json()["job_id"]
        wait_until_finished(c, job)
        assert c.get(f"/download/video/{job}").status_code == 500
        make_old(tmp_path / job)
        other = upload(c).json()["job_id"]
        wait_until_finished(c, other)
        assert not (tmp_path / job).exists()


def test_explicit_debug_upload_retention_is_preserved(tmp_path):
    app = create_app(analyzer=fake_analyzer, workdir=tmp_path, keep_uploads=True, result_ttl_s=60)
    with TestClient(app) as c:
        job = upload(c).json()["job_id"]
        wait_until_finished(c, job)
        make_old(tmp_path / job)
        other = upload(c).json()["job_id"]
        wait_until_finished(c, other)
        assert (tmp_path / job / "upload.mp4").exists()
