"""Expire only generated job folders; originals and downloaded copies live elsewhere."""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

RESULT_TTL_S = 24 * 60 * 60
LAST_USED = ".last-used"
JOB_ID = re.compile(r"[0-9a-f]{12}")
REPORT_TEMP = re.compile(r"report-[0-9a-f]{32}\.tmp")


def touch_result(folder: Path) -> None:
    """Refresh expiry after completion or access, including across server restarts."""
    try:
        (folder / LAST_USED).touch()
    except OSError:
        # Optional housekeeping metadata must not turn a usable result into an error.
        pass


def _generated_file(path: Path) -> bool:
    return (path.name in {"overlay.mp4", "overlay.raw.mp4", "report.pdf", LAST_USED, ".DS_Store"}
            or path.name.startswith("upload.") or REPORT_TEMP.fullmatch(path.name) is not None)


def cleanup_expired(workdir: Path, protected=(), ttl_s: float = RESULT_TTL_S,
                    now: float | None = None) -> list[str]:
    """Remove idle generated folders only; ignore symlinks and unrecognised contents.

    The latest file timestamp covers legacy jobs without a last-used marker and results
    recently being written. Callers protect queued/running jobs and files being served.
    """
    cutoff = (time.time() if now is None else now) - ttl_s
    protected = set(protected)
    removed = []
    try:
        folders = list(workdir.iterdir())
    except OSError:
        return removed
    for folder in folders:
        if folder.name in protected or not JOB_ID.fullmatch(folder.name):
            continue
        try:
            if folder.is_symlink() or not folder.is_dir():
                continue
            entries = list(folder.iterdir())
            if any(p.is_symlink() or not p.is_file() or not _generated_file(p) for p in entries):
                continue
            last_used = max([folder.stat().st_mtime] + [p.stat().st_mtime for p in entries])
            if last_used >= cutoff:
                continue
            shutil.rmtree(folder)
            removed.append(folder.name)
        except OSError:
            # A locked or concurrently removed file can wait for the next pass.
            continue
    return removed
