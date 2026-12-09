import os
import time

import pytest

from padel.server.cleanup import LAST_USED, RESULT_TTL_S, cleanup_expired, touch_result

NOW = 1_800_000_000


def generated(root, name, *, age=2 * RESULT_TTL_S, names=("overlay.mp4", "report.pdf")):
    folder = root / name
    folder.mkdir(parents=True)
    for name in names:
        file = folder / name
        file.write_bytes(b"generated")
        os.utime(file, (NOW - age, NOW - age))
    os.utime(folder, (NOW - age, NOW - age))
    return folder


def test_expired_generated_results_removed_recent_results_and_originals_preserved(tmp_path):
    root = tmp_path / "jobs"
    old = generated(root, "a" * 12)
    recent = generated(root, "b" * 12, age=30)
    original = tmp_path / "Videos" / "original.mov"
    saved = tmp_path / "Downloads" / "padel.mp4"
    for path in (original, saved):
        path.parent.mkdir()
        path.write_bytes(b"keep")
    assert cleanup_expired(root, now=NOW) == [old.name]
    assert not old.exists() and recent.exists()
    assert original.read_bytes() == saved.read_bytes() == b"keep"


def test_queued_running_and_served_folders_can_be_protected(tmp_path):
    folders = [generated(tmp_path, digit * 12) for digit in "abc"]
    assert cleanup_expired(tmp_path, protected=[x.name for x in folders], now=NOW) == []
    assert all(x.exists() for x in folders)


def test_recent_access_marker_preserves_an_old_legacy_result(tmp_path):
    folder = generated(tmp_path, "a" * 12)
    marker = folder / LAST_USED
    marker.touch()
    os.utime(marker, (NOW - 30, NOW - 30))
    os.utime(folder, (NOW - RESULT_TTL_S * 2, NOW - RESULT_TTL_S * 2))
    assert cleanup_expired(tmp_path, now=NOW) == []


def test_touch_updates_access_marker(tmp_path):
    folder = generated(tmp_path, "a" * 12)
    before = time.time()
    touch_result(folder)
    assert (folder / LAST_USED).exists()
    assert before - 1 <= (folder / LAST_USED).stat().st_mtime <= time.time() + 1


def test_unrecognised_names_and_user_contents_are_left_alone(tmp_path):
    unrelated = generated(tmp_path, "original-videos")
    unknown = generated(tmp_path, "a" * 12, names=("overlay.mp4", "personal.txt"))
    assert cleanup_expired(tmp_path, now=NOW) == []
    assert unrelated.exists() and unknown.exists()


def test_symlinked_folders_and_files_are_not_followed(tmp_path):
    target = tmp_path / "outside"
    target.mkdir()
    (target / "overlay.mp4").write_bytes(b"keep")
    try:
        (tmp_path / ("b" * 12)).symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks is not permitted on this platform")
    linked_file = generated(tmp_path, "c" * 12)
    (linked_file / "overlay.mp4").unlink()
    (linked_file / "overlay.mp4").symlink_to(target / "overlay.mp4")
    assert cleanup_expired(tmp_path, now=NOW) == []
    assert linked_file.exists()
    assert (target / "overlay.mp4").read_bytes() == b"keep"


def test_abandoned_raw_upload_and_partial_report_are_removed(tmp_path):
    folder = generated(tmp_path, "a" * 12, names=("upload.mov", "overlay.raw.mp4", "report-" + "f" * 32 + ".tmp"))
    assert cleanup_expired(tmp_path, now=NOW) == [folder.name]
    assert not folder.exists()


def test_a_recently_written_output_is_not_expired(tmp_path):
    folder = generated(tmp_path, "a" * 12)
    os.utime(folder / "overlay.mp4", (NOW, NOW))
    assert cleanup_expired(tmp_path, now=NOW) == []


def test_missing_root_and_locked_folder_do_not_break_cleanup(tmp_path, monkeypatch):
    assert cleanup_expired(tmp_path / "absent", now=NOW) == []
    folder = generated(tmp_path, "a" * 12)
    def locked(path):
        raise PermissionError("file busy")
    monkeypatch.setattr("padel.server.cleanup.shutil.rmtree", locked)
    assert cleanup_expired(tmp_path, now=NOW) == []
    assert folder.exists()
