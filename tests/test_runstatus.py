from datetime import datetime, timedelta, timezone

import pytest

from uncertainty_seg.runstatus import is_stale, read_status, track, write_status


def test_running_then_done(tmp_path):
    assert read_status(tmp_path) is None
    s = write_status(tmp_path, stage="epoch 1")
    assert s["state"] == "running" and s["pid"] > 0 and s["start_time"] and s["host"] and "git_sha" in s
    start = s["start_time"]
    write_status(tmp_path, stage="epoch 2")
    s = read_status(tmp_path)
    assert s["stage"] == "epoch 2" and s["start_time"] == start and s["state"] == "running"
    write_status(tmp_path, state="done", exit_code=0)
    assert read_status(tmp_path)["state"] == "done" and read_status(tmp_path)["exit_code"] == 0
    assert not list(tmp_path.glob(".*tmp"))


def test_track_done_and_failed(tmp_path):
    with track(tmp_path / "a", "val"):
        assert read_status(tmp_path / "a")["state"] == "running"
    assert read_status(tmp_path / "a")["state"] == "done" and read_status(tmp_path / "a")["exit_code"] == 0
    with pytest.raises(RuntimeError):
        with track(tmp_path / "b", "val"):
            raise RuntimeError("boom")
    s = read_status(tmp_path / "b")
    assert s["state"] == "failed" and s["exit_code"] == 1 and s["error"] == "RuntimeError: boom"
    with pytest.raises(SystemExit):
        with track(tmp_path / "c"):
            raise SystemExit(2)
    assert read_status(tmp_path / "c")["state"] == "failed" and read_status(tmp_path / "c")["exit_code"] == 2


def test_is_stale(tmp_path):
    s = write_status(tmp_path)
    now = datetime.now(timezone.utc)
    assert not is_stale(s, 10, now + timedelta(minutes=9))
    assert is_stale(s, 10, now + timedelta(minutes=11))
    assert not is_stale(dict(s, state="done"), 10, now + timedelta(hours=5))
    assert not is_stale(None)
