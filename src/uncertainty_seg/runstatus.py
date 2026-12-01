"""Durable run status (owner rule 2026-12-02, plan part 5.2).

Every stage and training CLI keeps `<run_dir>/status.json` up to date: command, git SHA, host, pid,
start time, state (running / done / failed), exit code, last update time, and the last epoch or stage.
A crash leaves state `running` with an old `last_update`; `is_stale` treats that as failed.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

STATUS_FILE = "status.json"
REPO = Path(__file__).resolve().parents[2]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def read_status(run_dir: str | Path) -> dict[str, Any] | None:
    """The current status, or None if there is no readable status.json."""
    try:
        return json.loads((Path(run_dir) / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_status(run_dir: str | Path, **fields: Any) -> dict[str, Any]:
    """Merge `fields` into status.json by atomic os.replace and return the new status.

    The first call fills command, git_sha, host, pid, start_time and state "running".
    Every call sets last_update.
    """
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    status = read_status(d)
    if status is None or fields.get("state") == "running":  # a new stage run: fresh process facts
        status = {"command": " ".join(sys.argv), "git_sha": _git_sha(), "host": socket.gethostname(),
                  "pid": os.getpid(), "start_time": _now(), "state": "running", "exit_code": None,
                  "stage": None}
    status.update(fields)
    status["last_update"] = _now()
    tmp = d / f".{STATUS_FILE}.tmp"
    tmp.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, d / STATUS_FILE)
    return status


def is_stale(status: dict[str, Any] | None, minutes: float = 10, now: datetime | None = None) -> bool:
    """True if the run is `running` and its last update is older than `minutes` (treat as failed)."""
    if status is None or status.get("state") != "running":
        return False
    last = datetime.strptime(status["last_update"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return (now or datetime.now(timezone.utc)) - last > timedelta(minutes=minutes)


@contextlib.contextmanager
def track(run_dir: str | Path, stage: str | None = None) -> Iterator[None]:
    """Set state running; on exit set done (exit_code 0), or failed with the error text on an exception.

    A `SystemExit` with a non-zero code sets failed with that exit code. Call `write_status(run_dir,
    stage=...)` inside the block at least once per epoch or stage.
    """
    write_status(run_dir, state="running", stage=stage, exit_code=None, error=None)
    try:
        yield
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        write_status(run_dir, state="done" if code == 0 else "failed", exit_code=code)
        raise
    except BaseException as e:  # noqa: BLE001 - record any failure, then re-raise
        write_status(run_dir, state="failed", exit_code=1, error=f"{type(e).__name__}: {e}")
        raise
    write_status(run_dir, state="done", exit_code=0)
