"""Test-set guard (contract A0). `open_split` is the only path to test images."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .data.dataset import _TEST_TOKEN, IsicDataset, TestAccessDenied


class TestSetLocked(TestAccessDenied):
    """The test set may not be opened. Scripts map this error to exit code 2."""

    __test__ = False  # not a pytest class


class TestGuard:
    """Refuse the test set unless the frozen files exist and the lock is free."""

    __test__ = False

    def __init__(self, frozen: list[Path], lock: Path):
        self.frozen = [Path(p) for p in frozen]
        self.lock = Path(lock)
        self.acquired = False

    def acquire(self, rerun_reason: str | None, info: dict[str, Any]) -> None:
        """Raise TestSetLocked if a frozen file is missing, or if the lock exists
        and `rerun_reason` is None. Write or append `lock` before it returns."""
        missing = [str(p) for p in self.frozen if not p.is_file()]
        if missing:
            raise TestSetLocked(f"frozen file missing: {', '.join(missing)}")
        previous: list[dict[str, Any]] = []
        if self.lock.exists():
            if rerun_reason is None:
                raise TestSetLocked(f"test set already used (lock {self.lock}); give a rerun reason")
            previous = json.loads(self.lock.read_text(encoding="utf-8"))["uses"]
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rerun_reason": rerun_reason, "info": info}
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        self.lock.write_text(json.dumps({"uses": previous + [entry]}, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        self.acquired = True


def open_split(split_csv: str | Path, partition: str, root: str | Path,
               guard: TestGuard | None = None, transform: Any = None) -> IsicDataset:
    """Open a partition. For `test`, `guard` must be an acquired TestGuard."""
    if partition == "test" and (guard is None or not guard.acquired):
        raise TestSetLocked("the test partition needs an acquired TestGuard")
    return IsicDataset(split_csv, partition, root, transform=transform,
                       _test_token=_TEST_TOKEN if partition == "test" else None)
