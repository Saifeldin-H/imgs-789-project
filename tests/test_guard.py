import json

import numpy as np
import pytest
from PIL import Image

from uncertainty_seg.guard import TestGuard, TestSetLocked, open_split


def _frozen(tmp_path):
    f = tmp_path / "selection.json"
    f.write_text("{}")
    return f


def _data(tmp_path):
    root = tmp_path / "proc"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(root / "images" / "i1.png")
    Image.fromarray(np.zeros((4, 4), np.uint8)).save(root / "masks" / "i1.png")
    csv = tmp_path / "split.csv"
    csv.write_text("image_id,partition\ni1,test\ni2,val\n")
    return csv, root


def test_missing_frozen_file_raises_and_writes_no_lock(tmp_path):
    g = TestGuard([tmp_path / "nope.json"], tmp_path / "lock.json")
    with pytest.raises(TestSetLocked):
        g.acquire(None, {})
    assert not (tmp_path / "lock.json").exists() and not g.acquired


def test_first_acquire_writes_lock(tmp_path):
    g = TestGuard([_frozen(tmp_path)], tmp_path / "t" / "lock.json")
    g.acquire(None, {"sha": "abc"})
    assert g.acquired
    uses = json.loads((tmp_path / "t" / "lock.json").read_text())["uses"]
    assert len(uses) == 1 and uses[0]["info"] == {"sha": "abc"} and uses[0]["rerun_reason"] is None


def test_second_acquire_needs_reason_and_appends(tmp_path):
    lock = tmp_path / "lock.json"
    TestGuard([_frozen(tmp_path)], lock).acquire(None, {})
    g2 = TestGuard([_frozen(tmp_path)], lock)
    with pytest.raises(TestSetLocked):
        g2.acquire(None, {})
    assert not g2.acquired and len(json.loads(lock.read_text())["uses"]) == 1
    g2.acquire("bug fix in plot", {"n": 2})
    uses = json.loads(lock.read_text())["uses"]
    assert [u["rerun_reason"] for u in uses] == [None, "bug fix in plot"]


def test_open_split_test_needs_acquired_guard(tmp_path):
    csv, root = _data(tmp_path)
    with pytest.raises(TestSetLocked):
        open_split(csv, "test", root)
    g = TestGuard([_frozen(tmp_path)], tmp_path / "lock.json")
    with pytest.raises(TestSetLocked):
        open_split(csv, "test", root, guard=g)  # guard exists but not acquired
    g.acquire(None, {})
    assert len(open_split(csv, "test", root, guard=g)) == 1


def test_open_split_val_needs_no_guard(tmp_path):
    csv, root = _data(tmp_path)
    assert open_split(csv, "val", root).ids == ["i2"]
