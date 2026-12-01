import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from uncertainty_seg.data import isic


def _png(value, size=(4, 4)):
    b = io.BytesIO()
    Image.fromarray(np.full(size, value, np.uint8)).save(b, format="PNG")
    return b.getvalue()


def _make_tree(root: Path, ids, mask_value=255, drop_mask=None):
    (root / isic.INPUT.folder).mkdir(parents=True)
    (root / isic.GROUND_TRUTH.folder).mkdir(parents=True)
    for i in ids:
        (root / isic.INPUT.folder / f"{i}.jpg").write_bytes(b"jpg")
        if i != drop_mask:
            (root / isic.GROUND_TRUTH.folder / f"{i}_segmentation.png").write_bytes(_png(mask_value))


def test_html_named_zip_is_rejected(tmp_path):
    f = tmp_path / "x.zip"
    f.write_bytes(b"<html>Moved</html>")
    a = isic.Archive("x.zip", f.stat().st_size, None, "x")
    with pytest.raises(isic.VerifyError, match="not a zip"):
        isic.check_archive(f, a)


def test_wrong_byte_count_is_rejected(tmp_path):
    f = tmp_path / "x.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("a.txt", "a")
    a = isic.Archive("x.zip", f.stat().st_size + 1, None, "x")
    with pytest.raises(isic.VerifyError, match="size"):
        isic.check_archive(f, a)
    isic.check_archive(f, isic.Archive("x.zip", f.stat().st_size, None, "x"))  # correct size passes


def test_missing_mask_fails_id_check(tmp_path):
    _make_tree(tmp_path, ["ISIC_0000001", "ISIC_0000002"], drop_mask="ISIC_0000002")
    images, masks = isic.scan_ids(tmp_path)
    with pytest.raises(isic.VerifyError, match="ID sets differ"):
        isic.check_ids(images, masks, expected=2)


def test_mask_value_128_fails(tmp_path):
    _make_tree(tmp_path, ["ISIC_0000001"], mask_value=128)
    with pytest.raises(isic.VerifyError, match="outside"):
        isic.check_masks(tmp_path / isic.GROUND_TRUTH.folder)


def test_second_run_makes_no_http_request(tmp_path, monkeypatch):
    ids = [f"ISIC_{i:07d}" for i in range(3)]
    _make_tree(tmp_path, ids)
    monkeypatch.setattr(isic, "EXPECTED_COUNT", 3)
    manifest = tmp_path / "m.sha256"
    isic.write_manifest(manifest, isic.hash_files(tmp_path, isic.data_files(tmp_path)))

    def opener(*a, **k):
        raise AssertionError("HTTP request made")

    lines = []
    assert isic.run(tmp_path, manifest, opener=opener, log=lines.append) == 0
    assert "images=3 masks=3 ids_match=True" in lines
    assert any("no download needed" in s for s in lines)
