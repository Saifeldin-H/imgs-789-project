"""ISIC 2018 Task 1 download and verification (plan step 3).

The old URLs on isic-challenge-data.s3.amazonaws.com return HTTP 200 with a small
HTML page. Every archive is therefore examined for the zip signature and the
exact byte count before it is used.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

ZIP_MAGIC = b"PK\x03\x04"
CHUNK = 8 * 1024 * 1024
BASE_URL = "https://isic-archive.s3.amazonaws.com/challenges/2018/"


@dataclass(frozen=True)
class Archive:
    name: str
    size: int
    md5: str | None  # single-part S3 ETag; None for multipart uploads
    folder: str      # top-level folder in the zip

    @property
    def url(self) -> str:
        return BASE_URL + self.name


INPUT = Archive("ISIC2018_Task1-2_Training_Input.zip", 11165358566, None,
                "ISIC2018_Task1-2_Training_Input")
GROUND_TRUTH = Archive("ISIC2018_Task1_Training_GroundTruth.zip", 27402895,
                       "ee5e5db7771d48fa2613abc7cb5c24e2", "ISIC2018_Task1_Training_GroundTruth")
ARCHIVES = (INPUT, GROUND_TRUTH)
EXPECTED_COUNT = 2594

IMAGE_RE = re.compile(r"^(ISIC_\d+)\.jpg$")
MASK_RE = re.compile(r"^(ISIC_\d+)_segmentation\.png$")


class VerifyError(RuntimeError):
    """A file failed a check. The message names the file and the check."""


def file_digest(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def check_archive(path: Path, archive: Archive) -> None:
    """Reject a file that is not a zip, has the wrong size, or has the wrong MD5."""
    with path.open("rb") as f:
        head = f.read(4)
    if head != ZIP_MAGIC:
        raise VerifyError(f"{path.name}: not a zip file (first bytes {head!r})")
    size = path.stat().st_size
    if size != archive.size:
        raise VerifyError(f"{path.name}: size {size} bytes, expected {archive.size}")
    if archive.md5 is not None:
        md5 = file_digest(path, "md5")
        if md5 != archive.md5:
            raise VerifyError(f"{path.name}: MD5 {md5}, expected {archive.md5}")


def download(url: str, dest: Path, expected_size: int,
             opener: Callable = urllib.request.urlopen, retries: int = 20,
             log: Callable[[str], None] = print) -> None:
    """Download `url` to `dest` through `dest.part`, with HTTP Range resume.

    The caller examines the `.part` file and renames it. This function only
    downloads; it does not rename.
    """
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have == expected_size:
            return
        if have > expected_size:
            part.unlink()
            have = 0
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with opener(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (have and status == 206) else "wb"
                if mode == "wb":
                    have = 0
                t0, last = time.monotonic(), time.monotonic()
                done = have
                with part.open(mode) as f:
                    while block := resp.read(CHUNK):
                        f.write(block)
                        done += len(block)
                        now = time.monotonic()
                        if now - last > 30:
                            rate = (done - have) / (now - t0) / 1e6
                            log(f"{dest.name}: {done / 1e9:.2f}/{expected_size / 1e9:.2f} GB, {rate:.1f} MB/s")
                            last = now
        except OSError as exc:  # URLError and socket errors are OSError
            log(f"{dest.name}: attempt {attempt + 1} failed: {exc}; retry")
            time.sleep(min(60, 2 ** attempt))
            continue
        if part.stat().st_size == expected_size:
            return
        if part.stat().st_size < expected_size and attempt + 1 < retries:
            log(f"{dest.name}: short read ({part.stat().st_size} bytes); resume")
            continue
        return  # wrong size: check_archive rejects it


def scan_ids(root: Path) -> tuple[set[str], set[str]]:
    """Return the image IDs and the mask IDs found in the extracted folders."""
    img_dir, mask_dir = root / INPUT.folder, root / GROUND_TRUTH.folder
    images = {m.group(1) for p in img_dir.glob("*.jpg") if (m := IMAGE_RE.match(p.name))} \
        if img_dir.is_dir() else set()
    masks = {m.group(1) for p in mask_dir.glob("*.png") if (m := MASK_RE.match(p.name))} \
        if mask_dir.is_dir() else set()
    return images, masks


def check_ids(images: set[str], masks: set[str], expected: int | None = None) -> None:
    expected = EXPECTED_COUNT if expected is None else expected
    if images != masks:
        only_i, only_m = sorted(images - masks)[:5], sorted(masks - images)[:5]
        raise VerifyError(f"ID sets differ: images only {only_i}, masks only {only_m}")
    if len(images) != expected:
        raise VerifyError(f"found {len(images)} image/mask pairs, expected {expected}")


def _mask_info(path: Path) -> tuple[str, bool, bool]:
    a = np.asarray(Image.open(path))
    vals = np.unique(a)
    return path.name, bool(np.isin(vals, (0, 255)).all()), bool((a > 0).any())


def check_masks(mask_dir: Path, workers: int = 8) -> int:
    """Assert every mask has only the values 0 and 255. Return the count of empty masks."""
    paths = sorted(mask_dir.glob("*_segmentation.png"))
    with ThreadPoolExecutor(workers) as ex:
        infos = list(ex.map(_mask_info, paths))
    bad = [n for n, ok, _ in infos if not ok]
    if bad:
        raise VerifyError(f"{len(bad)} masks have values outside {{0, 255}}, first: {bad[:5]}")
    return sum(1 for _, _, fg in infos if not fg)


def data_files(root: Path) -> list[Path]:
    """The extracted image and mask files, as paths relative to `root`, sorted."""
    out = []
    for folder, rx in ((INPUT.folder, IMAGE_RE), (GROUND_TRUTH.folder, MASK_RE)):
        d = root / folder
        if d.is_dir():
            out += [Path(folder) / p.name for p in d.iterdir() if rx.match(p.name)]
    return sorted(out, key=lambda p: p.as_posix())


def hash_files(root: Path, rels: list[Path], workers: int = 8) -> dict[str, str]:
    with ThreadPoolExecutor(workers) as ex:
        digests = ex.map(lambda r: file_digest(root / r), rels)
    return {r.as_posix(): d for r, d in zip(rels, digests)}


def read_manifest(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, rel = line.split("  ", 1)
                out[rel] = digest
    return out


def write_manifest(path: Path, entries: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{d}  {r}\n" for r, d in sorted(entries.items())]
    path.write_text("".join(lines), encoding="utf-8")


def safe_extract(zpath: Path, root: Path) -> None:
    """Extract only the expected image, mask and text members, under `root`."""
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or info.is_dir():
                continue
            target = (root / name).resolve()
            if not str(target).startswith(str(root.resolve()) + os.sep):
                raise VerifyError(f"{zpath.name}: unsafe member path {name!r}")
            z.extract(info, root)


def manifest_matches_data(root: Path, manifest: dict[str, str]) -> bool:
    """True if every data entry (not the archives) of the manifest exists and matches."""
    data = {r: d for r, d in manifest.items() if not r.startswith("archives/")}
    if len(data) != 2 * EXPECTED_COUNT:
        return False
    rels = [Path(r) for r in data]
    if not all((root / r).is_file() for r in rels):
        return False
    return hash_files(root, rels) == data


def run(root: Path, manifest_path: Path, verify_only: bool = False,
        keep_archives: bool = False, opener: Callable = urllib.request.urlopen,
        log: Callable[[str], None] = print) -> int:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(manifest_path)

    if manifest and manifest_matches_data(root, manifest):
        images, masks = scan_ids(root)
        check_ids(images, masks)
        log(f"images={len(images)} masks={len(masks)} ids_match={images == masks}")
        log("data matches the manifest: no download needed")
        return 0
    if verify_only:
        raise VerifyError("data is missing or does not match the manifest (--verify-only)")

    arch_dir = root / "archives"
    arch_dir.mkdir(exist_ok=True)
    for a in ARCHIVES:
        dest = arch_dir / a.name
        if dest.exists():
            check_archive(dest, a)
            continue
        if (root / a.folder).is_dir() and not manifest:
            pass  # extracted before without a manifest; still download to hash the archive
        log(f"download {a.url}")
        download(a.url, dest, a.size, opener=opener, log=log)
        part = dest.with_name(dest.name + ".part")
        check_archive(part, a)
        part.rename(dest)

    entries: dict[str, str] = {}
    for a in ARCHIVES:
        rel = f"archives/{a.name}"
        entries[rel] = file_digest(arch_dir / a.name)
        if rel in manifest and manifest[rel] != entries[rel]:
            raise VerifyError(f"{rel}: SHA-256 differs from the manifest")
        log(f"{rel} sha256={entries[rel]}")

    for a in ARCHIVES:
        log(f"extract {a.name}")
        safe_extract(arch_dir / a.name, root)

    images, masks = scan_ids(root)
    check_ids(images, masks)
    empty = check_masks(root / GROUND_TRUTH.folder)
    log(f"images={len(images)} masks={len(masks)} ids_match={images == masks}")
    log(f"masks with no foreground: {empty}")

    entries.update(hash_files(root, data_files(root)))
    if manifest:
        diff = [r for r in entries if manifest.get(r) != entries[r]]
        if diff or set(manifest) != set(entries):
            raise VerifyError(f"manifest mismatch, first differences: {diff[:5]}")
        log(f"manifest matches: {manifest_path}")
    else:
        write_manifest(manifest_path, entries)
        log(f"manifest written: {manifest_path} ({len(entries)} entries)")

    if not keep_archives:
        for a in ARCHIVES:
            (arch_dir / a.name).unlink()
        log("archives deleted (D8); use --keep-archives to keep them")
    return 0
