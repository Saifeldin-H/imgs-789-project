"""Make or check the shared split file (plan step 4, D9 option B).

The image IDs come from the committed checksum manifest, so `--check` needs no data.

  --fetch-lesions  read metadata.clinical.lesion_id for every ID from the ISIC Archive API
                   (https://api.isic-archive.com/api/v2/images/<id>/) and write the lesion file
  (default)        write the split CSV from the IDs and the lesion file
  --check          rebuild the split in memory, compare with the committed CSV, print its SHA-256

Exit codes: 0 ok, 1 mismatch or missing input, 3 a lesion group fits in no partition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from uncertainty_seg.config import load_config
from uncertainty_seg.data.isic import IMAGE_RE, INPUT, read_manifest
from uncertainty_seg.data.split import SplitError, make_grouped_split, split_csv_text

REPO = Path(__file__).resolve().parents[1]
API = "https://api.isic-archive.com/api/v2/images/{}/"


def manifest_ids(manifest: Path) -> list[str]:
    ids = []
    for rel in read_manifest(manifest):
        parts = rel.split("/")
        if len(parts) == 2 and parts[0] == INPUT.folder and (m := IMAGE_RE.match(parts[1])):
            ids.append(m.group(1))
    return sorted(ids)


def fetch_lesion(iid: str) -> tuple[str, str]:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(API.format(iid), timeout=30) as r:
                d = json.load(r)
            if d.get("isic_id") != iid:
                raise ValueError(f"API returned {d.get('isic_id')!r} for {iid}")
            return iid, d.get("metadata", {}).get("clinical", {}).get("lesion_id") or ""
        except (OSError, ValueError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def read_lesions(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as f:
        return {r["image_id"]: r["lesion_id"] for r in csv.DictReader(f)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "01-baseline-confidence.yaml"))
    p.add_argument("--manifest", default=str(REPO / "data" / "checksums" / "isic2018_task1.sha256"))
    p.add_argument("--lesions", default=str(REPO / "data" / "splits" / "isic2018_lesion_groups.csv"))
    p.add_argument("--out", default=None, help="default: data.split_file from the config")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--fetch-lesions", action="store_true")
    g.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    cfg = load_config(a.config)["data"]
    out = Path(a.out) if a.out else REPO / cfg["split_file"]
    ids = manifest_ids(Path(a.manifest))
    sizes = tuple(cfg["split_sizes"][k] for k in ("train", "val", "test"))
    if len(ids) != sum(sizes):
        print(f"FAILED: manifest has {len(ids)} image IDs, expected {sum(sizes)}", file=sys.stderr)
        return 1

    lesions_path = Path(a.lesions)
    if a.fetch_lesions:
        with ThreadPoolExecutor(16) as ex:
            rows = dict(ex.map(fetch_lesion, ids))
        lesions_path.parent.mkdir(parents=True, exist_ok=True)
        lesions_path.write_text("image_id,lesion_id\n" + "".join(f"{i},{rows[i]}\n" for i in ids),
                                encoding="utf-8")
        n_with = sum(1 for v in rows.values() if v)
        sizes_by = {}
        for v in rows.values():
            if v:
                sizes_by[v] = sizes_by.get(v, 0) + 1
        multi = sum(1 for c in sizes_by.values() if c > 1)
        print(f"lesion file: {lesions_path} ids={len(ids)} with_lesion_id={n_with} "
              f"lesions={len(sizes_by)} lesions_with_2plus_images={multi} "
              f"max_images_per_lesion={max(sizes_by.values(), default=0)}")
        return 0

    lesion_of = read_lesions(lesions_path)
    if set(lesion_of) != set(ids):
        print("FAILED: the lesion file IDs differ from the manifest IDs", file=sys.stderr)
        return 1
    try:
        assign = make_grouped_split(ids, lesion_of, seed=cfg["split_seed"], sizes=sizes)
    except SplitError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 3
    text = split_csv_text(assign)
    counts = {k: sum(1 for v in assign.values() if v == k) for k in ("train", "val", "test")}
    if a.check:
        if not out.exists() or out.read_text(encoding="utf-8") != text:
            print(f"FAILED: {out} differs from the rebuilt split", file=sys.stderr)
            return 1
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"split={out} counts={counts} sha256={sha}" + (" check=ok" if a.check else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
