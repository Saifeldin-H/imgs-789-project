import csv
import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from uncertainty_seg.config import load_config
from uncertainty_seg.train import GainSchedule, main

CFG = load_config("configs/01-baseline-confidence.yaml")


def _synthetic(tmp_path, n=32):
    root = tmp_path / "data"
    pdir = root / "processed" / "isic2018_256"
    (pdir / "images").mkdir(parents=True); (pdir / "masks").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for k in range(n):
        iid = f"ISIC_{k:07d}"
        c, r = rng.integers(80, 176, 2), rng.integers(30, 60)
        yy, xx = np.mgrid[:256, :256]
        m = (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= r * r
        img = np.full((256, 256, 3), 200, np.uint8); img[m] = (90, 50, 40)
        img = np.clip(img + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
        Image.fromarray(img).save(pdir / "images" / f"{iid}.png")
        Image.fromarray(m.astype(np.uint8) * 255).save(pdir / "masks" / f"{iid}.png")
        rows.append(f"{iid},{'train' if k < 24 else 'val'}\n")
    split = tmp_path / "split.csv"
    split.write_text("image_id,partition\n" + "".join(rows))
    cfg_path = tmp_path / "cfg.yaml"
    over = {"base": str((__import__("pathlib").Path("configs") / "_base.yaml").resolve()),
            "experiment": "t", "output_dir": str(tmp_path / "results"),
            "data": {"root": str(root), "split_file": str(split)}}
    cfg_path.write_text(yaml.safe_dump(over))
    return cfg_path


def test_three_epochs_outputs_and_exit_2(tmp_path, monkeypatch):
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    cfg = _synthetic(tmp_path)
    out = tmp_path / "run"
    args = ["--config", str(cfg), "--seed", "1", "--max-epochs", "3", "--device", "cpu",
            "--num-workers", "0", "--no-pretrained"]
    assert main(args + ["--out", str(out)]) == 0
    with (out / "train_log.csv").open() as f:
        log = list(csv.DictReader(f))
    assert len(log) == 3
    assert float(log[2]["train_loss"]) < float(log[0]["train_loss"])
    assert (out / "best.pt").exists() and (out / "config_resolved.yaml").exists()
    run = json.loads((out / "run.json").read_text())
    for k in ("seed", "git_sha", "config_hash", "torch", "smp", "albumentations", "macos", "chip",
              "device", "best_epoch", "best_val_dice", "stop_reason", "total_wall_seconds",
              "peak_mps_driver_mb", "peak_rss_mb", "checkpoint_path", "checkpoint_sha256",
              "encoder_weights_path", "encoder_weights_sha256"):
        assert k in run
    assert run["encoder_weights_path"] is None and run["stop_reason"] == "epoch_cap"
    # (c) a second call with the same --out exits 2
    assert main(args + ["--out", str(out)]) == 2
    # (b) default output folder: <output_dir>/seed<N>
    assert main(args[:5] + ["1", "--device", "cpu", "--num-workers", "0", "--no-pretrained",
                            "--limit-train", "16", "--limit-val", "8"]) == 0
    assert (tmp_path / "results" / "seed1" / "run.json").exists()


def _drive(values):
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    s = GainSchedule(opt, CFG["train"])
    best_epoch, halvings = None, []
    for epoch, v in enumerate(values, start=1):
        lr = opt.param_groups[0]["lr"]
        gain, stop = s.update(v)
        if gain:
            best_epoch = epoch
        if opt.param_groups[0]["lr"] < lr:
            halvings.append((epoch, opt.param_groups[0]["lr"]))
        if stop:
            return best_epoch, halvings, epoch
    return best_epoch, halvings, None


def test_scripted_sequence_d():
    vals = [0.80, 0.82, 0.83] + [0.83005] * 27
    best, halvings, stop = _drive(vals)
    assert best == 3
    assert [e for e, _ in halvings] == [9, 15]
    assert [lr for _, lr in halvings] == pytest.approx([5e-5, 2.5e-5])
    assert stop == 18


def test_scripted_sequence_e_late_gain():
    vals = [0.80, 0.82, 0.83] + [0.83005] * 27
    vals[9] = 0.84
    best, halvings, stop = _drive(vals)
    assert best == 10
    assert stop == 25
