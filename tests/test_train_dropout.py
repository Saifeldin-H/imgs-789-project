import json

import numpy as np
import torch
import yaml
from PIL import Image

from uncertainty_seg.models.mc_dropout import dropout_modules, load_model
from uncertainty_seg.config import load_config
from uncertainty_seg.train import main


def synthetic(tmp_path, n=16):
    """Tiny ISIC-like data set and a config file in tmp_path. Return the config path."""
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
        Image.fromarray(img).save(pdir / "images" / f"{iid}.png")
        Image.fromarray(m.astype(np.uint8) * 255).save(pdir / "masks" / f"{iid}.png")
        rows.append(f"{iid},{'train' if k < 8 else 'val' if k < 12 else 'test'}\n")
    split = tmp_path / "split.csv"
    split.write_text("image_id,partition\n" + "".join(rows))
    cfg_path = tmp_path / "cfg.yaml"
    from pathlib import Path
    over = {"base": str((Path("configs") / "_base.yaml").resolve()), "experiment": "t",
            "output_dir": str(tmp_path / "results"), "data": {"root": str(root), "split_file": str(split)}}
    cfg_path.write_text(yaml.safe_dump(over))
    return cfg_path


def test_train_with_dropout_p_and_lr(tmp_path, monkeypatch):
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    cfg = synthetic(tmp_path)
    out = tmp_path / "run"
    rc = main(["--config", str(cfg), "--seed", "1", "--max-epochs", "1", "--limit-train", "8", "--limit-val", "4",
               "--device", "cpu", "--num-workers", "0", "--no-pretrained", "--dropout-p", "0.3", "--lr", "1e-5",
               "--out", str(out)])
    assert rc == 0
    run = json.loads((out / "run.json").read_text())
    assert run["dropout_p"] == 0.3 and run["lr"] == 1e-5
    assert yaml.safe_load((out / "config_resolved.yaml").read_text())["model"]["dropout_p"] == 0.3
    # the checkpoint loads with the same builder, from the config alone or with dropout_p in the ckpt
    model = load_model(out / "best.pt", load_config(cfg))
    assert len(dropout_modules(model)) == 6 and dropout_modules(model)[0].p == 0.3
    assert torch.load(out / "best.pt", weights_only=False)["dropout_p"] == 0.3


def test_train_default_has_no_dropout(tmp_path, monkeypatch):
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    cfg = synthetic(tmp_path)
    out = tmp_path / "run"
    assert main(["--config", str(cfg), "--seed", "1", "--max-epochs", "1", "--limit-train", "8", "--limit-val", "4",
                 "--device", "cpu", "--num-workers", "0", "--no-pretrained", "--out", str(out)]) == 0
    run = json.loads((out / "run.json").read_text())
    assert run["dropout_p"] is None and run["lr"] == 1e-4


def test_status_running_to_done_and_to_failed(tmp_path, monkeypatch):
    import pytest
    from uncertainty_seg.runstatus import read_status
    from uncertainty_seg.train import RunStatus

    seen = []
    with RunStatus(tmp_path / "ok", ["cmd", "a"]) as st:
        seen.append(read_status(tmp_path / "ok")["state"])
        st.update({"epoch": 3})
        seen.append(read_status(tmp_path / "ok")["progress"])
    s = read_status(tmp_path / "ok")
    assert seen == ["running", {"epoch": 3}] and s["state"] == "done" and s["exit_code"] == 0
    assert {"command", "git_sha", "host", "pid", "start_time", "last_update"} <= set(s)
    with pytest.raises(RuntimeError):
        with RunStatus(tmp_path / "bad", "cmd"):
            raise RuntimeError("boom")
    s = read_status(tmp_path / "bad")
    assert s["state"] == "failed" and s["exit_code"] == 1 and "boom" in s["error"]

    # a real training run: status updated per epoch, ends done, marker written; a crash ends failed
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    cfg = synthetic(tmp_path)
    out = tmp_path / "run"
    args = ["--config", str(cfg), "--seed", "1", "--max-epochs", "2", "--limit-train", "8", "--limit-val", "4",
            "--device", "cpu", "--num-workers", "0", "--no-pretrained", "--out", str(out)]
    assert main(args) == 0
    s = read_status(out)
    assert s["state"] == "done" and s["progress"]["epoch"] == 2 and (out / "train.done.json").is_file()
    bad = tmp_path / "bad_run"
    with pytest.raises(Exception):
        main([*args[:-1], str(bad), "--dropout-p", "1.5"])  # invalid rate
    assert read_status(bad)["state"] == "failed"


def test_results_root_from_env_and_flag(tmp_path, monkeypatch):
    from uncertainty_seg.train import output_dir, results_root

    cfg = {"output_dir": "results/02-x"}
    monkeypatch.delenv("RESULTS_ROOT", raising=False)
    assert output_dir(cfg).name == "02-x" and output_dir(cfg).parent.name == "results"
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "env"))
    assert output_dir(cfg) == tmp_path / "env" / "02-x"
    assert output_dir(cfg, tmp_path / "flag") == tmp_path / "flag" / "02-x"
    assert results_root(tmp_path / "flag") == tmp_path / "flag"
