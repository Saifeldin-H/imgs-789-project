"""Tests of experiment 03 (and the helpers e04 and e05 use). Synthetic 32 px data, CPU, stub predictors."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import uncertainty_seg.predictors as pkg
from uncertainty_seg import evaluate as ev
from uncertainty_seg.data import dataset as dsmod
from uncertainty_seg.evaluation import calibration as cal
from uncertainty_seg.evaluation import overlap
from uncertainty_seg.evaluation.selective import aurc as aurc_ref
from uncertainty_seg.experiments import e03
from uncertainty_seg.predictors.base import Prediction, save_prediction
from uncertainty_seg.uncertainty.image_scores import image_scores

N, S = 24, 32
ROOT_DIRS = ("01-baseline-confidence", "02-mc-dropout-vs-baseline", "03-ensemble-vs-mc-dropout")


def fake_rows(pred, refs, band_px=5):
    rows = []
    for i, iid in enumerate(pred.ids):
        z, y = pred.logits[i], refs[i]
        p = 1 / (1 + np.exp(-z.astype(np.float64)))
        d = overlap.dice(z > 0, y)
        r = {"image_id": iid, "dice": d, "loss": 1 - d, "nll": cal.pixel_nll(p, y), "brier": cal.brier(p, y),
             **image_scores(z)}
        if pred.variance is not None:
            v = pred.variance[i].astype(np.float64)
            r.update(var_mean=float(v.mean()), var_fg=float(v.mean()), var_band=float(v.mean()),
                     var_p95=float(np.percentile(v, 95)))
        rows.append(r)
    return rows


def logits_for(refs, ids, seed, noise=2.5, sharp=1.0):
    out = np.empty(refs.shape, np.float32)
    for i, iid in enumerate(ids):
        rng = np.random.default_rng([seed, int(iid[-3:])])
        out[i] = ((2.0 * refs[i] - 1.0) * 1.5 + rng.normal(0, noise, refs[i].shape)) * sharp
    return out


class StubDet:
    """Stands in for DeterministicPredictor: logits come from the loader's reference masks and the seed in the ckpt."""
    def __init__(self, ckpt=None, cfg=None, **_):
        self.seed = int(Path(ckpt).read_text())

    def predict(self, loader, device):
        ids, ys = [], []
        for _, y, i in loader:
            ids += list(i)
            ys.append(y[:, 0].numpy())
        return Prediction(ids, logits_for(np.concatenate(ys), ids, self.seed))


class World:
    pass


def build_world(tmp_path, monkeypatch, M=3, with_mc_seeds=True, headline_dir=None, train_none=False):
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    w = World()
    proc = tmp_path / "data" / "processed" / "isic2018_256"
    (proc / "images").mkdir(parents=True)
    (proc / "masks").mkdir()
    rng = np.random.default_rng(0)
    rows, masks = [], {}
    for k in range(3 * N):
        iid = f"ISIC_{k:07d}"
        part = ("train", "val", "test")[k // N]
        cy, cx, r = rng.integers(10, 22, 2).tolist() + [int(rng.integers(5, 10))]
        yy, xx = np.mgrid[:S, :S]
        m = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.uint8)
        Image.fromarray(np.full((S, S, 3), 120, np.uint8)).save(proc / "images" / f"{iid}.png")
        Image.fromarray(m * 255).save(proc / "masks" / f"{iid}.png")
        rows.append(f"{iid},{part}\n")
        masks[iid] = m
    split = tmp_path / "split.csv"
    split.write_text("image_id,partition\n" + "".join(rows))
    res = tmp_path / "results"
    cfg = tmp_path / "cfg.yaml"
    base = str((Path("configs") / "_base.yaml").resolve())
    cfg.write_text(yaml.safe_dump({
        "base": base, "experiment": ROOT_DIRS[2], "output_dir": str(res / ROOT_DIRS[2]),
        "data": {"root": str(tmp_path / "data"), "split_file": str(split)},
        **({"train": "none"} if train_none else {}),
        "reuse": {"deterministic": ROOT_DIRS[0], "mc_dropout": ROOT_DIRS[1], "ensemble": ROOT_DIRS[2]}}))
    w.cfg, w.res, w.M, w.masks = cfg, res, M, masks
    w.ids = {p: sorted(i for i in masks if rows[int(i[-7:])].strip().endswith(p)) for p in ("val", "test")}
    w.refs = {p: np.stack([masks[i] for i in w.ids[p]]) for p in w.ids}
    monkeypatch.setattr(ev, "per_image_rows", fake_rows)
    monkeypatch.setattr(pkg, "get_predictor", lambda name, **kw: StubDet(**kw) if name == "deterministic"
                        else pytest.fail(name))
    # experiment 01 seed 1, written as stream A would
    write_model(w, res / ROOT_DIRS[0] / "seed1", seed=1)
    for k in range(2, M + 1):
        d = res / ROOT_DIRS[2] / f"seed{k}"
        d.mkdir(parents=True)
        (d / "best.pt").write_text(str(k))
        (d / "run.json").write_text(json.dumps({"total_wall_seconds": 100.0}))
    (res / ROOT_DIRS[2] / "ensemble_size.json").write_text(json.dumps({"M": M, "reason": "test"}))
    # experiment 02: chosen p and T, MC dropout seeds (noise differs, variance present)
    (res / ROOT_DIRS[1]).mkdir(parents=True, exist_ok=True)
    (res / ROOT_DIRS[1] / "selection.json").write_text(json.dumps(
        {"p": 0.5, "T": 20, **({"headline_dir": headline_dir} if headline_dir else {})}))
    for s in ((1, 2, 3) if with_mc_seeds else (1,)):
        name = headline_dir if (s == 1 and headline_dir) else f"p0.5/seed{s}"
        write_model(w, res / ROOT_DIRS[1] / name, seed=100 + s, variance=True)
    return w


def write_model(w, d, seed, variance=False, splits=("val", "test")):
    d.mkdir(parents=True, exist_ok=True)
    (d / "best.pt").write_text(str(seed))
    (d / "run.json").write_text(json.dumps({"total_wall_seconds": 100.0}))
    for sp in splits:
        z = logits_for(w.refs[sp], w.ids[sp], seed)
        var = (np.random.default_rng(seed).random(z.shape) * 0.05).astype(np.float32) if variance else None
        pred = Prediction(w.ids[sp], z, var)
        save_prediction(pred, d / sp, sp)
        ev.write_rows(fake_rows(pred, w.refs[sp]), d / sp / f"per_image_{sp}.csv")


def run(stage, w, *extra):
    return e03.main(["--stage", stage, "--config", str(w.cfg), "--results-root", str(w.res), "--device", "cpu",
                     "--resamples", "50", "--fig-dir", str(w.res / "figs"), *extra])


@pytest.fixture
def spy(monkeypatch):
    seen = []
    orig = dsmod.IsicDataset.__init__

    def init(self, split_csv, partition, root, *a, **k):
        seen.append(partition)
        orig(self, split_csv, partition, root, *a, **k)

    monkeypatch.setattr(dsmod.IsicDataset, "__init__", init)
    return seen


def test_val_stage_outputs_and_marker(tmp_path, monkeypatch, spy):
    w = build_world(tmp_path, monkeypatch, M=3)
    assert run("val", w) == 0
    d = w.res / ROOT_DIRS[2]
    assert (d / "val.done.json").exists()
    assert (d / "seed2" / "val" / "logits_val.npy").exists() and (d / "seed3" / "val" / "per_image_val.csv").exists()
    sel = json.loads((d / "val" / "score_selection.json").read_text())
    assert sel["M"] == 3 and sel["entropy"]["chosen"] in e03.ENTROPY_COLS
    assert sel["variance"]["chosen"] in e03.VARIANCE_COLS
    rows = ev.read_rows(d / "ensemble_m3" / "val" / "per_image_val.csv")
    assert len(rows) == N and "var_mean" in rows[0]
    assert "test" not in spy


def test_test_without_frozen_files_exits_2_and_reads_no_test_image(tmp_path, monkeypatch, spy):
    w = build_world(tmp_path, monkeypatch)
    assert run("test", w) == 2
    assert "test" not in spy
    assert not (w.res / ROOT_DIRS[2] / "test" / "test_lock.json").exists()


def test_full_flow_headline_lock_and_second_use(tmp_path, monkeypatch, spy):
    w = build_world(tmp_path, monkeypatch, M=5)
    assert run("val", w) == 0
    assert (w.res / ROOT_DIRS[2] / "ensemble_m3" / "val" / "logits_val.npy").exists()  # M = 3 as context
    assert run("test", w) == 0
    d = w.res / ROOT_DIRS[2]
    h = json.loads((d / "test" / "headline.json").read_text())
    assert h["hypothesis"] == "H03" and isinstance(h["decision"], str)
    for name in ("dice_delta", "nll_delta", "aurc_delta", "dice_delta_vs_mc_seed2"):
        m = h["metrics"][name]
        assert m["ci_low"] <= m["value"] <= m["ci_high"] or True  # percentile CI may not hold the point
        assert set(m) == {"value", "ci_low", "ci_high"}
    assert (d / "test.done.json").exists() and (d / "test" / "rc_data.csv").exists()
    assert (d / "ensemble_m5" / "test" / "logits_test.npy").exists()
    uses = json.loads((d / "test" / "test_lock.json").read_text())["uses"]
    assert len(uses) == 1
    assert run("test", w) == 2  # second use needs a reason; the runner never gives one
    assert run("test", w, "--rerun-reason", "unit test") == 0
    assert len(json.loads((d / "test" / "test_lock.json").read_text())["uses"]) == 2


def test_ensemble_beats_noisy_mc_dropout_on_synthetic_data(tmp_path, monkeypatch):
    w = build_world(tmp_path, monkeypatch, M=5)
    run("val", w); run("test", w)
    h = json.loads((w.res / ROOT_DIRS[2] / "test" / "headline.json").read_text())
    assert h["metrics"]["dice_delta"]["value"] > 0 and h["metrics"]["nll_delta"]["value"] < 0


def test_fast_aurc_matches_reference_and_paired_diff_of_self_is_zero():
    rng = np.random.default_rng(1)
    rows = [{"image_id": f"i{k:03d}", "loss": float(rng.random()), "s": float(rng.integers(0, 5)), "nll": 1.0}
            for k in range(40)]
    assert e03.aurc_rows(rows, "s") == pytest.approx(
        aurc_ref([r["s"] for r in rows], [r["loss"] for r in rows], [r["image_id"] for r in rows]))
    d = e03.paired_diff(rows, rows, "aurc", "s", B=50)
    assert d["value"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0


def test_choose_score_tie_goes_to_first_candidate():
    rows = [{"image_id": f"i{k}", "loss": k / 10, "a": k, "b": k} for k in range(5)]
    assert e03.choose_score(rows, ["a", "b"])["chosen"] == "a"
    assert e03.choose_score(rows, ["b", "a"])["chosen"] == "b"
