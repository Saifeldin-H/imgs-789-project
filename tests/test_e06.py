import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from uncertainty_seg.config import load_config
from uncertainty_seg.data.dataset import IMAGENET_MEAN, IMAGENET_STD, IsicDataset
from uncertainty_seg.evaluation import selective
from uncertainty_seg.experiments import e06
from uncertainty_seg.guard import TestGuard, TestSetLocked, open_split
from uncertainty_seg.predictors.base import Prediction, save_prediction

ROOT = Path(__file__).resolve().parent.parent
N_VAL, N_TEST = 8, 8


def _load_script():
    spec = importlib.util.spec_from_file_location("exp06_script", ROOT / "scripts" / "exp06.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entropy(z):
    p = 1 / (1 + np.exp(-z.astype(np.float64)))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def fake_rows(pred, refs, band_px=5):
    """Stand-in for stream A's per_image_rows (its body is not in this branch)."""
    rows = []
    for i, iid in enumerate(pred.ids):
        m = pred.logits[i] > 0
        r = refs[i] > 0
        inter = float((m & r).sum())
        denom = float(m.sum() + r.sum())
        dice = 1.0 if denom == 0 else 2 * inter / denom
        rows.append({"image_id": iid, "dice": dice, "loss": 1 - dice,
                     "score_mean": float(_entropy(pred.logits[i]).mean())})
    return rows


class FakePredictor:
    """Logits come from the image brightness, so a corruption changes them."""

    def predict(self, loader, device):
        ids, out = [], []
        for x, _m, i in loader:
            out.append((6.0 * (x.mean(dim=1) * 0.226 + 0.45 - 0.5)).numpy())
            ids += list(i)
        return Prediction(ids=ids, logits=np.concatenate(out).astype(np.float32))


def fake_factory(name, **kw):
    return FakePredictor()


def _clean_logits(ds):
    imgs = np.stack([ds.load(i)[0] for i in range(len(ds))]).astype(np.float32) / 255.0
    x = (imgs - IMAGENET_MEAN) / IMAGENET_STD
    return (6.0 * (x.mean(axis=-1) * 0.226 + 0.45 - 0.5)).astype(np.float32)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(e06, "per_image_rows", fake_rows)
    root = tmp_path / "data"
    pdir = root / "processed" / "isic2018_256"
    (pdir / "images").mkdir(parents=True)
    (pdir / "masks").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for part, pre, n in (("val", "v", N_VAL), ("test", "t", N_TEST)):
        for k in range(n):
            iid = f"{pre}{k}"
            img = np.full((24, 24, 3), 200, np.uint8)
            m = np.zeros((24, 24), np.uint8)
            m[6:16, 6:16] = 255
            img[m > 0] = 60 + 10 * k
            img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(pdir / "images" / f"{iid}.png")
            Image.fromarray(m).save(pdir / "masks" / f"{iid}.png")
            rows.append(f"{iid},{part}\n")
    split = tmp_path / "split.csv"
    split.write_text("image_id,partition\n" + "".join(rows))
    res = tmp_path / "results"
    monkeypatch.setenv("RESULTS_ROOT", str(res))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "base": str(ROOT / "configs" / "06-corruption-robustness.yaml"),
        "data": {"root": str(root), "split_file": str(split)},
        "statistics": {"bootstrap_resamples": 30}}))
    cfg = load_config(cfg_path)
    # frozen runs of experiments 01-04
    dirs = {"deterministic": res / "01-baseline-confidence/seed1",
            "mc_dropout": res / "02-mc-dropout-vs-baseline/p0.5/seed1",
            "ensemble": res / "03-ensemble-vs-mc-dropout/ensemble_m3"}
    fz = tmp_path / "fixture_frozen.json"
    fz.write_text("{}")
    fixture_guard = TestGuard([fz], tmp_path / "fixture_lock.json")  # own lock, not the stage lock
    fixture_guard.acquire(None, {})
    ds = {p: open_split(split, p, processed_dir_of(root), fixture_guard if p == "test" else None)
          for p in ("val", "test")}
    for k, (m, d) in enumerate(dirs.items()):
        (d / "best.pt").parent.mkdir(parents=True, exist_ok=True)
        (d / "best.pt").write_bytes(b"x")
        for part in ("val", "test"):
            z = _clean_logits(ds[part]) * (1.0 + 0.3 * k) + 0.2 * k
            save_prediction(Prediction(ids=list(ds[part].ids), logits=z.astype(np.float32)), d / part, part)
    (res / "02-mc-dropout-vs-baseline").mkdir(parents=True, exist_ok=True)
    (res / "02-mc-dropout-vs-baseline/selection.json").write_text(json.dumps({"p": 0.5, "T": 20}))
    (res / "03-ensemble-vs-mc-dropout/seed2").mkdir(parents=True)
    (res / "03-ensemble-vs-mc-dropout/seed2/best.pt").write_bytes(b"x")
    (res / "03-ensemble-vs-mc-dropout/seed3").mkdir()
    (res / "03-ensemble-vs-mc-dropout/seed3/best.pt").write_bytes(b"x")
    (res / "03-ensemble-vs-mc-dropout/ensemble_size.json").write_text(json.dumps({"M": 3}))
    t = res / "04-temperature-scaling"
    (t / "val").mkdir(parents=True)
    (t / "val/score_selection.json").write_text(json.dumps(
        {m: "score_mean" for m in ("deterministic", "mc_dropout", "ensemble")}))
    return {"cfg": cfg, "cfg_path": cfg_path, "res": res, "tau": t / "tau.json", "root": root, "split": split}


def processed_dir_of(root):
    return Path(root) / "processed" / "isic2018_256"


def write_tau(env, tau=2.0):
    env["tau"].write_text(json.dumps({"deterministic": tau, "mc_dropout": {"tau": tau}, "ensemble": tau}))


def spy_test_reads(monkeypatch, res):
    calls = []
    orig = IsicDataset.load

    def load(self, i):
        if self.ids[i].startswith("t"):
            calls.append((self.ids[i], (res / "06-corruption-robustness/test/test_lock.json").exists()))
        return orig(self, i)

    monkeypatch.setattr(IsicDataset, "load", load)
    return calls


def test_apply_tau_keeps_masks_and_scales():
    z = np.array([[-3.0, 0.0, 2.0]], np.float32)
    out = e06.apply_tau(z, 2.0)
    assert np.array_equal(out > 0, z > 0) and out[0, 2] == 1.0
    with pytest.raises(ValueError):
        e06.apply_tau(z, 0.0)


def test_fast_aurc_equals_selective_aurc():
    rng = np.random.default_rng(0)
    ids = [f"i{k}" for k in range(40)]
    score = np.round(rng.uniform(0, 1, 40), 1)  # many ties
    loss = rng.uniform(0, 1, 40)
    rank = np.empty(40, dtype=np.int64)
    rank[np.argsort(np.asarray(ids), kind="stable")] = np.arange(40)
    tab = {"score": score, "loss": loss, "id_rank": rank}
    assert e06.aurc_of(tab) == pytest.approx(selective.aurc(score, loss, ids))


def test_threshold_transfer_on_synthetic_shift():
    rng = np.random.default_rng(1)
    val = rng.uniform(0, 1, 500)
    ids = [f"i{k}" for k in range(500)]
    thr = e06.threshold_at_coverage(val, ids, 80)
    assert e06.fixed_threshold_stats(val, np.zeros(500), thr)["coverage"] == 0.8
    same = e06.fixed_threshold_stats(rng.uniform(0, 1, 5000), np.zeros(5000), thr)
    assert same["coverage"] == pytest.approx(0.8, abs=0.03)
    shifted = e06.fixed_threshold_stats(rng.uniform(0, 1, 5000) + 0.3, np.zeros(5000), thr)
    expected = 0.8 - 0.3  # uniform(0.3, 1.3): P(score <= thr) = thr - 0.3
    assert shifted["coverage"] == pytest.approx(thr - 0.3, abs=0.03) and shifted["coverage"] < 0.55
    assert expected == pytest.approx(0.5, abs=0.05)
    assert np.isnan(e06.fixed_threshold_stats(np.array([5.0]), np.array([1.0]), 0.0)["risk"])


def test_thresholds_stage_uses_val_only_and_writes_marker(env, monkeypatch):
    write_tau(env)
    calls = spy_test_reads(monkeypatch, env["res"])
    out = e06.run_thresholds(env["cfg"])
    assert calls == []
    j = json.loads((env["res"] / "06-corruption-robustness/thresholds.json").read_text())
    assert set(j["methods"]) == {"deterministic", "mc_dropout", "ensemble"} and j["coverage_percent"] == 80
    for m in j["methods"].values():
        assert m["val_coverage"] >= 0.8 and m["n"] == N_VAL and m["score"] == "score_mean"
    marker = json.loads((env["res"] / "06-corruption-robustness/thresholds.done.json").read_text())
    assert "time" in marker and "git_sha" in marker and marker["inputs_sha256"]
    assert out["methods"]["deterministic"]["tau"] == 2.0


def test_test_without_tau_exits_2_and_reads_no_test_image(env, monkeypatch, capsys):
    calls = spy_test_reads(monkeypatch, env["res"])
    code = _load_script().main(["test", "--config", str(env["cfg_path"]), "--device", "cpu"])
    assert code == 2 and calls == []
    assert not (env["res"] / "06-corruption-robustness/test/test_lock.json").exists()
    assert "REFUSED" in capsys.readouterr().err


def test_test_without_thresholds_exits_2(env, monkeypatch):
    write_tau(env)
    calls = spy_test_reads(monkeypatch, env["res"])
    assert _load_script().main(["test", "--config", str(env["cfg_path"]), "--device", "cpu"]) == 2
    assert calls == []


def test_full_test_stage_lock_outputs_and_rerun(env, monkeypatch):
    write_tau(env)
    e06.run_thresholds(env["cfg"])
    calls = spy_test_reads(monkeypatch, env["res"])
    head = e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    assert calls and all(lock_exists for _, lock_exists in calls)  # lock written before the first test read
    out = env["res"] / "06-corruption-robustness"
    assert (out / "test.done.json").exists()
    names = ["clean"] + [f"{t}_s{s}" for t in env["cfg"]["run"]["types"] for s in range(1, 6)]
    assert len(names) == 21
    for n in names:
        with (out / "test" / f"per_image_{n}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3 * N_TEST and {r["method"] for r in rows} == {"deterministic", "mc_dropout", "ensemble"}
        assert {"accepted", "image_id", "loss"} <= set(rows[0])
    assert head["hypothesis"] == "H06" and head["decision"].startswith("H06 ")
    assert "gap_change_gaussian_noise_s5" in head["metrics"]
    for v in head["metrics"].values():
        assert set(v) == {"value", "ci_low", "ci_high"}
    s = json.loads((out / "test/summary.json").read_text())
    c = s["conditions"]["gaussian_noise_s5"]["deterministic"]
    assert 0 <= c["coverage"] <= 1 and "aurc" in c
    lock = json.loads((out / "test/test_lock.json").read_text())
    assert len(lock["uses"]) == 1
    with pytest.raises(TestSetLocked):
        e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    e06.run_test(env["cfg"], rerun_reason="check", device="cpu", predictor_factory=fake_factory)
    assert len(json.loads((out / "test/test_lock.json").read_text())["uses"]) == 2


def test_figures_stage_marker_and_identical_rerun(env):
    write_tau(env)
    e06.run_thresholds(env["cfg"])
    e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    fig = env["res"].parent / "figs"
    script = _load_script()
    args = ["figures", "--config", str(env["cfg_path"]), "--fig-dir", str(fig)]
    assert script.main(args) == 0
    assert (env["res"] / "06-corruption-robustness/figures.done.json").exists()
    for f in ("06-aurc-vs-severity.png", "06-aurc-vs-severity.pdf", "06-aurc-table.csv", "06-aurc-table.md"):
        assert (fig / f).stat().st_size > 0
    before = {f: (fig / f).read_bytes() for f in ("06-aurc-table.csv", "06-aurc-table.md")}
    assert script.main(args) == 0
    assert before == {f: (fig / f).read_bytes() for f in before}


def test_h06_decision_rule():
    cfg = {"run": {"types": ["a", "b", "c", "d"], "h06_severity": 5}}

    def m(lows):
        return {f"gap_change_{t}_s5": {"value": 0, "ci_low": lo, "ci_high": 1} for t, lo in zip("abcd", lows)}

    assert e06.h06_decision(m([0.1, 0.1, -0.1, -0.1]), cfg).startswith("H06 not refuted")
    assert e06.h06_decision(m([0.1, -0.1, -0.1, -0.1]), cfg).startswith("H06 refuted")
    assert torch is not None


def _status(res):
    return json.loads((res / "06-corruption-robustness/status.json").read_text())


def test_status_running_to_done_with_progress(env, monkeypatch):
    write_tau(env)
    seen = []
    orig = e06.write_status

    def spy(run_dir, **kw):
        out = orig(run_dir, **kw)
        seen.append((out.get("state"), out.get("stage")))
        return out

    monkeypatch.setattr(e06, "write_status", spy)
    e06.run_thresholds(env["cfg"])
    assert seen[0] == ("running", "thresholds") and seen[-1][0] == "done"
    e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    stages = {s for st, s in seen if st == "running" and s and s.startswith("test:")}
    assert len(stages) == 21
    st = _status(env["res"])
    assert st["state"] == "done" and st["exit_code"] == 0 and st["stage"] == "test"
    assert {"command", "git_sha", "host", "pid", "start_time", "last_update"} <= set(st)


def test_status_running_to_failed_with_error_text(env):
    # no tau.json: the stage is refused
    with pytest.raises(TestSetLocked):
        e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    st = _status(env["res"])
    assert st["state"] == "failed" and st["exit_code"] == 2 and "frozen file missing" in st["error"]
    write_tau(env)
    (env["res"] / "01-baseline-confidence/seed1/val/logits_val.npy").unlink()
    with pytest.raises(FileNotFoundError):
        e06.run_thresholds(env["cfg"])
    st = _status(env["res"])
    assert st["state"] == "failed" and st["exit_code"] == 1 and "logits_val" in st["error"]


def test_mc_run_dir_comes_from_headline_dir(env):
    res = env["res"]
    sel = res / "02-mc-dropout-vs-baseline/selection.json"
    paths = e06.Paths(env["cfg"])
    assert paths.method_dir("mc_dropout") == res / "02-mc-dropout-vs-baseline/p0.5/seed1"  # fallback
    old = res / "02-mc-dropout-vs-baseline/p0.5/seed1"
    new = res / "02-mc-dropout-vs-baseline/p0.5/seed1_lr1e-5"
    old.rename(new)
    sel.write_text(json.dumps({"p": 0.5, "T": 20, "headline_dir": "p0.5/seed1_lr1e-5"}))
    assert paths.method_dir("mc_dropout") == new
    write_tau(env)
    out = e06.run_thresholds(env["cfg"])  # reads val logits from the lr-fallback dir
    assert "mc_dropout" in out["methods"]
    e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)


def test_precheck_failure_writes_no_lock(env, monkeypatch):
    write_tau(env)
    e06.run_thresholds(env["cfg"])
    lock = env["res"] / "06-corruption-robustness/test/test_lock.json"
    (env["res"] / "03-ensemble-vs-mc-dropout/ensemble_m3/test/ids_test.txt").unlink()
    with pytest.raises(FileNotFoundError):
        e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    assert not lock.exists()
    # thresholds.json without a method entry
    thr = env["res"] / "06-corruption-robustness/thresholds.json"
    j = json.loads(thr.read_text())
    del j["methods"]["ensemble"]
    thr.write_text(json.dumps(j))
    with pytest.raises(ValueError):
        e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    assert not lock.exists()


def test_failed_rerun_leaves_no_marker(env):
    write_tau(env)
    e06.run_thresholds(env["cfg"])
    marker = env["res"] / "06-corruption-robustness/thresholds.done.json"
    assert marker.exists()
    (env["res"] / "01-baseline-confidence/seed1/val/logits_val.npy").unlink()
    with pytest.raises(FileNotFoundError):
        e06.run_thresholds(env["cfg"])
    assert not marker.exists()
    # figures: no summary yet is a failure too
    e06.run_test  # noqa: B018
    fig_marker = env["res"] / "06-corruption-robustness/figures.done.json"
    fig_marker.parent.mkdir(parents=True, exist_ok=True)
    fig_marker.write_text("{}")
    with pytest.raises(Exception):
        e06.run_figures(env["cfg"], fig_dir=env["res"].parent / "f")
    assert not fig_marker.exists()


def test_failed_test_run_after_guard_leaves_no_marker(env):
    write_tau(env)
    e06.run_thresholds(env["cfg"])
    e06.run_test(env["cfg"], device="cpu", predictor_factory=fake_factory)
    marker = env["res"] / "06-corruption-robustness/test.done.json"
    assert marker.exists()

    def boom(name, **kw):
        raise RuntimeError("boom")

    class Bad:
        def predict(self, loader, device):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        e06.run_test(env["cfg"], rerun_reason="again", device="cpu", predictor_factory=lambda n, **k: Bad())
    assert not marker.exists()


def test_val_ids_checked_for_every_method(env):
    write_tau(env)
    d = env["res"] / "03-ensemble-vs-mc-dropout/ensemble_m3/val/ids_val.txt"
    ids = d.read_text().split()
    d.write_text("\n".join(reversed(ids)) + "\n")
    with pytest.raises(ValueError, match="ensemble"):
        e06.run_thresholds(env["cfg"])


def test_paths_do_not_depend_on_cwd(env, tmp_path, monkeypatch):
    write_tau(env)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert e06.resolve("configs/_base.yaml").is_file()
    assert e06.resolve("configs/06-corruption-robustness.yaml").is_file()
    # the stage loads the 01-03 configs by repo-relative path although the CWD is elsewhere
    assert _load_script().main(["thresholds", "--config", str(env["cfg_path"])]) == 0
    e06._model_cfgs(e06.Paths(env["cfg"]))
