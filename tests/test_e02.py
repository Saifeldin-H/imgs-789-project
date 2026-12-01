import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

import uncertainty_seg.data.dataset as dataset_mod
from uncertainty_seg.config import load_config
from uncertainty_seg.evaluate import read_rows, write_rows
from uncertainty_seg.evaluation.overlap import dice as dice_fn
from uncertainty_seg.evaluation.selective import aurc
from uncertainty_seg.experiments import e02
from uncertainty_seg.predictors.base import Prediction
from uncertainty_seg.uncertainty.entropy import pixel_entropy

sys.path.insert(0, str(Path(__file__).parent))
from test_train_dropout import synthetic  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _script():
    spec = importlib.util.spec_from_file_location("exp02_script", REPO / "scripts" / "exp02.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- selection rules

def test_rate_selection_picks_lowest_nll_on_a_synthetic_table():
    assert e02.select_rate({0.1: 0.31, 0.3: 0.25, 0.5: 0.28}) == 0.3
    assert e02.select_rate({0.1: 0.31, 0.3: 0.20, 0.5: 0.2000001}) == 0.3
    assert e02.select_rate({0.5: 0.2, 0.1: 0.2, 0.3: 0.2}) == 0.1  # a tie goes to the smaller rate


def test_passes_selection_picks_smallest_t_within_one_percent_of_t50():
    nll = {1: 0.40, 2: 0.33, 5: 0.2100, 10: 0.2025, 20: 0.2015, 30: 0.2005, 50: 0.2000}
    assert e02.select_passes(nll) == 20  # 10 is 1.25 % off, 20 is 0.75 % off
    nll[10] = 0.2019  # 0.95 % off
    assert e02.select_passes(nll) == 10
    assert e02.select_passes({1: 0.2, 50: 0.2}) == 1  # T = 1 already matches
    assert e02.select_passes({1: 0.9, 50: 0.2}) == 50  # only the reference itself


def test_fallback_rule_gap():
    assert e02.fallback_needed(0.800, 0.811)  # gap 0.011
    assert not e02.fallback_needed(0.800, 0.809)  # gap 0.009
    assert not e02.fallback_needed(0.82, 0.81)  # MC ahead


# ---------------------------------------------------------------- stubs for the experiment flow

class StubPredictor:
    """Logits from the reference mask plus noise that depends on the image and the run."""

    def __init__(self, run, cfg, T):
        self.run, self.T = Path(run), T
        self.salt = zlib.crc32(str(run.name + run.parent.name).encode())

    def predict(self, loader, device):
        ids, logits, var = [], [], []
        for _x, y, bid in loader:
            for yi, iid in zip(y, bid):
                rng = np.random.default_rng(zlib.crc32(iid.encode()) + self.salt)
                z = (2 * yi[0].numpy() - 1) * 1.5 + rng.normal(0, 2.0, yi[0].shape)
                ids.append(iid); logits.append(z.astype(np.float32))
                var.append(rng.random(z.shape).astype(np.float32) * 0.1)
        return Prediction(ids, np.stack(logits), np.stack(var), {"T": self.T})

    def prefix_nll(self, loader, refs, grid, device):
        p = float(self.run.parent.name[1:])
        base = {0.1: 0.30, 0.3: 0.25, 0.5: 0.28}[p]
        return {int(t): base * (1 + 0.2 / t) for t in grid}


def _stub_rows(pred, refs, band_px=5):
    rows = []
    for i, iid in enumerate(pred.ids):
        h = pixel_entropy(pred.logits[i])
        d = dice_fn(pred.logits[i] > 0, refs[i] > 0)
        p = expit_np(pred.logits[i])
        nll = float(-np.mean(np.where(refs[i] > 0, np.log(p), np.log1p(-p))))
        v = pred.variance[i]
        rows.append({"image_id": iid, "dice": float(d), "loss": float(1 - d), "nll": nll,
                     "score_mean": float(h.mean()), "score_fg": float(h[pred.logits[i] > 0].mean() if (pred.logits[i] > 0).any() else h.mean()),
                     "score_band": float(h.mean()), "score_p95": float(np.percentile(h, 95)),
                     "var_mean": float(v.mean()), "var_fg": float(v.mean()), "var_band": float(v.mean()),
                     "var_p95": float(np.percentile(v, 95))})
    return rows


def expit_np(z):
    return np.clip(1 / (1 + np.exp(-z.astype(np.float64))), 1e-7, 1 - 1e-7)


def _stub_select(rows, candidates):
    a = {c: aurc([r[c] for r in rows], [r["loss"] for r in rows], [r["image_id"] for r in rows]) for c in candidates}
    return {"chosen": min(candidates, key=lambda c: a[c]), "aurc": a}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    syn = load_config(synthetic(tmp_path, n=40))
    cfg_path = tmp_path / "cfg02.yaml"
    base = REPO / "configs" / "02-mc-dropout-vs-baseline.yaml"
    import yaml
    c = yaml.safe_load(base.read_text())
    c["base"] = str(REPO / "configs" / "_base.yaml")
    c["data"] = syn["data"]
    c["output_dir"] = str(tmp_path / "res02")
    c["statistics"] = {"bootstrap_resamples": 200}
    cfg_path.write_text(yaml.safe_dump(c))
    cfg = load_config(cfg_path)
    monkeypatch.setattr(e02, "make_predictor", lambda run, cfg_, T: StubPredictor(Path(run), cfg_, T))
    monkeypatch.setattr(e02, "per_image_rows", _stub_rows)
    monkeypatch.setattr(e02, "select_score", _stub_select)
    root, base_run = tmp_path / "res02", tmp_path / "res01" / "seed1"
    return cfg, cfg_path, root, base_run


def _make_run(run, p, seed, dice):
    run.mkdir(parents=True, exist_ok=True)
    (run / "best.pt").write_bytes(b"x")
    (run / "run.json").write_text(json.dumps({"dropout_p": p, "seed": seed, "best_val_dice": dice}))


def _make_baseline(base_run, cfg, dice=0.80):
    _make_run(base_run, None, 1, dice)
    (base_run / "val").mkdir()
    (base_run / "val" / "score_selection.json").write_text(json.dumps({"chosen": "score_mean"}))
    split, pdir = e02._split_paths(cfg)
    ds = e02.open_split(split, "test", pdir, guard=type("G", (), {"acquired": True})())
    refs = e02.reference_masks(ds)
    pred = StubPredictor(base_run, cfg, 1).predict(e02.make_loader(ds), "cpu")
    write_rows(_stub_rows(pred, refs), base_run / "test" / "per_image_test.csv")


def _cli(script, cfg_path, root, base_run, stage, *extra):
    return script.main([stage, "--config", str(cfg_path), "--root", str(root), "--baseline", str(base_run),
                        "--device", "cpu", *extra])


# ---------------------------------------------------------------- CLI behaviour

def test_test_without_selection_exits_2_and_reads_no_test_image(env, monkeypatch):
    cfg, cfg_path, root, base_run = env
    reads = []
    orig = dataset_mod.IsicDataset.load

    def spy(self, i):
        reads.append(self.ids[i])
        return orig(self, i)

    monkeypatch.setattr(dataset_mod.IsicDataset, "load", spy)
    _make_baseline(base_run, cfg)
    reads.clear()  # the baseline fixture reads test images on purpose (stand-in for 01 outputs)
    assert _cli(_script(), cfg_path, root, base_run, "test") == 2
    assert reads == []
    from uncertainty_seg.runstatus import read_status
    st = read_status(root / "_status" / "test")
    assert st["state"] == "failed" and st["exit_code"] == 2 and "frozen file missing" in st["error"]
    assert not (root / "test" / "test_lock.json").exists()
    assert not (root / "test.done.json").exists()


def test_full_flow_writes_markers_and_uses_test_once(env, monkeypatch):
    cfg, cfg_path, root, base_run = env
    script = _script()
    _make_baseline(base_run, cfg, dice=0.80)
    for p in (0.1, 0.3, 0.5):
        _make_run(e02.rate_dir(root, p), p, 1, 0.79)
    reads = []
    orig = dataset_mod.IsicDataset.load
    monkeypatch.setattr(dataset_mod.IsicDataset, "load", lambda self, i: (reads.append(self.ids[i]), orig(self, i))[1])

    assert _cli(script, cfg_path, root, base_run, "select-rate") == 0
    sel = json.loads((root / "selection.json").read_text())
    assert sel["dropout_p"] == 0.3 and set(sel["rate_nll"]) == {"0.1", "0.3", "0.5"}
    assert _cli(script, cfg_path, root, base_run, "select-passes") == 0
    sel = json.loads((root / "selection.json").read_text())
    assert sel["T"] == 20 and sel["dropout_p"] == 0.3
    assert _cli(script, cfg_path, root, base_run, "fallback") == 0
    assert json.loads((root / "fallback.json").read_text())["needed"] is False  # gap 0.01 exactly is not > 0.01
    assert _cli(script, cfg_path, root, base_run, "train-fallback") == 0  # no-op when not needed
    for seed in (2, 3):
        _make_run(e02.rate_dir(root, 0.3, seed), 0.3, seed, 0.79)
    assert _cli(script, cfg_path, root, base_run, "val") == 0
    assert (root / "val" / "score_selection.json").is_file()
    assert sel["p"] == 0.3 and sel["T"] == 20
    assert json.loads((root / "selection.json").read_text())["headline_dir"] == "p0.3/seed1"
    for sd in (2, 3):
        assert (e02.rate_dir(root, 0.3, sd) / "val" / "per_image_val.csv").is_file()
    test_ids = set(dataset_mod.read_split(cfg["data"]["split_file"], "test"))
    assert not (set(reads) & test_ids)  # no test image before the test stage

    assert _cli(script, cfg_path, root, base_run, "test") == 0
    for f in ("headline.json", "selective_test.json", "rc_curve_test.csv", "test_lock.json"):
        assert (root / "test" / f).is_file()
    head = json.loads((root / "test" / "headline.json").read_text())
    assert head["hypothesis"] == "H02" and isinstance(head["decision"], str)
    m = head["metrics"]["delta_aurc_entropy"]
    assert m["ci_low"] <= m["value"] <= m["ci_high"]
    st = json.loads((root / "test" / "selective_test.json").read_text())
    assert set(st["seed_spread"]) == {"1", "2", "3"} and st["p"] == 0.3 and st["T"] == 20
    for s in (1, 2, 3):
        assert (e02.rate_dir(root, 0.3, s) / "test" / "per_image_test.csv").is_file()
    assert len(read_rows(e02.rate_dir(root, 0.3) / "test" / "per_image_test.csv")) == len(test_ids)
    from uncertainty_seg.runstatus import read_status
    assert read_status(root / "_status" / "val")["state"] == "done"
    for stage in ("select-rate", "select-passes", "fallback", "train-fallback", "val", "test"):
        done = json.loads((root / f"{stage}.done.json").read_text())
        assert {"time", "git_sha", "inputs_sha256"} <= set(done)
    # the test set is used once: a second call exits 2 without a rerun reason
    assert "no lr fallback run used" in " ".join(head["cuts"])
    assert (root / "test.done.json").is_file()
    assert _cli(script, cfg_path, root, base_run, "test") == 2
    assert not (root / "test.done.json").exists()  # a failed rerun leaves no stale marker
    assert len(json.loads((root / "test" / "test_lock.json").read_text())["uses"]) == 1
    (e02.rate_dir(root, 0.3, 3) / "best.pt").unlink()  # seed 3 missing: headline still written
    assert _cli(script, cfg_path, root, base_run, "test", "--rerun-reason", "unit test") == 0
    assert len(json.loads((root / "test" / "test_lock.json").read_text())["uses"]) == 2
    head2 = json.loads((root / "test" / "headline.json").read_text())
    assert head2["metrics"]["seed_3"]["status"] == "not run" and "seed 3 not run" in head2["cuts"]
    assert set(json.loads((root / "test" / "selective_test.json").read_text())["seed_spread"]) == {"1", "2"}

    # figures: analysis._common bodies belong to stream A, so use fakes
    import importlib
    mod = importlib.import_module("analysis.02_mc_dropout")
    seen = {}
    monkeypatch.setattr(mod, "plot_risk_coverage", lambda curves, aurc_, stem: seen.update(curves=curves, aurc=aurc_, stem=stem))
    monkeypatch.setattr(mod, "write_table", lambda rows, stem: seen.setdefault("tables", []).append((rows, stem)))
    assert _cli(script, cfg_path, root, base_run, "figures", "--out-figures", str(root / "fig")) == 0
    assert (root / "figures.done.json").is_file()
    assert Path(seen["stem"]).name == "02-risk-coverage" and "Random (expected)" in seen["curves"]
    assert [Path(s).name for _, s in seen["tables"]] == ["02-table", "02-seed-spread"]


def test_fallback_stage_true_at_gap_0011_false_at_0009(env):
    cfg, cfg_path, root, base_run = env
    script = _script()
    for dice, expect in ((0.789, True), (0.791, False)):
        _make_run(base_run, None, 1, 0.800)
        _make_run(e02.rate_dir(root, 0.3), 0.3, 1, dice)
        (root).mkdir(exist_ok=True)
        (root / "selection.json").write_text(json.dumps({"dropout_p": 0.3, "T": 20}))
        assert _cli(script, cfg_path, root, base_run, "fallback") == 0
        fb = json.loads((root / "fallback.json").read_text())
        assert fb["needed"] is expect
        (root / "selection.json").write_text(json.dumps(
            {"dropout_p": 0.3, "T": 20, "lr": {"chosen": "fallback" if expect else "default"}}))
        assert e02.headline_dir(root, 0.3).name == ("seed1_lr1e-5" if expect else "seed1")


def test_fallback_choice_by_val_dice_and_seeds_use_chosen_lr(env, monkeypatch):
    cfg, cfg_path, root, base_run = env
    script = _script()
    calls = []

    def fake_train(argv):
        a = dict(zip(argv[::2], argv[1::2]))
        out = Path(a["--out"])
        calls.append((out.name, a.get("--lr")))
        _make_run(out, float(a["--dropout-p"]), int(a["--seed"]), fb_dice if out.name.endswith("lr1e-5") else 0.78)
        return 0

    from uncertainty_seg import train as train_mod
    monkeypatch.setattr(train_mod, "main", fake_train)
    for fb_dice, chosen, lr_seeds in ((0.80, "fallback", "1e-05"), (0.77, "default", None)):
        calls.clear()
        import shutil
        shutil.rmtree(root, ignore_errors=True)
        _make_run(base_run, None, 1, 0.80)
        _make_run(e02.rate_dir(root, 0.3), 0.3, 1, 0.78)  # gap 0.02: fallback needed
        (root / "selection.json").write_text(json.dumps({"dropout_p": 0.3, "T": 20}))
        assert _cli(script, cfg_path, root, base_run, "fallback") == 0
        assert _cli(script, cfg_path, root, base_run, "train-seeds") == 2  # lr not chosen yet
        assert _cli(script, cfg_path, root, base_run, "train-fallback") == 0
        lr = json.loads((root / "selection.json").read_text())["lr"]
        assert lr["chosen"] == chosen and lr["val_dice_default"] == 0.78 and lr["val_dice_fallback"] == fb_dice
        want = "p0.3/seed1_lr1e-5" if chosen == "fallback" else "p0.3/seed1"
        assert json.loads((root / "selection.json").read_text())["headline_dir"] == want
        assert root / want == e02.headline_dir(root, 0.3)
        assert e02.headline_dir(root, 0.3).name == ("seed1_lr1e-5" if chosen == "fallback" else "seed1")
        sel_now = json.loads((root / "selection.json").read_text())
        assert sel_now["headline_dir"] == ("p0.3/seed1_lr1e-5" if chosen == "fallback" else "p0.3/seed1")
        assert sel_now["lr_value"] == (1e-5 if chosen == "fallback" else 1e-4)
        assert isinstance(sel_now["lr_value"], float)
        assert _cli(script, cfg_path, root, base_run, "train-seeds") == 0
        seed_calls = [c for c in calls if c[0] in ("seed2", "seed3")]
        assert len(seed_calls) == 2
        assert all((float(c[1]) == 1e-5) if chosen == "fallback" else (float(c[1]) == 1e-4) for c in seed_calls)


def test_cuts_say_fallback_only_when_it_was_chosen():
    chosen = e02.cuts_list(0.3, 20, {"lr": {"chosen": "fallback"}}, [])
    default = e02.cuts_list(0.3, 20, {"lr": {"chosen": "default"}}, [2])
    assert "lr 1e-5 fallback run used" in chosen
    assert "lr 1e-5 fallback run used" not in default and "seed 2 not run" in default
