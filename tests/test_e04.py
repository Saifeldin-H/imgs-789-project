"""Tests of experiment 04 (temperature scaling) and experiment 05 (inference cost)."""
import json
import time

import numpy as np
import pytest

import uncertainty_seg.predictors as pkg
from uncertainty_seg.experiments import e03, e04, e05
from uncertainty_seg.experiments import e03 as e03mod

from test_e03 import ROOT_DIRS, build_world, run as run03, spy  # noqa: F401


def run(mod, stage, w, *extra):
    return mod.main(["--stage", stage, "--config", str(w.cfg),
                     "--results-root", str(w.res), "--device", "cpu", "--resamples", "50",
                     "--fig-dir", str(w.res / "figs"), *extra])


def prepare(tmp_path, monkeypatch, M=3):
    w = build_world(tmp_path, monkeypatch, M=M)
    assert run03("val", w) == 0 and run03("test", w) == 0
    return w


def test_fit_writes_files_for_stream_d_and_marker(tmp_path, monkeypatch):
    w = prepare(tmp_path, monkeypatch)
    assert run(e04, "fit", w) == 0
    d = w.res / ROOT_DIRS[0].replace("01-baseline-confidence", "04-temperature-scaling")
    tau = json.loads((d / "tau.json").read_text())
    assert set(tau) == {"deterministic", "mc_dropout", "ensemble"} and all(isinstance(v, float) for v in tau.values())
    sel = json.loads((d / "val" / "score_selection.json").read_text())
    assert set(sel) == set(tau) and all(isinstance(v, str) for v in sel.values())
    assert (d / "fit.done.json").exists()
    models = json.loads((d / "tau_models.json").read_text())
    assert set(models["tau"]) >= {"baseline_seed1", "baseline_seed3", "mc_dropout_seed2", "ensemble"}
    for k in models["tau"]:  # temperature scaling never raises val NLL
        assert models["val_nll_after"][k] <= models["val_nll_before"][k] + 1e-9


def test_test_without_frozen_files_exits_2_and_reads_no_test_image(tmp_path, monkeypatch, spy):  # noqa: F811
    w = prepare(tmp_path, monkeypatch)
    spy.clear()
    assert run(e04, "test", w) == 2
    assert "test" not in spy
    assert not (w.res / "04-temperature-scaling" / "test" / "test_lock.json").exists()


def test_test_stage_headline_masks_and_lock(tmp_path, monkeypatch):
    w = prepare(tmp_path, monkeypatch)
    assert run(e04, "fit", w) == 0 and run(e04, "test", w) == 0
    d = w.res / "04-temperature-scaling"
    h = json.loads((d / "test" / "headline.json").read_text())
    assert h["hypothesis"] == "H04" and isinstance(h["decision"], str)
    summ = json.loads((d / "test" / "summary_test.json").read_text())["results"]
    for r in summ.values():
        assert r["masks_equal"] is True
        for k in ("nll_image", "brier_image", "ece_image", "nll_box", "brier_box", "ece_box"):
            assert f"{k}_before" in r and f"{k}_after" in r
        assert r["nll_image_after"] <= r["nll_image_before"] + 1e-9
    assert (d / "test.done.json").exists()
    assert run(e04, "test", w) == 2  # second use without a reason


def test_figures_stage_writes_reliability_png(tmp_path, monkeypatch):
    common = e03.load_analysis("_common")

    monkeypatch.setattr(common, "write_table", lambda rows, stem: None)
    monkeypatch.setattr(common, "plot_risk_coverage", lambda curves, aurc, stem: None)
    w = prepare(tmp_path, monkeypatch)
    run(e04, "fit", w); run(e04, "test", w)
    assert run(e04, "figures", w) == 0
    assert (w.res / "figs" / "04-reliability.png").exists()
    assert run03("figures", w) == 0
    assert (w.res / "04-temperature-scaling" / "figures.done.json").exists()


def test_calib_stats_box_is_smaller_than_image_and_perfect_model_has_low_nll():
    refs = np.zeros((2, 32, 32), np.uint8)
    refs[:, 10:20, 10:20] = 1
    logits = ((2 * refs.astype(np.float32) - 1) * 8.0)
    s = e04.calib_stats(logits, refs)
    assert s["nll_image"] < 1e-3 and s["ece_image"] < 1e-3
    s2 = e04.calib_stats(logits * 0.1, refs, tau=0.1)
    assert s2["nll_image"] == pytest.approx(s["nll_image"], rel=1e-4)


# ---- status.json (owner rule 5.2): running -> done and running -> failed

def _spy_status(monkeypatch):
    states = []
    real = e03mod.write_status

    def spy_write(run_dir, **fields):
        states.append(fields.get("state"))
        real(run_dir, **fields)

    monkeypatch.setattr(e03mod, "write_status", spy_write)
    return states


def test_status_running_to_done(tmp_path, monkeypatch):
    w = build_world(tmp_path, monkeypatch)
    states = _spy_status(monkeypatch)
    assert run03("val", w) == 0
    assert states[0] == "running" and states[-1] == "done" and len(states) >= 4
    st = json.loads((w.res / ROOT_DIRS[2] / "val" / "status.json").read_text())
    for k in ("command", "git_sha", "host", "pid", "start_time", "state", "exit_code", "last_update", "last_step"):
        assert k in st
    assert st["state"] == "done" and st["exit_code"] == 0


def test_status_running_to_failed_with_error_text(tmp_path, monkeypatch):
    w = build_world(tmp_path, monkeypatch)
    (w.res / ROOT_DIRS[2] / "seed2" / "best.pt").write_text("not a number")  # the stub predictor fails
    states = _spy_status(monkeypatch)
    assert run03("val", w) == 1
    assert states[0] == "running" and states[-1] == "failed"
    st = json.loads((w.res / ROOT_DIRS[2] / "val" / "status.json").read_text())
    assert st["state"] == "failed" and st["exit_code"] == 1 and "ValueError" in st["error"]
    assert not (w.res / ROOT_DIRS[2] / "val.done.json").exists()


def test_status_for_locked_test_stage_records_exit_2(tmp_path, monkeypatch):
    w = build_world(tmp_path, monkeypatch)
    assert run03("test", w) == 2
    st = json.loads((w.res / ROOT_DIRS[2] / "test" / "status.json").read_text())
    assert st["state"] == "failed" and st["exit_code"] == 2


def test_results_root_comes_from_env(tmp_path, monkeypatch):
    w = build_world(tmp_path, monkeypatch)
    monkeypatch.setenv("RESULTS_ROOT", str(w.res))
    assert e03.main(["--stage", "val", "--config", str(w.cfg), "--device", "cpu"]) == 0
    assert (w.res / ROOT_DIRS[2] / "val.done.json").exists()


# ---- experiment 05

class _Sleeper:
    def __init__(self, passes):
        self.passes = passes

    def predict(self, loader, device):
        for _ in loader:
            time.sleep(0.002 * self.passes)


def test_time_stage_writes_cost_and_headline(tmp_path, monkeypatch):
    w = prepare(tmp_path, monkeypatch, M=5)
    real = pkg.get_predictor

    def fake(name, **kw):
        if name == "mc_dropout":
            return _Sleeper(kw["T"])
        if name == "ensemble":
            return _Sleeper(len(kw["ckpts"]))
        return _Sleeper(1) if name == "deterministic" and "model" not in kw and kw.get("ckpt") and \
            str(kw["ckpt"]).endswith("seed1/best.pt") else real(name, **kw)

    monkeypatch.setattr(pkg, "get_predictor", fake)
    assert run(e05, "time", w, "--timing-batches", "3") == 0
    d = w.res / "05-inference-cost"
    cost = json.loads((d / "cost.json").read_text())["methods"]
    assert set(cost) == {"baseline", "mc_dropout", "ensemble_m3", "ensemble_m5"}
    assert cost["mc_dropout"]["passes"] == 20 and cost["ensemble_m5"]["passes"] == 5
    for m in cost.values():
        assert m["batch1"]["median_ms_per_image"] > 0 and m["batch16"]["median_ms_per_image"] > 0
        assert m["train_hours"] > 0 and m["ckpt_mb"] > 0
    h = json.loads((d / "test" / "headline.json").read_text())
    assert h["hypothesis"] == "H05" and h["decision"].startswith(("supported", "refuted"))
    assert (d / "time.done.json").exists()


def test_verdict_refuted_when_ratio_off_by_more_than_2():
    def m(passes, ms, hours):
        return {"passes": passes, "train_hours": hours,
                "batch1": {"median_ms_per_image": ms}, "batch16": {"median_ms_per_image": ms}}
    ok = {"methods": {"baseline": m(1, 1, 1), "mc_dropout": m(20, 25, 1), "ensemble_m5": m(5, 6, 5)}}
    assert e05.verdict(ok)[0] == "supported"
    bad = {"methods": {"baseline": m(1, 1, 1), "mc_dropout": m(20, 5, 1), "ensemble_m5": m(5, 6, 5)}}
    assert e05.verdict(bad)[0].startswith("refuted") and "mc_dropout" in e05.verdict(bad)[0]
