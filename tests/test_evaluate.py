import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from uncertainty_seg import evaluate as ev
from uncertainty_seg.config import load_config
from uncertainty_seg.data import dataset as ds_mod
from uncertainty_seg.evaluate import (SCORE_COLS, paired_delta, per_image_rows, pixel_stats, rc_table, read_rows,
                                      select_score, selective_report, summary, write_rows)
from uncertainty_seg.models.unet import build_unet
from uncertainty_seg.predictors import get_predictor
from uncertainty_seg.predictors.base import Prediction
from uncertainty_seg.uncertainty.image_scores import map_scores

REPO = Path(__file__).resolve().parents[1]


def make_run(tmp_path, n_val=6, n_test=6, size=64, resamples=200):
    """Synthetic run folder: tiny random model on CPU, 64 px synthetic images. No pretrained download."""
    root = tmp_path / "data"
    pdir = root / "processed" / "isic2018_256"
    (pdir / "images").mkdir(parents=True)
    (pdir / "masks").mkdir()
    rng = np.random.default_rng(0)
    lines = []
    for part, n in (("val", n_val), ("test", n_test)):
        for k in range(n):
            iid = f"ISIC_{part}{k:03d}"
            yy, xx = np.mgrid[:size, :size]
            c = rng.integers(20, 44, 2)
            m = (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= int(rng.integers(8, 16)) ** 2
            img = np.clip(np.where(m[..., None], 90, 200) + rng.normal(0, 8, (size, size, 3)), 0, 255)
            Image.fromarray(img.astype(np.uint8)).save(pdir / "images" / f"{iid}.png")
            Image.fromarray(m.astype(np.uint8) * 255).save(pdir / "masks" / f"{iid}.png")
            lines.append(f"{iid},{part}\n")
    split = tmp_path / "split.csv"
    split.write_text("image_id,partition\n" + "".join(lines))
    cfg = load_config(REPO / "configs" / "01-baseline-confidence.yaml")
    cfg["data"].update(root=str(root), split_file=str(split))
    cfg["model"].update(encoder="resnet18", encoder_weights=None)
    cfg["train"].update(device="cpu", batch_size=4)
    cfg["statistics"]["bootstrap_resamples"] = resamples
    run = tmp_path / "run"
    run.mkdir()
    torch.manual_seed(0)
    model = build_unet(cfg, encoder_weights=None)
    torch.save({"state_dict": model.state_dict()}, run / "best.pt")
    (run / "config_resolved.yaml").write_text(yaml.safe_dump(cfg))
    return run


class Spy:
    """Record every read of an image and the lock state at the first read."""

    def __init__(self, monkeypatch, run):
        self.calls = []
        self.lock_at_first_call = None
        orig = ds_mod.IsicDataset.load
        spy = self

        def load(ds, i):
            if not spy.calls:
                spy.lock_at_first_call = (run / "test" / "test_lock.json").exists()
            spy.calls.append(ds.ids[i])
            return orig(ds, i)

        monkeypatch.setattr(ds_mod.IsicDataset, "load", load)


def run_eval(run, split, *extra):
    return ev.main(["--run", str(run), "--split", split, "--device", "cpu", "--num-workers", "0", *extra])


# ---- (a) val outputs
def test_val_outputs(tmp_path):
    run = make_run(tmp_path)
    assert run_eval(run, "val") == 0
    v = run / "val"
    for f in ("logits_val.npy", "ids_val.txt", "per_image_val.csv", "score_selection.json", "val.done.json"):
        assert (v / f).is_file()
    rows = read_rows(v / "per_image_val.csv")
    assert len(rows) == 6
    assert list(rows[0])[:12] == ["image_id", "dice", "iou", "hd95", "loss", "failure", "pred_empty", "ref_empty",
                                 "score_mean", "score_fg", "score_band", "score_p95"]
    assert {"nll", "brier"} <= set(rows[0])
    sel = json.loads((v / "score_selection.json").read_text())
    assert sel["chosen"] in SCORE_COLS and set(sel["aurc"]) == set(SCORE_COLS)
    assert np.load(v / "logits_val.npy").dtype == np.float32


# ---- (b)-(e) guard
def test_test_without_selection_exits_2_and_reads_no_image(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    spy = Spy(monkeypatch, run)
    assert run_eval(run, "test") == 2
    assert spy.calls == [] and not (run / "test" / "test_lock.json").exists()
    assert not (run / "test" / "logits_test.npy").exists()


def test_guard_sequence(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    assert run_eval(run, "val") == 0
    spy = Spy(monkeypatch, run)
    assert run_eval(run, "test") == 0
    assert spy.lock_at_first_call is True and len(spy.calls) > 0     # (c) lock written before the first read
    lock = json.loads((run / "test" / "test_lock.json").read_text())
    assert len(lock["uses"]) == 1 and lock["uses"][0]["info"]["chosen_score"] in SCORE_COLS
    for f in ("rc_curve_test.csv", "selective_test.json", "summary_test.json", "headline.json",
              "eval_timing.json", "per_image_test.csv", "test.done.json"):
        assert (run / "test" / f).is_file()
    n = len(spy.calls)
    assert run_eval(run, "test") == 2                                  # (d)
    assert len(spy.calls) == n
    assert run_eval(run, "test", "--rerun-reason", "x") == 0           # (e)
    lock = json.loads((run / "test" / "test_lock.json").read_text())
    assert len(lock["uses"]) == 2 and lock["uses"][1]["rerun_reason"] == "x"
    head = json.loads((run / "test" / "headline.json").read_text())
    assert head["hypothesis"] == "H01" and "decision" in head and "delta_aurc_random_minus_entropy" in head["metrics"]


def test_script_exit_code_2(tmp_path):
    run = make_run(tmp_path)
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate.py"), "--run", str(run), "--split", "test",
                        "--device", "cpu"], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2


# ---- decision strings and statistics
def _rows(n=120, seed=0, kind="loss"):
    rng = np.random.default_rng(seed)
    loss = rng.random(n)
    score = {"loss": loss, "neg": -loss, "indep": rng.random(n)}[kind]
    return [{"image_id": f"i{k:04d}", "loss": float(loss[k]), "dice": float(1 - loss[k]),
             "iou": float(1 - loss[k]) / (2 - float(1 - loss[k])), "score_x": float(score[k])} for k in range(n)]


def test_decisions():
    d = lambda kind: selective_report(_rows(seed=4, kind=kind), "score_x", 42, 300)["decision"]
    assert d("loss").startswith("supported")
    assert d("indep").startswith("refuted") and "includes 0" in d("indep")
    assert d("neg").startswith("refuted") and "worse than random" in d("neg")


def test_random_expected_is_mean_loss_at_each_k():
    rows = _rows()
    rc = rc_table(rows, "score_x")
    mean = np.mean([r["loss"] for r in rows])
    assert all(r["risk_random_expected"] == pytest.approx(mean) for r in rc)
    assert [r["k"] for r in rc][:2] == [1, 2] and rc[-1]["coverage"] == 1.0
    assert rc[-1]["risk_baseline"] == pytest.approx(mean)


def test_selective_report_fields():
    rep = selective_report(_rows(kind="loss"), "score_x", 42, 200)
    assert rep["aurc_score"] == pytest.approx(rep["aurc_oracle"])
    assert rep["gap_closed"] == pytest.approx(1.0)
    assert rep["accepted_bad_masks_80"]["k"] == 96 and rep["spearman_score_vs_loss"] == pytest.approx(1.0)
    assert rep["delta"]["ci_low"] > 0


def test_select_score_lowest_aurc_and_tie_order():
    rows = _rows(kind="loss")
    for r in rows:
        r.update(score_mean=-r["loss"], score_fg=r["loss"], score_band=r["loss"], score_p95=r["loss"])
    s = select_score(rows, SCORE_COLS)
    assert s["chosen"] == "score_fg"       # lowest AURC; fg, p95 and band tie, order b, d, c
    for r in rows:
        r["score_fg"] = -r["loss"]
        r["score_mean"] = r["loss"]
    assert select_score(rows, SCORE_COLS)["chosen"] == "score_mean"   # a before the rest on a tie
    for r in rows:
        r["score_mean"] = -r["loss"]
    assert select_score(rows, SCORE_COLS)["chosen"] == "score_p95"    # d before c


def test_paired_delta_self_is_zero():
    rows = _rows(kind="indep")
    for stat in ("mean", "aurc", "risk80"):
        d = paired_delta(rows, "score_x" if stat != "mean" else "dice", rows,
                         "score_x" if stat != "mean" else "dice", stat, 42, 200)
        assert d["value"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0
    shuffled = rows[::-1]
    assert paired_delta(rows, "dice", shuffled, "dice", "mean", 42, 100)["value"] == 0   # matched on image_id
    with pytest.raises(ValueError):
        paired_delta(rows, "dice", rows[:-1], "dice", "mean", 42, 10)


def test_paired_delta_groups_and_shift():
    a = _rows(n=40)
    b = [dict(r, dice=r["dice"] - 0.1) for r in a]
    d = paired_delta(a, "dice", b, "dice", "mean", 1, 200, groups=[r["image_id"] for r in a])
    assert d["value"] == pytest.approx(0.1) and d["ci_low"] == pytest.approx(0.1) and d["ci_high"] == pytest.approx(0.1)


def test_summary_keys():
    s = summary([dict(r, hd95=3.0, failure=0) for r in _rows(30)], 42, 100)
    assert {"dice", "iou", "hd95", "failure_rate"} <= set(s) and s["hd95"]["value"] == 3.0


def test_map_scores_known_map():
    m = np.zeros((20, 20))
    m[8:12, 8:12] = 1.0
    pred = np.zeros((20, 20), bool)
    pred[8:12, 8:12] = True
    s = map_scores(m, pred, band_px=1, prefix="var")
    assert s["var_mean"] == pytest.approx(16 / 400) and s["var_fg"] == 1.0
    assert 0 < s["var_band"] < 1 and s["var_p95"] == pytest.approx(np.percentile(m, 95))
    empty = map_scores(m, np.zeros((20, 20), bool))
    assert empty["var_fg"] == empty["var_band"] == empty["var_mean"]


def test_per_image_rows_perfect_and_variance():
    z = np.full((2, 16, 16), -8.0, np.float32)
    z[0, 4:10, 4:10] = 8.0
    ref = np.zeros((2, 16, 16), np.uint8)
    ref[0, 4:10, 4:10] = 1
    rows = per_image_rows(Prediction(["a", "b"], z, np.full(z.shape, 0.01, np.float32)), ref, band_px=2)
    assert rows[0]["dice"] == 1.0 and rows[0]["loss"] == 0.0 and rows[0]["failure"] == 0
    assert rows[1]["ref_empty"] == 1 and rows[1]["pred_empty"] == 1 and rows[1]["dice"] == 1.0
    assert rows[0]["var_mean"] == pytest.approx(0.01)
    ps = pixel_stats(Prediction(["a", "b"], z), ref)
    assert ps["image"]["nll"] < 1e-3 and ps["box"]["n_pixels"] > 0 and ps["pixel_error_auroc"] is None


def test_write_read_rows_round_trip(tmp_path):
    rows = [{"image_id": "a", "x": 0.1 + 0.2, "k": 3}]
    write_rows(rows, tmp_path / "r.csv")
    assert read_rows(tmp_path / "r.csv") == rows


# ---- predictor
def test_deterministic_predictor_matches_model_and_registry(tmp_path):
    run = make_run(tmp_path)
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text())
    p = get_predictor("deterministic", ckpt=run / "best.pt", cfg=cfg)
    ds = ds_mod.IsicDataset(cfg["data"]["split_file"], "val", ds_mod.processed_dir(cfg["data"]["root"]))
    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    pred = p.predict(loader, "cpu")
    assert pred.ids == ds.ids and pred.logits.shape == (6, 64, 64) and pred.logits.dtype == np.float32
    x, _, _ = ds[0]
    with torch.no_grad():
        ref = p.model.eval()(x[None])[0, 0].numpy()
    assert np.allclose(pred.logits[0], ref, atol=1e-4)
    assert pred.variance is None
    with pytest.raises(ValueError):
        get_predictor("deterministic")


# ---- review items: float coverage points, band at the image edge
def test_float_coverage_points_become_integer_percent():
    from uncertainty_seg.evaluate import coverage_percent
    assert [coverage_percent(c) for c in (0.8, 0.9, 80, 90)] == [80, 90, 80, 90]
    rep = selective_report(_rows(), "score_x", 42, 50, coverage_points=(0.8, 0.9))
    assert rep["risk_at_80"]["score"] > 0 and rep["accepted_bad_masks_90"]["k"] == 108
    assert rep == selective_report(_rows(), "score_x", 42, 50, coverage_points=(80, 90))


def test_band_ignores_image_edge():
    from uncertainty_seg.uncertainty.image_scores import band_mask
    P = np.zeros((256, 256), bool)
    P[60:256, 60:200] = True
    assert band_mask(P)[251:256, 70:190].sum() == 0
    assert band_mask(P)[55:65, 70:190].sum() > 0   # the real border still counts


# ---- durable status and results root
def test_status_done_failed_and_results_root(tmp_path, monkeypatch):
    from uncertainty_seg.runstatus import read_status
    run = make_run(tmp_path)
    assert run_eval(run, "val") == 0
    s = read_status(run / "val")
    assert s["state"] == "done" and s["exit_code"] == 0 and s["stage"] == "metrics"
    assert run_eval(run, "test", "--rerun-reason", "x") == 0 and run_eval(run, "test") == 2
    s = read_status(run / "test")
    assert s["state"] == "failed" and s["exit_code"] == 2
    with pytest.raises(FileNotFoundError):                              # exception path: failed, then re-raise
        run_eval(tmp_path / "missing", "val")
    assert read_status(tmp_path / "missing" / "val")["state"] == "failed"
    assert "FileNotFoundError" in read_status(tmp_path / "missing" / "val")["error"]
    # --results-root and RESULTS_ROOT map a `results/...` path
    assert ev.resolve_run("results/01/seed1", tmp_path) == tmp_path / "01" / "seed1"
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "env"))
    assert ev.resolve_run("results/01/seed1") == tmp_path / "env" / "01" / "seed1"
    assert ev.resolve_run(run) == run
    monkeypatch.delenv("RESULTS_ROOT")
    assert ev.resolve_run("results/01/seed1") == Path("results/01/seed1")


# ---- review round (PR 17): fixed behaviour
def test_status_resets_process_facts_on_new_stage_run(tmp_path):
    from uncertainty_seg.runstatus import read_status, write_status
    write_status(tmp_path, state="running")
    s1 = read_status(tmp_path)
    s1.update(pid=11111, command="old", start_time="2000-01-01T00:00:00Z")
    (tmp_path / "status.json").write_text(json.dumps(s1))
    write_status(tmp_path, stage="inference")                      # same run: facts kept
    assert read_status(tmp_path)["pid"] == 11111
    write_status(tmp_path, state="running", stage="start")         # new stage run: facts reset
    s2 = read_status(tmp_path)
    assert s2["pid"] != 11111 and s2["command"] != "old" and s2["start_time"] != "2000-01-01T00:00:00Z"


def test_failed_prechecks_do_not_write_lock(tmp_path):
    run = make_run(tmp_path)
    assert run_eval(run, "val") == 0
    (run / "best.pt").rename(run / "best.bak")
    assert run_eval(run, "test") == 2                               # missing checkpoint
    assert not (run / "test" / "test_lock.json").exists()
    (run / "best.bak").rename(run / "best.pt")
    sel = json.loads((run / "val" / "score_selection.json").read_text())
    (run / "val" / "score_selection.json").write_text(json.dumps(dict(sel, chosen="bogus")))
    assert run_eval(run, "test") == 2                               # unknown chosen score
    (run / "val" / "score_selection.json").write_text(json.dumps(dict(sel, checkpoint_sha256="0" * 64)))
    assert run_eval(run, "test") == 2                               # checkpoint changed after the freeze
    assert not (run / "test" / "test_lock.json").exists()
    (run / "val" / "score_selection.json").write_text(json.dumps(sel))
    assert run_eval(run, "test") == 0


def test_val_refused_after_freeze_or_test_use(tmp_path):
    run = make_run(tmp_path)
    assert run_eval(run, "val") == 0
    m = (run / "val" / "score_selection.json").stat().st_mtime_ns
    assert run_eval(run, "val") == 2                                # frozen selection, no reason
    assert (run / "val" / "score_selection.json").stat().st_mtime_ns == m
    assert run_eval(run, "val", "--rerun-reason", "redo") == 0      # explicit reason allowed
    assert run_eval(run, "test") == 0
    assert run_eval(run, "val", "--rerun-reason", "redo") == 2      # never after the test lock
    assert run_eval(run, "val") == 2


def test_stale_done_marker_removed_when_stage_starts(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    assert run_eval(run, "val") == 0 and run_eval(run, "test") == 0
    assert (run / "test" / "test.done.json").exists()
    monkeypatch.setattr(ev, "selective_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        run_eval(run, "test", "--rerun-reason", "x")
    assert not (run / "test" / "test.done.json").exists()


def test_dataset_refuses_test_without_guard(tmp_path):
    from uncertainty_seg.data.dataset import IsicDataset, TestAccessDenied, processed_dir
    run = make_run(tmp_path)
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text())
    args = (cfg["data"]["split_file"],)
    root = processed_dir(cfg["data"]["root"])
    with pytest.raises(TestAccessDenied):
        IsicDataset(args[0], "test", root)
    with pytest.raises(TestAccessDenied):                            # test ids smuggled in through `ids`
        IsicDataset(args[0], "val", root, ids=["ISIC_test000"])
    with pytest.raises(TestAccessDenied):
        IsicDataset(args[0], "test", root, _test_token=object())
    assert len(IsicDataset(args[0], "val", root)) == 6
