import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_evaluate import make_run, run_eval  # noqa: E402

from uncertainty_seg.runstatus import read_status  # noqa: E402
from analysis._common import plot_risk_coverage, write_table  # noqa: E402
from analysis.boundary_maps import pick_indices, plot_boundary_maps  # noqa: E402

a01 = importlib.import_module("analysis.01_baseline_confidence")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_run_twice_byte_identical_and_from_csv_matches(tmp_path):
    run = make_run(tmp_path, n_val=6, n_test=8)
    assert run_eval(run, "val") == 0 and run_eval(run, "test") == 0
    out1, out2, out3 = tmp_path / "o1", tmp_path / "o2", tmp_path / "o3"
    data = tmp_path / "data.csv"
    args = ["--run", str(run), "--data-out", str(data), "--resamples", "200"]
    assert a01.main(args + ["--out", str(out1)]) == 0
    assert a01.main(args + ["--out", str(out2)]) == 0
    for f in ("01-metrics-table.csv", "01-metrics-table.md"):
        assert sha(out1 / f) == sha(out2 / f)
    for f in ("01-risk-coverage-clean-test.pdf", "01-risk-coverage-clean-test.png", "01-boundary-maps.png"):
        assert (out1 / f).is_file()
    assert (run / "01-figures.done.json").is_file()     # marker and status live in the run dir, not in analysis/
    assert not (out1 / "01-figures.done.json").exists()
    assert read_status(run / "figures")["state"] == "done"
    assert len(data.read_text().splitlines()) == 9
    assert a01.main(["--from-csv", str(data), "--out", str(out3), "--resamples", "200"]) == 0
    assert sha(out3 / "01-metrics-table.csv") == sha(out1 / "01-metrics-table.csv")
    assert not (out3 / "01-boundary-maps.png").exists()


def test_write_table_rounding_and_plots(tmp_path):
    rows = [{"quantity": "a", "value": 1 / 3, "ci_low": None}, {"quantity": "b", "value": 2, "ci_low": 0.5}]
    write_table(rows, tmp_path / "t")
    assert (tmp_path / "t.csv").read_text() == "quantity,value,ci_low\na,0.333333,\nb,2,0.500000\n"
    assert (tmp_path / "t.md").read_text().startswith("| quantity | value | ci_low |\n|---|---|---|\n| a | 0.333333 |")
    c = np.linspace(0.1, 1, 10)
    plot_risk_coverage({"x": (c, c / 2)}, {"x": 0.25}, tmp_path / "f")
    assert (tmp_path / "f.pdf").is_file() and (tmp_path / "f.png").is_file()


def test_boundary_maps_picks_and_files(tmp_path):
    dice = np.array([0.5, 0.9, 0.1, 0.7, 0.3])
    assert pick_indices(dice, ("best", "median", "worst")) == [1, 0, 2]
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5, 32, 32)).astype(np.float32)
    refs = (rng.random((5, 32, 32)) > 0.5).astype(np.uint8)
    plot_boundary_maps(z, rng.random((5, 32, 32)).astype(np.float32), refs, list("abcde"), dice, tmp_path / "b")
    assert (tmp_path / "b.png").is_file() and (tmp_path / "b.pdf").is_file()


def test_figures_stage_keeps_training_status_and_clears_stale_marker(tmp_path):
    from uncertainty_seg.runstatus import write_status
    run = make_run(tmp_path, n_val=6, n_test=6)
    assert run_eval(run, "val") == 0 and run_eval(run, "test") == 0
    write_status(run, state="done", exit_code=0, stage="training")
    before = read_status(run)
    out = tmp_path / "o"
    assert a01.main(["--run", str(run), "--data-out", str(tmp_path / "d.csv"), "--out", str(out),
                     "--resamples", "50"]) == 0
    assert read_status(run) == before and read_status(run / "figures")["state"] == "done"
    (run / "val" / "score_selection.json").write_text('{"chosen": "nope"}')
    try:
        a01.main(["--run", str(run), "--data-out", str(tmp_path / "d.csv"), "--out", str(out), "--resamples", "50"])
    except Exception:
        pass
    assert not (run / "01-figures.done.json").exists() and read_status(run / "figures")["state"] == "failed"
