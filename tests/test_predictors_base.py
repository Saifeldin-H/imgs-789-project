import numpy as np
import pytest

from uncertainty_seg.evaluate import read_rows, write_done_marker, write_rows
from uncertainty_seg.predictors import REGISTRY, get_predictor
from uncertainty_seg.predictors.base import Prediction, load_prediction, logit_of_mean, save_prediction


def _pred(var=True):
    rng = np.random.default_rng(0)
    return Prediction(["b", "a"], rng.normal(size=(2, 8, 8)).astype(np.float32),
                      rng.random((2, 8, 8)).astype(np.float32) * 0.2 if var else None)


def test_save_load_round_trip(tmp_path):
    p = _pred()
    save_prediction(p, tmp_path / "val", "val")
    q = load_prediction(tmp_path / "val", "val")
    assert q.ids == ["b", "a"] and q.logits.dtype == np.float32
    assert np.array_equal(q.logits, p.logits)
    assert q.variance.dtype == np.float16
    assert np.allclose(q.variance, p.variance, atol=1e-3)
    assert (tmp_path / "val" / "ids_val.txt").read_text() == "b\na\n"


def test_no_variance_and_stale_file_removed(tmp_path):
    save_prediction(_pred(), tmp_path, "val")
    save_prediction(_pred(var=False), tmp_path, "val")
    assert not (tmp_path / "var_val.npy").exists()
    assert load_prediction(tmp_path, "val").variance is None


def test_shape_checks():
    with pytest.raises(ValueError):
        Prediction(["a"], np.zeros((2, 4, 4), np.float32))
    with pytest.raises(ValueError):
        Prediction(["a"], np.zeros((1, 4, 4), np.float32), np.zeros((1, 4, 5), np.float32))


def test_logit_of_mean_clips_and_float32():
    out = logit_of_mean(np.array([0.0, 1.0, 0.5]))
    assert out.dtype == np.float32
    assert np.isfinite(out).all() and out[2] == 0.0
    assert out[0] == pytest.approx(-np.log((1 - 1e-7) / 1e-7), rel=1e-5)


def test_registry_lazy_and_errors():
    assert set(REGISTRY) == {"deterministic", "mc_dropout", "ensemble"}
    with pytest.raises(KeyError):
        get_predictor("nope")
    with pytest.raises(ModuleNotFoundError):  # module of stream B not on this branch
        get_predictor("mc_dropout")
    with pytest.raises(NotImplementedError):
        get_predictor("deterministic")


def test_rows_round_trip(tmp_path):
    rows = [{"image_id": "ISIC_1", "dice": 0.1 + 0.2, "n": 3}, {"image_id": "ISIC_2", "dice": 1.0, "n": 4}]
    write_rows(rows, tmp_path / "r.csv")
    assert read_rows(tmp_path / "r.csv") == rows
    assert read_rows(tmp_path / "r.csv")[0]["dice"] == 0.1 + 0.2


def test_done_marker_atomic(tmp_path):
    out = write_done_marker(tmp_path / "x", "val", {"sha": "abc"})
    assert out.name == "val.done.json" and '"sha": "abc"' in out.read_text()
    assert [p.name for p in out.parent.iterdir()] == ["val.done.json"]
