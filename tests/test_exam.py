"""Gate B exam program: judging rules and the one-shot guards (no holdout data is read here)."""
import json

import numpy as np
import pytest

from moneymachine.ml import exam
from moneymachine.ml.validation import HoldoutViolation


def test_newey_west_t_matches_plain_t_without_autocorrelation_and_shrinks_with_it():
    rng = np.random.default_rng(1)
    x = 0.1 + rng.normal(size=4000)
    plain = x.mean() / x.std(ddof=1) * np.sqrt(len(x))
    assert exam.newey_west_t(x, lag=0) == pytest.approx(plain, rel=1e-3)
    ar = np.convolve(rng.normal(size=4005), np.ones(6) / 6, mode="valid") + 0.05   # positively autocorrelated
    plain_ar = ar.mean() / ar.std(ddof=1) * np.sqrt(len(ar))
    assert exam.newey_west_t(ar, lag=5) < 0.6 * plain_ar


def _res(ic, t, sharpes, dds=(0.1, 0.1, 0.1)):
    arms = dict(zip(exam.DEV_SHARPE, ({"sharpe": s, "max_dd": d} for s, d in zip(sharpes, dds))))
    return {"ic_production": {"mean": ic, "nw_t": t}, "arms": arms}


def test_verdict_follows_the_registration():
    assert exam.money_bar("ML_v2") == pytest.approx(0.725) and exam.money_bar("B1b_concentrated") == 1.04
    v = exam.verdict(_res(0.049, 9.0, (3, 3, 3)))
    assert not v["primary_pass"] and v["outcome"].startswith("stop")          # IC below 0.05 stops the line
    v = exam.verdict(_res(0.08, 2.4, (3, 3, 3)))
    assert not v["primary_pass"]                                               # t below 2.5 too
    v = exam.verdict(_res(0.08, 3.0, (0.5, 0.5, 1.05)))
    assert v["primary_pass"] and v["money"]["B1b_concentrated"]["pass"] and not v["money"]["ML_v2"]["pass"]
    assert v["outcome"].startswith("B1b becomes a candidate")
    v = exam.verdict(_res(0.08, 3.0, (2, 2, 2), dds=(0.1, 0.1, 0.21)))
    assert not v["money"]["B1b_concentrated"]["pass"] and v["outcome"].startswith("model still predicts")


def test_take_refuses_a_changed_registration_and_a_second_exam(tmp_path, monkeypatch):
    reg = tmp_path / "reg.md"
    reg.write_text("rules")
    monkeypatch.setattr(exam, "PREREG", reg)
    monkeypatch.setattr(exam, "OUT", tmp_path / "exam")
    monkeypatch.setattr(exam, "EXAM_LOG", tmp_path / "exam_log.jsonl")
    with pytest.raises(RuntimeError, match="registration document changed"):
        exam.take()
    monkeypatch.setattr(exam, "PREREG_SHA256", exam._sha256(reg))
    (tmp_path / "exam").mkdir()
    (tmp_path / "exam" / "result.json").write_text("{}")
    with pytest.raises(HoldoutViolation, match="already taken"):
        exam.take()
    (tmp_path / "exam" / "result.json").unlink()
    (tmp_path / "exam_log.jsonl").write_text(json.dumps({"config_hash": "other", "note": "", "at": ""}) + "\n")
    with pytest.raises(HoldoutViolation, match="another config"):
        exam.take()


def test_seeded_kronos_refuses_a_partial_cache(tmp_path, monkeypatch):
    import pandas as pd

    from moneymachine.ml import kronos_signal

    monkeypatch.setattr(kronos_signal, "OUT", tmp_path)
    (tmp_path / "signal_x_1D_c256_p1_s5.parquet").write_bytes(b"partial")
    days = pd.Index([1_760_000_000_000])
    with pytest.raises(ValueError, match="empty cache"):
        kronos_signal.compute(pd.DataFrame(index=days), days, tag="x", seed=1)
