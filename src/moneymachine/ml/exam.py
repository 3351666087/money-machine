"""Gate B: the one-shot exam on the locked holdout (2026-04-01 →), pre-registered in
research/2026-12-11_门槛B考试预先登记.md (confirmed by the user 2026-12-12, commit 7d69d48).

    python -m moneymachine.ml.exam dryrun     # the same pipeline on development days only (no exam)
    python -m moneymachine.ml.exam take       # opens the exam once; results in runs/ml/exam/

Judged (§3 of the registration): the production signal's daily rank IC (primary) and each
arm's net Sharpe / max drawdown (the 2.0 plan's stage-8 rule). Everything else is reported
only. Nothing here may be tuned after the exam is opened: the constants below are the ones
registered, and ``take`` refuses to run twice once any result has been written.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from moneymachine.ml.experiment import _rank_ic, evaluate, load_panel
from moneymachine.ml.features import to_long
from moneymachine.ml.models import zscore_by_date
from moneymachine.ml.portfolio import CostModel, PortfolioConfig, run_concentrated
from moneymachine.ml.validation import DAY, EXAM_LOG, HOLDOUT_START, HoldoutViolation, config_hash, open_exam

log = logging.getLogger(__name__)

PREREG = Path("research/2026-12-11_门槛B考试预先登记.md")
PREREG_SHA256 = "18e652cbb0573d037f7af2433ed1b325d94a0e5cf33a23cc225e81ecc6305e5e"
ARTIFACT, ARTIFACT_HASH = "v2_main", "9dbd8700e1846310"
SEED = 20261211
KRONOS = {"model": "NeoQuasar/Kronos-small", "context": 256, "pred_len": 1, "sample_count": 5, "bar": "1D"}
DEVICE = "cpu"                                  # fixed device: the seeded draw must be reproducible
EXCLUDE_FROM = 1_791_763_200_000                # 2026-10-12 00:00 UTC: seen through the forward test
IC_MIN, T_MIN, NW_LAG = 0.05, 2.5, 5
DD_MAX = 0.20
DEV_SHARPE = {"ML_v2": 1.45, "A1a_smoothed": 1.95, "B1b_concentrated": 2.08}   # v3_结果.md §1
V2_CFG = replace(PortfolioConfig(), kappa=3.0)
OUT = Path("runs/ml/exam")
# dry run: the last ~193 development days, same length as the exam (labels end before the holdout)
DRY_START, DRY_END = HOLDOUT_START - 196 * DAY, HOLDOUT_START - 3 * DAY


def money_bar(arm: str) -> float:
    return max(0.5, DEV_SHARPE[arm] / 2)


def exam_config() -> dict:
    return {"prereg_sha256": PREREG_SHA256, "artifact": ARTIFACT, "artifact_hash": ARTIFACT_HASH,
            "seed": SEED, "kronos": KRONOS, "device": DEVICE, "window": [HOLDOUT_START, EXCLUDE_FROM],
            "ic_min": IC_MIN, "t_min": T_MIN, "nw_lag": NW_LAG, "dd_max": DD_MAX, "dev_sharpe": DEV_SHARPE,
            "portfolio": asdict(V2_CFG), "costs": asdict(CostModel()),
            "arms": {"ML_v2": "optimizer", "A1a_smoothed": "ema half_life 2, gap_reset 5",
                     "B1b_concentrated": "n 8, buffer 16, nav 1000"}}


# ── statistics ───────────────────────────────────────────────────────────
def newey_west_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    """t-statistic of the mean with Newey-West (Bartlett) standard errors."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(s / n)) if s > 0 else float("nan")


# ── the signal on a window ───────────────────────────────────────────────
def _kronos_child(start: int, end: int, tag: str, exam: bool, seed: int = SEED, device: str = DEVICE) -> None:
    """Kronos in its own process: LightGBM and PyTorch each bring an OpenMP runtime and can
    deadlock in one process on macOS (kronos_signal.predict_day_isolated)."""
    payload = json.dumps({"start": start, "end": end, "tag": tag, "exam": exam, "seed": seed, "device": device})
    r = subprocess.run([sys.executable, "-m", "moneymachine.ml.exam", "_kronos"], input=payload, text=True,
                       env={**os.environ, "HF_HUB_OFFLINE": "1"})
    if r.returncode != 0:
        raise RuntimeError("Kronos child process failed")


def _kronos_run(req: dict) -> None:
    from moneymachine.ml import kronos_signal

    panel = load_panel()
    days = panel.days[(panel.days >= req["start"]) & (panel.days < req["end"])]
    kronos_signal.compute(panel.universe, days, model=KRONOS["model"], context=KRONOS["context"],
                          pred_len=KRONOS["pred_len"], sample_count=KRONOS["sample_count"], bar=KRONOS["bar"],
                          exam=req["exam"], tag=req["tag"], seed=req["seed"], device=req["device"])


def _z(s: pd.Series) -> pd.Series:
    return pd.Series(zscore_by_date(s.to_numpy(), s.index.get_level_values("t").to_numpy()), index=s.index)


def signals(panel, start: int, end: int, kronos_tag: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """(labelled rows, LightGBM-only signal, production signal) on decision days in [start, end).
    Production signal = z(z(LightGBM over the universe) + z(Kronos)) on the coins Kronos can
    score — production.model_signal, day by day."""
    from moneymachine.ml.kronos_signal import OUT as KOUT
    from moneymachine.ml.production import load_artifact

    model, meta = load_artifact(ARTIFACT)
    if meta["hash"] != ARTIFACT_HASH:
        raise RuntimeError(f"artifact hash {meta['hash']} ≠ registered {ARTIFACT_HASH}")
    df = to_long(panel, meta["horizon"], min_names=5)
    t = df.index.get_level_values("t")
    df = df[(t >= start) & (t < end)]
    lg = _z(pd.Series(model.predict(df[meta["features"]]), index=df.index))
    k = KRONOS
    cache = KOUT / f"signal_{kronos_tag}_{k['bar']}_c{k['context']}_p{k['pred_len']}_s{k['sample_count']}.parquet"
    kr = pd.read_parquet(cache).drop_duplicates(["t", "inst"]).set_index(["t", "inst"])["pred"]
    kr = kr[(kr.index.get_level_values("t") >= start) & (kr.index.get_level_values("t") < end)]
    kr = kr.reindex(df.index).dropna()                 # Kronos-scorable coins inside the universe
    prod = _z(_z(kr) + lg.reindex(kr.index).fillna(0))
    labelled = df.dropna(subset=["y_res"])
    return labelled, lg, prod


# ── evaluation ───────────────────────────────────────────────────────────
def ic_block(sig: pd.Series, df: pd.DataFrame) -> dict:
    ic = _rank_ic(sig, df["y_res"]).dropna()
    by_month = ic.groupby(pd.to_datetime(ic.index, unit="ms").to_period("M")).mean()
    return {"mean": float(ic.mean()), "nw_t": newey_west_t(ic.to_numpy()), "plain_t":
            float(ic.mean() / ic.std() * math.sqrt(len(ic))), "days": int(len(ic)),
            "first_day": int(ic.index.min()), "last_day": int(ic.index.max()),
            "by_month": {str(k): float(v) for k, v in by_month.items()}}


def quintile_spread(sig: pd.Series, df: pd.DataFrame) -> dict:
    d = pd.DataFrame({"s": sig, "y": df["y_res"]}).dropna()
    q = d.groupby(level="t")["s"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    top, bot = d["y"][q == 4].groupby(level="t").mean(), d["y"][q == 0].groupby(level="t").mean()
    spread = (top - bot).dropna()
    return {"top_bp_day": float(top.mean() * 1e4), "bottom_bp_day": float(bot.mean() * 1e4),
            "spread_bp_day": float(spread.mean() * 1e4), "spread_nw_t": newey_west_t(spread.to_numpy())}


def arms(panel, sig: pd.Series, start: int, end: int) -> dict[str, dict]:
    from moneymachine.ml.research_v3 import smooth

    costs = CostModel()
    runs = {
        "ML_v2": evaluate(panel, sig, V2_CFG, costs, start=start, end=end),
        "A1a_smoothed": evaluate(panel, smooth(sig, 2), V2_CFG, costs, start=start, end=end),
        "B1b_concentrated": evaluate(panel, sig, V2_CFG, costs, start=start, end=end,
                                     runner=partial(run_concentrated, n=8, nav=1000.0, lots=None)),
    }
    btc = np.expm1(panel.fwd_lr[1]["BTC-USDT-SWAP"])
    out = {}
    for name, (m, daily, _) in runs.items():
        b = btc.reindex(daily.index).to_numpy()
        ok = np.isfinite(b)
        beta = float(np.polyfit(b[ok], daily["net"].to_numpy()[ok], 1)[0]) if ok.sum() > 10 else float("nan")
        out[name] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                     for k, v in m.items()} | {"realised_beta": beta}
        out[name]["_daily_net"] = [float(x) for x in daily["net"]]
    return out


def verdict(res: dict) -> dict:
    ic = res["ic_production"]
    primary = ic["mean"] >= IC_MIN and ic["nw_t"] >= T_MIN
    money = {}
    for arm, m in res["arms"].items():
        money[arm] = {"sharpe": m["sharpe"], "bar": money_bar(arm), "max_dd": m["max_dd"],
                      "pass": bool(m["sharpe"] >= money_bar(arm) and m["max_dd"] <= DD_MAX)}
    b1b = money["B1b_concentrated"]["pass"]
    if not primary:
        outcome = "stop: the cross-sectional ML line ends (§3.1)"
    elif b1b:
        outcome = "B1b becomes a candidate for the small real-money execution test, after its preconditions (§3.3)"
    else:
        outcome = "model still predicts, construction/costs do not pay: no real money; new trials only (§3.3)"
    return {"primary_pass": bool(primary), "money": money, "outcome": outcome}


def evaluate_window(start: int, end: int, kronos_tag: str) -> dict:
    panel = load_panel()
    df, lg, prod = signals(panel, start, end, kronos_tag)
    last = int(df.index.get_level_values("t").max())
    bt_end = min(end, last + DAY)
    res = {
        "window": [start, bt_end], "n_rows": int(len(df)),
        "names_per_day": float(prod.groupby(level="t").size().mean()),
        "ic_production": ic_block(prod, df),
        "ic_lightgbm_only": ic_block(lg, df),
        "quintiles_production": quintile_spread(prod, df),
        "arms": arms(panel, prod, start, bt_end),
    }
    res["verdict"] = verdict(res)
    return res


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dryrun() -> dict:
    """The whole pipeline on development days only; opens nothing."""
    tag = f"dryrun_s{SEED}"
    _kronos_child(DRY_START, DRY_END, tag, exam=False)
    res = evaluate_window(DRY_START, DRY_END, tag)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dryrun.json").write_text(json.dumps(res, indent=1))
    return res


# ── reported only (registration §4) ──────────────────────────────────────
PLACEBO_SEEDS = range(1, 201)       # fixed 2026-12-12 before the exam was opened
REDRAW_SEEDS = range(1, 21)
_PW: dict = {}


def _placebo_init(start: int, end: int, index: pd.MultiIndex) -> None:
    _PW.update(panel=load_panel(), start=start, end=end, index=index)


def _placebo_one(seed: int) -> dict:
    from moneymachine.ml.placebo import placebo_signal

    idx = _PW["index"]
    z = placebo_signal(sorted(set(idx.get_level_values("inst"))), sorted(set(idx.get_level_values("t"))), seed)
    z = z.stack()
    z.index.names = ["t", "inst"]
    sig = _z(z.reindex(idx).dropna())     # the same (day, coin) set the model traded
    return {"seed": seed, **{a: m["sharpe"] for a, m in arms(_PW["panel"], sig, _PW["start"], _PW["end"]).items()}}


def placebo_distribution(start: int, end: int, index: pd.MultiIndex, seeds=PLACEBO_SEEDS,
                         workers: int = 4) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor

    try:
        with ProcessPoolExecutor(workers, initializer=_placebo_init, initargs=(start, end, index)) as ex:
            return pd.DataFrame(list(ex.map(_placebo_one, seeds)))
    except PermissionError:             # sandboxes without POSIX semaphores: one process
        _placebo_init(start, end, index)
        return pd.DataFrame([_placebo_one(s) for s in seeds])


def kronos_redraws(start: int, end: int, prefix: str, exam_mode: bool, seeds=REDRAW_SEEDS,
                   device: str = DEVICE) -> pd.DataFrame:
    """Production-signal IC and arm Sharpe ratios for other Kronos draws (context for the judged one)."""
    from moneymachine.ml.kronos_signal import OUT as KOUT

    rows = []
    for s in seeds:
        tag = f"{prefix}_redraw_s{s}"
        if not list(KOUT.glob(f"signal_{tag}_*.parquet")):
            _kronos_child(start, end, tag, exam=exam_mode, seed=s, device=device)
        panel = load_panel()
        df, _, prod = signals(panel, start, end, tag)
        bt_end = min(end, int(df.index.get_level_values("t").max()) + DAY)
        rows.append({"seed": s, "ic": ic_block(prod, df)["mean"],
                     **{a: m["sharpe"] for a, m in arms(panel, prod, start, bt_end).items()}})
        log.info("redraw seed %d: IC %.4f", s, rows[-1]["ic"])
    return pd.DataFrame(rows)


def reference(n_placebo: int | None = None, n_redraw: int | None = None, dry: bool = False) -> dict:
    """Run after ``take`` (or after ``dryrun`` with dry=True): writes reference.json next to the result."""
    src = OUT / ("dryrun.json" if dry else "result.json")
    res = json.loads(src.read_text())
    start, end = res["window"]
    tag = f"{'dryrun' if dry else 'exam'}_s{SEED}"
    panel = load_panel()
    _, _, prod = signals(panel, start, end, tag)
    pl_file = OUT / ("dryrun_placebo.parquet" if dry else "placebo.parquet")
    if pl_file.exists():
        pl = pd.read_parquet(pl_file)
    else:
        pl = placebo_distribution(start, end, prod.index, list(PLACEBO_SEEDS)[:n_placebo])
        pl.to_parquet(pl_file, index=False)
    out = {"placebo": {}, "redraws": None}
    for a in DEV_SHARPE:
        s = res["arms"][a]["sharpe"]
        out["placebo"][a] = {"model": s, "median": float(pl[a].median()), "p05": float(pl[a].quantile(0.05)),
                             "p95": float(pl[a].quantile(0.95)), "n": int(len(pl)),
                             "p_value": float((1 + (pl[a] >= s).sum()) / (len(pl) + 1))}
    rd = kronos_redraws(start, end, "dryrun" if dry else "exam", not dry, list(REDRAW_SEEDS)[:n_redraw])
    out["redraws"] = {"judged_ic": res["ic_production"]["mean"], "ic": rd["ic"].tolist(),
                      "ic_median": float(rd["ic"].median()),
                      **{a: rd[a].tolist() for a in DEV_SHARPE}}
    (OUT / ("dryrun_reference.json" if dry else "reference.json")).write_text(json.dumps(out, indent=1))
    return out


def check_constructions() -> dict[str, tuple[float, float]]:
    """The exam's construction code fed research's own v2 signal on the registered dev window
    must reproduce the registered Sharpe ratios (v3_结果.md §1): (registered, reproduced)."""
    from moneymachine.ml.experiment import KRONOS_CLEAN_FROM
    from moneymachine.ml.research_v3 import v2_signal

    got = arms(load_panel(), v2_signal(), KRONOS_CLEAN_FROM, HOLDOUT_START - 3 * DAY)
    return {a: (DEV_SHARPE[a], round(m["sharpe"], 2)) for a, m in got.items()}


def take() -> dict:
    """Open the exam (once) and evaluate it. A crash before any result is written may be fixed
    and re-run (registration §5); once result.json exists this refuses."""
    if _sha256(PREREG) != PREREG_SHA256:
        raise RuntimeError("the registration document changed since it was confirmed")
    result = OUT / "result.json"
    if result.exists():
        raise HoldoutViolation(f"the exam was already taken: {result}")
    cfg = exam_config()
    if EXAM_LOG.exists() and EXAM_LOG.read_text().strip():
        prev = json.loads(EXAM_LOG.read_text().strip().splitlines()[-1])
        if prev["config_hash"] != config_hash(cfg):
            raise HoldoutViolation(f"exam already opened with another config: {prev}")
        log.warning("exam was opened before but produced no result (crash): continuing, registration §5")
    else:
        open_exam(cfg, f"Gate B, registration sha256 {PREREG_SHA256}")
    tag = f"exam_s{SEED}"
    from moneymachine.ml.kronos_signal import OUT as KOUT
    for stale in KOUT.glob(f"signal_{tag}_*.parquet"):   # no result yet: a fresh seeded draw
        stale.unlink()
    _kronos_child(HOLDOUT_START, EXCLUDE_FROM, tag, exam=True)
    res = evaluate_window(HOLDOUT_START, EXCLUDE_FROM, tag)
    res["config_hash"] = config_hash(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "result.json.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, result)
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "_kronos":
        _kronos_run(json.loads(sys.stdin.read()))
    elif cmd == "reference":
        print(json.dumps(reference(), indent=1))
    elif cmd == "reference-dry":
        print(json.dumps(reference(n_placebo=4, n_redraw=1, dry=True), indent=1))
    elif cmd == "check":
        print(json.dumps(check_constructions(), indent=1))
    elif cmd == "dryrun":
        r = dryrun()
        print(json.dumps({k: v for k, v in r.items() if k != "arms"}, indent=1))
        print(json.dumps({a: {k: m[k] for k in ("sharpe", "max_dd", "realised_beta", "turnover_day")}
                          for a, m in r["arms"].items()}, indent=1))
    elif cmd == "take":
        take()
        print("exam written to", OUT / "result.json")
    else:
        sys.exit(__doc__)
