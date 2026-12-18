"""Command line for the perp trend account (OKX main account, real money; BTC / ETH perps, long/short trend at 2x).

  python -m moneymachine.perp plan --assume-usdt 47.83   # today's targets and orders for a flat account; no key
  python -m moneymachine.perp check                      # key and account checks, balance and positions; read only
  python -m moneymachine.perp plan                       # the same for the account as it is (read only)
  python -m moneymachine.perp setup [--yes]              # show leverage; --yes sets cross 5x on both perps
  python -m moneymachine.perp run-once                   # one run (the systemd timer calls this)
  python -m moneymachine.perp status | report
  python -m moneymachine.perp stop | resume --yes | flatten --yes

Rule: research/2026-12-18_三倍永续多空趋势登记.md (2x, per its result). Keys: MM_PERP_API_KEY / MM_PERP_SECRET_KEY /
MM_PERP_PASSPHRASE (read + trade, IP-bound, no withdraw); MM_PERP_DEMO=1 for demo keys.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time

import httpx

from moneymachine.combo.market import OkxMarket, PublicView
from moneymachine.combo.trader import ComboLedger
from moneymachine.config import load_env_file
from moneymachine.perp.exchange import COINS, PERP
from moneymachine.perp.trader import DAY, PerpConfig, PerpTrader
from moneymachine.realtrade.exchange import TradeError


def _print_plan(tr: PerpTrader, assumed: bool) -> int:
    snap = tr.snapshot()
    now = tr.now()
    t = now - now % DAY
    mkt = tr.market.daily(t)
    if mkt is None:
        print("today's daily close is not published yet")
        return 1
    p = tr.plan(t, snap, mkt)
    E = p["E"]
    when = dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"decision {when}: equity E {E:,.2f} USDT{' (assumed, flat)' if assumed else ''}, scale {p['lev']:g}x")
    for c in COINS:
        i = PERP[c]
        print(f"  {c}: signal {p['signal'][c]}, rule {p['target'][c]:+.3f}, now {p['current'][c]:+.3f} → {p['new'][c]:+.3f} "
              f"({E * p['new'][c]:+,.2f} USDT) = {p['perp_ct'][i]} contracts of {i}")
    legs = tr.legs(p, snap)
    print("orders it would place (risk-reducing first; post-only resting, then capped IOC):" if legs else "orders: none")
    for leg in legs:
        skip = "" if leg["qty"] >= leg["min"] else f" — below the exchange minimum {leg['min']}, skipped"
        print(f"  {leg['inst']}: {leg['side']} {leg['qty']} contracts (≈ {leg['value']:,.2f} USDT) in "
              f"{len(leg['pieces'])} order(s){skip}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m moneymachine.perp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "check", "setup", "run-once", "status", "report", "stop", "resume", "flatten"])
    ap.add_argument("--config", default="configs/perp2x.toml")
    ap.add_argument("--assume-usdt", type=float, help="plan only: pretend the account holds this much USDT and no position")
    ap.add_argument("--yes", action="store_true", help="required for setup changes, resume and flatten")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env_file()
    cfg = PerpConfig.load(a.config)
    market = OkxMarket(cfg.root)

    if a.cmd == "plan" and a.assume_usdt is not None:
        cfg.root.mkdir(parents=True, exist_ok=True)
        return _print_plan(PerpTrader(cfg, PublicView(a.assume_usdt), market, ledger=ComboLedger(":memory:")), True)
    if a.cmd == "stop":
        cfg.root.mkdir(parents=True, exist_ok=True)
        (cfg.root / "STOP").write_text("stopped by hand\n")
        print(f"created {cfg.root / 'STOP'}: no new orders until 'resume'")
        return 0
    try:
        from moneymachine.perp.exchange import OkxPerp

        exch = OkxPerp()
    except TradeError as e:
        print(f"refused: {e}")
        return 1

    if a.cmd in ("check", "setup"):
        try:
            chk = exch.check(require_lever=False)
            acct, pz = exch.account(), exch.positions()
        except (TradeError, httpx.HTTPError) as e:
            print(f"{a.cmd}: {type(e).__name__}: {e}")
            return 1
        print(json.dumps({"check": chk, "usdt": {k: str(v) for k, v in acct["bal"]["USDT"].items()},
                          "total_eq_usd": acct["total_eq"], "mgn_ratio": acct["mgn_ratio"],
                          "positions": {i: {k: str(v) for k, v in r.items()} for i, r in pz["perp"].items()},
                          "other_positions": pz["foreign"]}, indent=1))
        low = [i for i, v in chk["leverage"].items() if v < 3]
        if a.cmd == "check":
            print("ready" if not low else f"leverage below 3x on {low}: run 'setup --yes'")
            return 0 if not low else 2
        if not a.yes:
            print("setup would set cross leverage 5x on BTC-USDT-SWAP and ETH-USDT-SWAP; run again with --yes")
            return 2
        try:
            exch.set_leverage()
            print(json.dumps(exch.check(), indent=1))
        except (TradeError, httpx.HTTPError) as e:
            print(f"setup: {type(e).__name__}: {e}")
            return 1
        print("account ready: single-currency margin, net position mode, cross 5x")
        return 0

    tr = PerpTrader(cfg, exch, market)
    if a.cmd == "plan":
        return _print_plan(tr, False)
    if a.cmd == "run-once":
        print(tr.run_once())
        return 0
    if a.cmd == "status":
        last = tr.L.db.execute("SELECT * FROM decisions ORDER BY t DESC LIMIT 1").fetchone()
        eq = tr.L.db.execute("SELECT * FROM equity ORDER BY ts DESC LIMIT 1").fetchone()
        sh = tr.shadow_table()
        print(json.dumps({
            "halted": bool(tr.L.get("halted", False)), "stop_file": tr.stop_file.exists(),
            "last_decision": ({k: (json.loads(last[k]) if k in ("signal", "target", "new", "current", "mids") else last[k])
                               for k in last.keys()} if last else None),
            "last_equity": ({"age_min": round((time.time() - eq["ts"]) / 60, 1), "equity": eq["equity"], "nav": eq["nav"],
                             "peak": tr.L.get("peak"), "detail": json.loads(eq["detail"])} if eq else None),
            "resting": tr.L.get("resting", {}),
            "shadow": ({"days": int(sh["gap"].notna().sum()), "cum_gap": float(sh["gap"].fillna(0).sum())} if len(sh) else None),
            "problems": [dict(e) for e in tr.L.events("crit")][-5:]}, indent=1, default=str, ensure_ascii=False))
        return 0
    if a.cmd == "report":
        print(json.dumps(tr.tally(), indent=1, ensure_ascii=False))
        f = tr.fills()
        if f.empty:
            print("no fills yet")
        else:
            print(f.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
            print(f"\nfills {len(f)}, notional {f['notional'].sum():.2f} USDT, "
                  f"average all-in cost {(f['cost_bp'] * f['notional']).sum() / f['notional'].sum():.1f} bp")
        sh = tr.shadow_table()
        print("\nshadow backtest (actual vs backtest, daily):")
        print(sh.to_string(index=False, float_format=lambda v: f"{v:+.5f}") if len(sh) else "no rows yet")
        return 0
    if not a.yes:
        print(f"'{a.cmd}' changes the account: run it again with --yes")
        return 2
    if a.cmd == "resume":
        tr.resume()
        print("resumed")
    elif a.cmd == "flatten":
        print(tr.flatten())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
