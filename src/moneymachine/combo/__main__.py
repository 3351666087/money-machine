"""Command line for the combination forward trial on the OKX demo account (demo trading only).

  python -m moneymachine.combo plan --assume-usdt 53268   # today's targets and orders for an all-USDT account; no key
  python -m moneymachine.combo plan                       # the same for the demo account as it is (needs the demo key)
  python -m moneymachine.combo setup-demo [--yes]         # check the account; --yes turns the account's auto-borrow on
  python -m moneymachine.combo run-once                   # one run (the systemd timer calls this)
  python -m moneymachine.combo status | report
  python -m moneymachine.combo stop | resume --yes | flatten --yes

Rules: research/2026-12-15_组合前向试验登记.md. Keys: the demo key in MM_REAL_API_KEY / MM_REAL_SECRET_KEY /
MM_REAL_PASSPHRASE; MM_REAL_DEMO=1 is required (the program refuses to run otherwise).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time

import httpx

from moneymachine.combo import rules as R
from moneymachine.combo.market import OkxMarket, PublicView
from moneymachine.combo.trader import ComboConfig, ComboLedger, ComboTrader
from moneymachine.config import load_env_file
from moneymachine.realtrade.exchange import TradeError

DAY = R.DAY


def _print_plan(tr: ComboTrader, assumed: bool) -> int:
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
    print(f"decision {when}: equity E {E:,.2f} USDT{' (assumed, all USDT)' if assumed else ''}")
    print(f"trend leg (0.7 × E = {R.TREND_SHARE * E:,.2f} USDT), weights of the leg:")
    for c in R.COINS:
        print(f"  {c}: signal {p['signal'][c]}, rule long {p['target_long'][c]:.3f} / short {p['target_short'][c]:.3f}, "
              f"now {p['current'][c]:+.3f} → {p['new'][c]:+.3f}  ({R.TREND_SHARE * E * p['new'][c]:+,.2f} USDT)")
    ca = p["carry"]
    print(f"carry leg: N = {ca['N']:,.2f} USDT per coin, {'reset today' if p['carry_reset'] else 'quantities unchanged'} "
          f"(set {dt.datetime.fromtimestamp(ca['t'] / 1000, dt.timezone.utc):%Y-%m-%d})")
    for c in R.COINS:
        ct = tr.spec(R.PERP[c])["ct"]
        print(f"  {c}: spot +{ca['qs'][c]:.6f} {c}, perp -{ca['ct'][R.PERP[c]]} contracts ({float(ca['ct'][R.PERP[c]]) * float(ct):.6f} {c})")
    print("target positions:")
    for c in R.COINS:
        s, f = p["spot_qty"][R.SPOT[c]], p["perp_ct"][R.PERP[c]]
        print(f"  {R.SPOT[c]}: {s:+.6f} {c} ({s * float(snap.mid[R.SPOT[c]]):+,.2f} USDT{', borrowed' if s < 0 else ''}); "
              f"{R.PERP[c]}: {f} contracts")
    legs = tr.legs(p, snap)
    print("orders it would place (risk-reducing first; post-only, then capped IOC; each order ≤ 25% of E):" if legs
          else "orders: none")
    for leg in legs:
        skip = "" if leg["qty"] >= leg["min"] else f" — below the exchange minimum {leg['min']}, skipped"
        print(f"  {leg['inst']}: {leg['side']} {leg['qty']} (≈ {leg['value']:,.2f} USDT) in {len(leg['pieces'])} order(s){skip}")
    try:
        rate = tr.market.lending_latest()
    except Exception as e:  # noqa: BLE001 — informational only
        rate, why = None, f"{type(e).__name__}"
    else:
        why = "not published"
    idle = R.TREND_SHARE * E * max(0.0, 1 - p["gross"])
    if rate is None:
        print(f"idle USDT (bookkeeping only): {idle:,.2f} USDT; latest public lender rate: {why}")
    else:
        print(f"idle USDT (bookkeeping only): {idle:,.2f} USDT at the latest public lender rate {rate:.2%} "
              f"→ {idle * rate / 365:,.2f} USDT a day")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m moneymachine.combo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "setup-demo", "run-once", "status", "report", "stop", "resume", "flatten"])
    ap.add_argument("--config", default="configs/demo_combo.toml")
    ap.add_argument("--assume-usdt", type=float, help="plan only: pretend the account holds this much USDT and nothing else")
    ap.add_argument("--yes", action="store_true", help="required for setup-demo changes, resume and flatten")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env_file()
    cfg = ComboConfig.load(a.config)
    market = OkxMarket(cfg.root)

    if a.cmd == "plan" and a.assume_usdt is not None:
        cfg.root.mkdir(parents=True, exist_ok=True)          # market data only; the account's ledger is not touched
        return _print_plan(ComboTrader(cfg, PublicView(a.assume_usdt), market, ledger=ComboLedger(":memory:")), True)
    if a.cmd == "stop":
        cfg.root.mkdir(parents=True, exist_ok=True)
        (cfg.root / "STOP").write_text("stopped by hand\n")
        print(f"created {cfg.root / 'STOP'}: no new orders until 'resume'")
        return 0
    try:
        from moneymachine.combo.exchange import OkxCombo

        exch = OkxCombo()
    except TradeError as e:                                  # not demo, or no key: one line, no traceback
        print(f"refused: {e}")
        return 1
    tr = ComboTrader(cfg, exch, market)

    if a.cmd == "plan":
        return _print_plan(tr, False)
    if a.cmd == "setup-demo":
        try:
            chk = exch.check(require_auto_loan=False)
            print(json.dumps(chk, indent=1))
            if not chk["auto_loan"]:
                if not a.yes:
                    print("auto-borrow is off; the short side needs it. Run again with --yes to turn it on. Note: the "
                          "T1c demo program refuses to run while auto-borrow is on, so switch its timer off first "
                          "(registration §3).")
                    return 2
                exch.set_auto_loan(True)
                print(json.dumps(exch.check(), indent=1))
            print("account ready: multi-currency margin, net position mode, auto-borrow on")
        except (TradeError, httpx.HTTPError) as e:
            print(f"setup-demo: {type(e).__name__}: {e}")
            return 1
        return 0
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
            "carry": tr.L.get("carry"),
            "resting": tr.L.get("resting", {}),
            "shadow": ({"days": int(sh["gap"].notna().sum()), "cum_gap": float(sh["gap"].fillna(0).sum()),
                        "lending_usdt": float(sh["lending_usdt"].fillna(0).sum())} if len(sh) else None),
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
