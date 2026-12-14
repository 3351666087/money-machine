"""Command line for the real-money trend account.

  python -m moneymachine.realtrade plan --assume-usdt 100   # what the rule would do now; needs no key
  python -m moneymachine.realtrade check                    # key permissions, account mode, balances
  python -m moneymachine.realtrade run-once                 # one run (the systemd timer calls this)
  python -m moneymachine.realtrade status | report
  python -m moneymachine.realtrade stop | resume --yes | flatten --yes | smoke --yes
  python -m moneymachine.realtrade drill --yes              # demo trading only: small buy and sell of each coin
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from decimal import Decimal

import httpx

from moneymachine.config import load_env_file
from moneymachine.realtrade.exchange import TradeError
from moneymachine.realtrade.trader import DAY, RealConfig, Trader, okx_closes


class PublicView:
    """Balances you name and public quotes: lets ``plan`` run without any key. It cannot place orders."""

    def __init__(self, usdt: float):
        from moneymachine.market.okx_rest import OkxRest

        self.rest, self.usdt = OkxRest(), Decimal(str(usdt))

    def balances(self) -> dict:
        z = {"total": Decimal(0), "avail": Decimal(0)}
        return {"USDT": {"total": self.usdt, "avail": self.usdt}, "BTC": dict(z), "ETH": dict(z)}

    def ticker(self, inst: str) -> dict:
        d = self.rest.get("/api/v5/market/ticker", {"instId": inst})[0]
        return {"bid": Decimal(d["bidPx"]), "ask": Decimal(d["askPx"])}

    def instrument(self, inst: str) -> dict:
        d = self.rest.get("/api/v5/public/instruments", {"instType": "SPOT", "instId": inst})[0]
        return {"lot": Decimal(d["lotSz"]), "min": Decimal(d["minSz"]), "tick": Decimal(d["tickSz"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m moneymachine.realtrade", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "check", "run-once", "status", "report", "stop", "resume", "flatten", "smoke", "drill"])
    ap.add_argument("--config", default="configs/real_t1c.toml")
    ap.add_argument("--assume-usdt", type=float, help="plan only: pretend the account holds this much USDT and no coins")
    ap.add_argument("--yes", action="store_true", help="required for resume, flatten, smoke and drill")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env_file()
    cfg = RealConfig.load(a.config)

    if a.cmd == "plan" and a.assume_usdt is not None:
        exch = PublicView(a.assume_usdt)
    else:
        from moneymachine.realtrade.exchange import OkxSpot

        exch = OkxSpot()
    tr = Trader(cfg, exch, okx_closes(cfg))

    if a.cmd == "plan":
        snap = tr.snapshot()
        now = tr.now()
        d = tr.targets(now - now % DAY, snap.w)
        if d is None:
            print("today's daily close is not published yet")
            return 1
        print(f"equity {snap.equity:.2f} USDT")
        for i in cfg.insts:
            sp = tr.spec(i)
            delta = d["new"][i] * snap.equity - snap.value[i]
            trade = "no trade" if abs(d["new"][i] - snap.w[i]) < 1e-12 else f"{'buy' if delta > 0 else 'sell'} {abs(delta):.2f} USDT"
            print(f"  {i}: signal {d['signal'][i]}, rule target {d['target'][i]:.3f}, now {snap.w[i]:.3f} → {d['new'][i]:.3f}"
                  f"  ({trade}; minimum order {float(sp['min'] * snap.mid[i]):.2f} USDT)")
        return 0
    if a.cmd == "check":
        try:
            print(json.dumps(exch.check(), indent=1))
            print(json.dumps({c: str(v["total"]) for c, v in exch.balances().items()}, indent=1))
        except (TradeError, httpx.HTTPError) as e:        # one line the operator can act on, not a traceback
            print(f"check failed: {type(e).__name__}: {e}")
            return 1
        return 0
    if a.cmd == "run-once":
        print(tr.run_once())
        return 0
    if a.cmd == "status":
        last = tr.L.db.execute("SELECT * FROM decisions ORDER BY t DESC LIMIT 1").fetchone()
        eq = tr.L.db.execute("SELECT * FROM equity ORDER BY ts DESC LIMIT 1").fetchone()
        print(json.dumps({
            "halted": bool(tr.L.get("halted", False)), "stop_file": tr.stop_file.exists(),
            "last_decision": dict(last) if last else None,
            "last_equity": {"age_min": round((time.time() - eq["ts"]) / 60, 1), "equity": eq["equity"], "nav": eq["nav"],
                            "peak": tr.L.get("peak")} if eq else None,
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
        return 0
    if a.cmd == "stop":
        tr.stop_file.write_text("stopped by hand\n")
        print(f"created {tr.stop_file}: no new orders until 'resume'")
        return 0
    if not a.yes:
        print(f"'{a.cmd}' changes the account: run it again with --yes")
        return 2
    if a.cmd == "resume":
        tr.resume()
        print("resumed")
    elif a.cmd == "flatten":
        print(tr.flatten())
    elif a.cmd == "smoke":
        print(json.dumps(tr.smoke(), indent=1))
    elif a.cmd == "drill":
        print(json.dumps(tr.drill(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
