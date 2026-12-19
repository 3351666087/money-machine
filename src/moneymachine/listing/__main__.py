"""Command line for the Upbit listing follower (rule F) on the OKX main account.

  python -m moneymachine.listing universe                 # the perps it would trade (public data, no key)
  python -m moneymachine.listing run                      # dry run: paper fills from public trades, no key, no order
  python -m moneymachine.listing run --demo               # OKX demo trading (MM_REAL_* demo keys)
  python -m moneymachine.listing run --live               # real money (MM_PERP_* keys of the main account)
  python -m moneymachine.listing status [--mode paper|demo|live]
  python -m moneymachine.listing setup-leverage [--demo] [--yes]   # isolated leverage min(iso_lever, max) per perp
  python -m moneymachine.listing stop | resume --yes | flatten --yes

Rule: research/2026-12-19_毫秒实验室_Upbit上币登记.md (F). Settings and hard limits: configs/listing.toml,
src/moneymachine/listing/config.py. The service reads the mslab watcher's seen.jsonl, so it runs on the server.
stop = no new entries (positions are still managed); flatten = the running service closes every position at once,
then sets stop; resume --yes removes stop.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import fcntl
import logging
import sys
import time
from collections import Counter

from moneymachine.config import load_env_file
from moneymachine.listing import config as C
from moneymachine.listing.config import ListingConfig
from moneymachine.listing.ledger import Ledger, View
from moneymachine.listing.rules import backstop_ratio, build_universe, day_of, lever_for
from moneymachine.realtrade.exchange import TradeError

log = logging.getLogger("listing")


def _t(s: float | None) -> str:
    return dt.datetime.fromtimestamp(float(s), dt.timezone.utc).strftime("%m-%d %H:%M:%S") if s else "—"


def status_text(cfg: ListingConfig, mode: str) -> str:
    root = cfg.root if mode == "live" else cfg.root / mode
    L = Ledger(root)
    v = View.of(L)
    now = time.time()
    day = day_of(now * 1000)
    out = [f"上币跟随（{mode}）账本 {root}"]
    flags = [n for n in ("STOP", "FLATTEN") if (cfg.root / n).exists()]
    out.append(f"状态：{'、'.join(flags) + ' 文件存在' if flags else '正常'}；单笔规模 {cfg.exposure:g}×权益，逐仓 {cfg.iso_lever}x，"
               f"追踪止损 {cfg.trail:.0%}（交易所备份 {backstop_ratio(cfg.trail):.0%}），最长持有 {cfg.max_hold_s:.0f} 秒")
    start = v.day_start.get(day)
    real = v.realized_by_day.get(day, 0.0)
    out.append(f"今天（UTC）：开仓事件 {v.events_by_day.get(day, 0)}/{min(cfg.max_events_day, C.MAX_EVENTS_DAY)}，"
               f"已实现 {real:+.2f} USDT，当日起始权益 {start:.2f}" if start else
               f"今天（UTC）：开仓事件 {v.events_by_day.get(day, 0)}，已实现 {real:+.2f} USDT")
    out.append(f"累计已实现 {v.realized_total():+.2f} USDT，{len(v.closed)} 笔")
    if v.open:
        for inst, t in v.open.items():
            out.append(f"持仓 {inst}：{t['sz']} 张，均价 {t['entry_px']:g}，最高 {float(t.get('high') or 0):g}，"
                       f"{t.get('lever')}x 逐仓，交易所止损 {len(t.get('algo_ids') or [])} 个，开于 {_t(t.get('opened') or t['ts'])}")
    else:
        out.append("持仓：无")
    for t in v.closed[-5:]:
        out.append(f"  平仓 {_t(t['ts'])} {t['inst']} {t.get('reason')}: {t.get('entry_px'):g} → {t.get('exit_px'):g}，"
                   f"{float(t.get('pnl') or 0):+.3f} USDT，持有 {float(t.get('held_s') or 0):.0f} 秒")
    ev = [e for e in L.rows("events.jsonl") if e.get("kind") in ("enter", "skip", "account", "halt", "daily_stop")]
    for e in ev[-6:]:
        if e["kind"] == "enter":
            out.append(f"  {_t(e['ts'])} 开仓 {e.get('coinset')} 来源 {e.get('key')}，权益 {float(e.get('equity') or 0):.2f}，"
                       f"读到信号延迟 {e.get('read_lag_ms')} ms")
        elif e["kind"] == "skip":
            out.append(f"  {_t(e['ts'])} 跳过 {e.get('coinset')}：{e.get('reason')}")
        elif e["kind"] == "account":
            out.append(f"  {_t(e['ts'])} 账户 acctLv {e.get('acct_level')}，{e.get('pos_mode')}，ctIsoMode {e.get('ct_iso_mode')}")
        else:
            out.append(f"  {_t(e['ts'])} {e['kind']}: {e.get('reason') or e.get('realized')}")
    return "\n".join(out)


async def _universe(cfg: ListingConfig) -> int:
    from moneymachine.listing.exchange import PublicData
    pub = PublicData()
    uni = build_universe(await pub.swap_instruments(), await pub.upbit_markets())
    lv = Counter(lever_for(s, cfg.iso_lever) for s in uni.values())
    print(f"{len(uni)} perps it would trade (OKX crypto USDT perps, live, not pre-market, coin not on Upbit KRW, "
          f"not BTC/ETH/stablecoins); isolated leverage used: {dict(sorted(lv.items()))}")
    print(", ".join(sorted(uni)))
    return 0


async def _setup_leverage(cfg: ListingConfig, demo: bool, yes: bool) -> int:
    from moneymachine.listing.exchange import OkxListing, PublicData
    pub = PublicData()
    uni = build_universe(await pub.swap_instruments(), await pub.upbit_markets())
    x = OkxListing(demo=demo)
    acct = await x.check()
    print(f"account: acctLv {acct['acct_level']}, {acct['pos_mode']}, ctIsoMode {acct.get('ct_iso_mode')} "
          f"(isolated margin transfer setting; not changed), {'demo' if demo else 'LIVE'}")
    held = {r["inst"] for r in await x.positions()}
    cur = await x.leverage([s.inst for s in uni.values()])
    todo = [(s.inst, lever_for(s, cfg.iso_lever)) for s in uni.values()
            if int(round(cur.get(s.inst, 0))) != lever_for(s, cfg.iso_lever) and s.inst not in held]
    print(f"{len(uni)} perps; {len(uni) - len(todo)} already at min({cfg.iso_lever}, max) isolated or holding a position; "
          f"{len(todo)} to set: {', '.join(f'{i} {cur.get(i, 0):g}→{lv}x' for i, lv in todo[:12])}{' …' if len(todo) > 12 else ''}")
    if not todo:
        return 0
    if not yes:
        print("nothing changed; run again with --yes to set them")
        return 0
    bad = 0
    for inst, lv in todo:
        try:
            await x.set_leverage(inst, lv)
        except (TradeError, PermissionError) as e:
            bad += 1
            print(f"  {inst}: {e}")
        await asyncio.sleep(0.12)
    print(f"set {len(todo) - bad} of {len(todo)}")
    return 1 if bad else 0


async def _run(cfg: ListingConfig, mode: str) -> int:
    from moneymachine.listing.engine import Follower
    from moneymachine.listing.exchange import OkxListing, PublicData
    notify = None
    if cfg.notify and mode != "paper":
        from moneymachine import monitor
        notify = monitor.send
    try:
        exch = OkxListing(demo=(mode == "demo")) if mode != "paper" else None
        f = Follower(cfg, mode=mode, exch=exch, public=PublicData(demo=(mode == "demo")), notify=notify)
        await f.run()
    except (TradeError, RuntimeError, OSError) as e:
        log.error("cannot run: %s", e)
        if notify:
            try:
                notify(f"上币跟随（{mode}）启动失败", str(e)[:300])
            except Exception:       # noqa: BLE001
                pass
        await asyncio.sleep(60)      # systemd restarts it; do not spin
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m moneymachine.listing", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status", "universe", "setup-leverage", "stop", "resume", "flatten"])
    ap.add_argument("--config", default="configs/listing.toml")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--live", action="store_true", help="real orders on the main account")
    g.add_argument("--demo", action="store_true", help="OKX demo trading")
    ap.add_argument("--mode", choices=["paper", "demo", "live"], help="status: which ledger")
    ap.add_argument("--yes", action="store_true", help="required for setup-leverage changes, resume and flatten")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if a.cmd in ("run", "setup-leverage"):
        load_env_file()                           # keys and alert channels; the other commands need neither
    cfg = ListingConfig.load(a.config)
    cfg.root.mkdir(parents=True, exist_ok=True)
    mode = "live" if a.live else "demo" if a.demo else "paper"

    if a.cmd == "stop":
        (cfg.root / "STOP").write_text("stopped by hand: no new entries until 'resume --yes'\n")
        print(f"created {cfg.root / 'STOP'}: no new entries; open positions are still managed")
        return 0
    if a.cmd == "resume":
        if not a.yes:
            print("resume needs --yes")
            return 1
        (cfg.root / "STOP").unlink(missing_ok=True)
        print("STOP removed: new entries allowed")
        return 0
    if a.cmd == "flatten":
        if not a.yes:
            print("flatten needs --yes")
            return 1
        (cfg.root / "FLATTEN").write_text("close everything\n")
        print("FLATTEN written: the running service closes every position within a second, then creates STOP")
        return 0
    if a.cmd == "status":
        m = a.mode or ("live" if (cfg.root / "trades.jsonl").exists() or (cfg.root / "events.jsonl").exists() else "paper")
        print(status_text(cfg, m))
        return 0
    if a.cmd == "universe":
        return asyncio.run(_universe(cfg))
    if a.cmd == "setup-leverage":
        if a.live:
            print("setup-leverage works on the live account by default; --live is not needed")
        return asyncio.run(_setup_leverage(cfg, demo=a.demo, yes=a.yes))
    # run: one runner per root
    lock = open(cfg.root / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"another listing runner holds {cfg.root / 'run.lock'}", file=sys.stderr)
        return 2
    return asyncio.run(_run(cfg, mode))


if __name__ == "__main__":
    sys.exit(main())
