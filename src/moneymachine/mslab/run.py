"""Run the millisecond lab live on the server (record + simulate) or replay recorded events.

  live:   python -m moneymachine.mslab.run live   --out /opt/money-machine/mslab/data --batch batch1
  replay: python -m moneymachine.mslab.run replay --out DIR --batch batch1 [--from 2026-12-19T00] [--to ...]

Live writes events to OUT/ev/ev_YYYYmmdd_HH.tsv.gz (hourly, kept KEEP_H hours), the fixed instrument list to
OUT/universe.json (+ universe_ext.json for batch 4; reused on restart so a forward test keeps one universe), per-strategy snapshots every
60 s to OUT/sim/summary.jsonl and every fill to OUT/sim/fills.csv. Each start is a new run_id; a restart starts
all strategies flat (their earlier results stay in the files under the old run_id).
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import gzip
import json
import logging
import os
import signal
import time
import traceback

from moneymachine.mslab import strategies as S
from moneymachine.mslab.core import Lab
from moneymachine.mslab.feed import binance_feed, binance_funding_feed, fmt, lines, okx_feed, parse, universe, universe_ext

log = logging.getLogger("mslab")
KEEP_H = 30                 # was 48; the extended universe (batch 4) records ~1.5x more. Run the judges daily.


def load_universe(out: str, refresh: bool = False, ext: bool = False) -> list[dict]:
    """The fixed lab universe (universe.json), plus the extended coins (universe_ext.json, ext=True) when a batch in
    strategies.EXTENDED runs. Both files are written once and reused, so a forward test keeps its universe."""
    path = os.path.join(out, "universe.json")
    if os.path.exists(path) and not refresh:
        u = json.load(open(path))
    else:
        u = universe()
        os.makedirs(out, exist_ok=True)
        json.dump(u, open(path, "w"), indent=1)
    if not ext:
        return u
    pe = os.path.join(out, "universe_ext.json")
    if os.path.exists(pe) and not refresh:
        ue = json.load(open(pe))
    else:
        ue = universe_ext(u)
        json.dump(ue, open(pe, "w"), indent=1)
    return u + ue


def wants_ext(batches: str) -> bool:
    return any(b in S.EXTENDED for b in batches.split(","))


def build(u: list[dict], batch: str, lat_out: float, lat_in: float):
    ct = {x["inst"]: x["ct"] for x in u}
    tick = {x["inst"]: x["tick"] for x in u}
    lot = {x["inst"]: x["lot"] for x in u}
    minsz = {x["inst"]: x["minsz"] for x in u}
    meta = S.Meta(ct, tick, lot, minsz)
    strats = S.BATCHES[batch](meta, [x["inst"] for x in u if batch in S.EXTENDED or not x.get("ext")], [])
    lab = Lab(ct, tick, lot, strats, lat_out_ms=lat_out, lat_in_ms=lat_in, snapshot=S.SNAPSHOT.get(batch, "T"))
    return lab


def build_all(u: list[dict], batches: str, lat_out: float, lat_in: float) -> list[tuple[str, Lab]]:
    """--batch a,b: one lab per batch (each with its own snapshot rule), all fed the same events."""
    out = [(b, build(u, b, lat_out, lat_in)) for b in batches.split(",") if b and b != "none"]
    names = [s.name for _, lab in out for s in lab.strategies]
    assert len(names) == len(set(names)), "strategy names must be unique across batches"
    return out


class Writer:
    def __init__(self, out: str):
        self.dir = os.path.join(out, "ev")
        os.makedirs(self.dir, exist_ok=True)
        self.hour = None
        self.f = None

    def write(self, ev: tuple) -> None:
        h = time.strftime("%Y%m%d_%H", time.gmtime(ev[0] / 1e9))
        if h != self.hour:
            if self.f:
                self.f.close()
            self.hour = h
            self.f = gzip.open(os.path.join(self.dir, f"ev_{h}.tsv.gz"), "at", compresslevel=3)
            self.prune()
        self.f.write(fmt(ev))

    def prune(self) -> None:
        cutoff = time.time() - KEEP_H * 3600
        for p in glob.glob(os.path.join(self.dir, "ev_*.tsv.gz")):
            if os.path.getmtime(p) < cutoff:
                os.remove(p)

    def close(self) -> None:
        if self.f:
            self.f.close()


class Reporter:
    def __init__(self, out: str, labs: list[tuple[str, Lab]], run_id: str):
        self.dir = os.path.join(out, "sim")
        os.makedirs(self.dir, exist_ok=True)
        self.labs, self.run_id = labs, run_id
        self.next = 0
        fills = os.path.join(self.dir, "fills.csv")
        new = not os.path.exists(fills)
        self.ff = open(fills, "a")
        if new:
            self.ff.write("run_id,strategy,t_ns,inst,side,px,sz,maker,tag\n")

    def tick(self, t: int, force: bool = False) -> None:
        if t < self.next and not force:
            return
        self.next = t + 60_000_000_000
        with open(os.path.join(self.dir, "summary.jsonl"), "a") as f:
            for batch, lab in self.labs:
                for name, v in lab.summary().items():
                    inv = 0.0
                    for inst, p in v["per_inst"].items():
                        b = lab.books.get(inst)
                        if b is not None:
                            inv += abs(p["qty"]) * lab.ct[inst] * b.mid
                    f.write(json.dumps({"run_id": self.run_id, "batch": batch, "t": t, "strategy": name,
                                        "pnl": round(v["pnl"], 6), "fees": round(v["fees"], 6),
                                        "funding": round(v.get("funding", 0.0), 6), "volume": round(v["volume"], 2),
                                        "fills": v["fills"], "inv_usd": round(inv, 2),
                                        "dead": name in lab.dead}) + "\n")
        for _, lab in self.labs:
            for s in lab.strategies:
                for (t0, inst, side, px, sz, maker, tag) in s.sx.fills:
                    self.ff.write(f"{self.run_id},{s.name},{t0},{inst},{side},{px},{sz},{int(maker)},{tag}\n")
                s.sx.fills.clear()
        self.ff.flush()


async def live(args) -> None:
    u = load_universe(args.out, args.refresh_universe, wants_ext(args.batch))
    insts = [x["inst"] for x in u]
    labs = build_all(u, args.batch, args.lat_out, args.lat_in)
    run_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    w = Writer(args.out)
    rep = Reporter(args.out, labs, run_id) if labs else None
    log.info("run %s: %d instruments (%d extended), batch %s", run_id, len(insts), sum(1 for x in u if x.get("ext")),
             args.batch)
    stop = asyncio.Event()
    n = [0]

    def emit(ev):
        w.write(ev)
        n[0] += 1
        if labs:
            for _, lab in labs:
                lab.feed(ev)
            rep.tick(ev[0])

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    end = time.time() + args.seconds if args.seconds else None

    async def stopper():
        t0, n0 = time.time(), 0
        while not stop.is_set():
            await asyncio.sleep(5)
            if time.time() - t0 >= 300:
                log.info("events/s %.0f", (n[0] - n0) / (time.time() - t0))
                t0, n0 = time.time(), n[0]
            if end and time.time() >= end:
                stop.set()

    tasks = [asyncio.create_task(okx_feed(insts, emit, stop)),
             asyncio.create_task(binance_feed({x["bn"]: x["inst"] for x in u}, emit, stop)),
             asyncio.create_task(binance_funding_feed({x["bn"]: x["inst"] for x in u}, emit, stop)),
             asyncio.create_task(stopper())]
    await stop.wait()
    for t in tasks:
        t.cancel()
    if rep:
        rep.tick(time.time_ns(), force=True)
    w.close()
    log.info("stopped after %d events", n[0])


def replay(args) -> dict:
    u = load_universe(args.out, False, wants_ext(args.batch))
    labs = build_all(u, args.batch, args.lat_out, args.lat_in)
    files = sorted(glob.glob(os.path.join(args.out, "ev", "ev_*.tsv.gz")))
    if args.frm:
        files = [f for f in files if os.path.basename(f)[3:14] >= args.frm.replace("-", "").replace("T", "_")[:11]]
    if args.to:
        files = [f for f in files if os.path.basename(f)[3:14] < args.to.replace("-", "").replace("T", "_")[:11]]
    t0, n = time.time(), 0
    first = last = None
    for p in files:
        for line in lines(p):
            try:
                ev = parse(line)
            except (ValueError, IndexError):
                continue
            for _, lab in labs:
                lab.feed(ev)
            n += 1
            first = first or ev[0]
            last = ev[0]
    hours = (last - first) / 3.6e12 if first else 0
    res = {"batch": args.batch, "files": len(files), "events": n, "hours": round(hours, 2),
           "secs": round(time.time() - t0, 1), "lat": [args.lat_out, args.lat_in],
           "dead": sorted(d for _, lab in labs for d in lab.dead),
           "strategies": {k: v for _, lab in labs for k, v in lab.summary().items()}}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["live", "replay", "universe"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", default="batch1")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--lat-out", type=float, default=20.0)
    ap.add_argument("--lat-in", type=float, default=15.0)
    ap.add_argument("--refresh-universe", action="store_true")
    ap.add_argument("--from", dest="frm")
    ap.add_argument("--to")
    ap.add_argument("--json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.mode == "universe":
        u = load_universe(args.out, True)
        print(len(u), "instruments")
    elif args.mode == "live":
        asyncio.run(live(args))
    else:
        res = replay(args)
        s = json.dumps(res, indent=1)
        if args.json:
            open(args.json, "w").write(s)
        print(s)


if __name__ == "__main__":
    main()
