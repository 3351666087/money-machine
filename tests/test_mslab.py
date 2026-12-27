import pytest

from moneymachine.mslab.core import Book, Lab, SimExchange, Strategy, MAKER, TAKER

MS = 1_000_000
CT = {"X": 1.0}


def book(bid=100.0, bsz=10.0, ask=100.1, asz=10.0):
    return {"X": Book(bid, bsz, ask, asz)}


def sx():
    return SimExchange(CT, lat_out_ms=20, lat_in_ms=15)


def test_join_waits_for_the_queue_ahead():
    s, b = sx(), book()
    oid = s.place(0, "X", +1, 2.0, 100.0, "post")
    s.advance(35 * MS, b)
    o = s.book["X"][oid]
    assert o.state == "live" and o.queue == 10.0
    s.on_trade(40 * MS, "X", 100.0, 9.0, -1)
    assert s.p("X").qty == 0
    s.on_trade(41 * MS, "X", 100.0, 2.0, -1)          # 1 left in the queue, then 1 for us
    assert s.p("X").qty == pytest.approx(1.0)
    s.on_trade(42 * MS, "X", 100.0, 5.0, -1)
    assert s.p("X").qty == pytest.approx(2.0) and oid not in s.book["X"]


def test_improving_the_price_puts_nobody_ahead():
    s, b = sx(), book()
    s.place(0, "X", -1, 1.0, 100.05, "post")
    s.advance(35 * MS, b)
    s.on_trade(36 * MS, "X", 100.05, 0.5, +1)
    assert s.p("X").qty == pytest.approx(-0.5)


def test_nothing_happens_before_the_order_arrives():
    s, b = sx(), book()
    s.place(0, "X", -1, 1.0, 100.05, "post")
    s.advance(30 * MS, b)
    s.on_trade(31 * MS, "X", 100.2, 5.0, +1)          # would be a trade through, but we are not there yet
    assert s.p("X").qty == 0


def test_post_only_that_would_cross_is_rejected_at_arrival():
    s = sx()
    s.place(0, "X", +1, 1.0, 100.0, "post")
    s.advance(35 * MS, book(bid=99.9, ask=100.0))     # the ask moved down to our price while we were in flight
    assert s.p("X").rejects == 1 and not s.book["X"]


def test_trade_through_fills_everything_at_our_price():
    s, b = sx(), book()
    s.place(0, "X", +1, 3.0, 100.0, "post")
    s.advance(35 * MS, b)
    s.on_trade(36 * MS, "X", 99.9, 0.1, -1)
    assert s.p("X").qty == pytest.approx(3.0)
    assert s.fills[-1][3] == 100.0 and s.fills[-1][5] is True


def test_deep_order_fills_only_on_a_trade_through():
    s, b = sx(), book()
    s.place(0, "X", +1, 1.0, 99.0, "post")
    s.advance(35 * MS, b)
    assert s.book["X"][1].queue is None
    s.on_trade(36 * MS, "X", 99.0, 50.0, -1)
    assert s.p("X").qty == 0
    s.on_trade(37 * MS, "X", 98.9, 0.1, -1)
    assert s.p("X").qty == 1.0


def test_cancel_takes_effect_on_arrival_and_earlier_fills_count():
    s, b = sx(), book()
    oid = s.place(0, "X", +1, 2.0, 100.05, "post")
    s.advance(35 * MS, b)
    s.cancel(40 * MS, oid)                            # arrives at 75 ms
    s.on_trade(50 * MS, "X", 100.05, 1.0, -1)
    s.advance(75 * MS, b)
    s.on_trade(80 * MS, "X", 100.05, 1.0, -1)
    assert s.p("X").qty == pytest.approx(1.0) and oid not in s.book["X"]


def test_ioc_fills_against_the_book_at_arrival():
    s = sx()
    s.place(0, "X", +1, 1.0, None, "ioc")
    s.advance(35 * MS, book(ask=101.0))
    assert s.fills[-1][3] == 101.0 and s.fills[-1][5] is False
    assert s.p("X").cash == pytest.approx(-101.0 * (1 + TAKER))


def test_ioc_with_limit_does_not_chase():
    s = sx()
    s.place(0, "X", +1, 1.0, 100.1, "ioc")
    s.advance(35 * MS, book(ask=100.3))
    assert s.p("X").qty == 0 and not s.book["X"]


def test_round_trip_pnl_and_fees():
    s, b = sx(), book()
    s.place(0, "X", +1, 1.0, 100.05, "post")
    s.advance(35 * MS, b)
    s.on_trade(36 * MS, "X", 100.05, 1.0, -1)
    s.place(40 * MS, "X", -1, 1.0, 100.08, "post")
    s.advance(75 * MS, b)
    s.on_trade(76 * MS, "X", 100.08, 1.0, +1)
    assert s.p("X").qty == pytest.approx(0.0)
    assert s.equity(b)["X"] == pytest.approx(0.03 - (100.05 + 100.08) * MAKER)


def test_opposite_best_reaching_our_price_fills():
    s, b = sx(), book()
    s.place(0, "X", +1, 1.0, 100.0, "post")
    s.advance(35 * MS, b)
    nb = Book(99.9, 5.0, 100.0, 5.0)
    s.on_book(40 * MS, "X", nb)
    assert s.p("X").qty == 1.0


def test_rate_limit():
    s = sx()
    ids = [s.place(i * MS, "X", +1, 1.0, 90.0, "post") for i in range(25)]
    assert sum(i is not None for i in ids) == 20 and s.p("X").rate_limited == 5


class Echo(Strategy):
    name = "echo"

    def __init__(self):
        super().__init__(["X"])
        self.seen = []

    def on_book(self, t, inst, b):
        self.seen.append(("B", t))
        if len(self.seen) == 1:
            self.sx.place(t, inst, +1, 1.0, b.bid + 0.05, "post", "probe")

    def on_fill(self, t, o, px, sz, maker):
        self.seen.append(("F", t, px))


def test_lab_routes_events_and_applies_latency():
    st = Echo()
    lab = Lab(CT, {"X": 0.01}, {"X": 1.0}, [st])
    lab.feed((0, "B", "X", 100.0, 10.0, 100.1, 10.0, 0))
    lab.feed((10 * MS, "T", "X", 100.05, 1.0, -1, 0.0, 0))      # before arrival: no fill
    lab.feed((40 * MS, "T", "X", 100.05, 1.0, -1, 0.0, 0))      # after arrival at 35 ms: fill
    assert [x[0] for x in st.seen] == ["B", "F"] and st.seen[1][1] == 40 * MS
    assert lab.summary()["echo"]["fills"] == 1


def test_wicknet_buys_the_wick_and_takes_profit_on_the_rebound():
    from moneymachine.mslab import strategies as S
    ct, tick = {"X": 1.0}, {"X": 0.01}
    meta = S.Meta(ct, tick, {"X": 1.0}, {"X": 1.0})
    wn = S.WickNet("wn", ["X"], meta, level=0.03, tp_frac=0.5, notional=100.0)
    lab = Lab(ct, tick, {"X": 1.0}, [wn])
    t = 0
    for k in range(700):                                   # 70 s of a quiet 100.00 / 100.02 book
        t = k * 100 * MS
        lab.feed((t, "B", "X", 100.0, 5.0, 100.02, 5.0, 0))
    bids = [o for o in wn.sx.open_orders("X") if o.side > 0]
    assert len(bids) == 1 and bids[0].px == pytest.approx(97.0)
    t += 50 * MS
    lab.feed((t, "T", "X", 96.5, 3.0, -1, 0.0, 0))         # wick trades through 97
    assert wn.sx.p("X").qty == pytest.approx(1.0)
    t += 50 * MS
    lab.feed((t, "B", "X", 96.5, 5.0, 96.6, 5.0, 0))       # TP (98.51) reaches the exchange as a deep resting sell
    t += 50 * MS
    lab.feed((t, "T", "X", 98.6, 1.0, 1, 0.0, 0))          # rebound trades through 98.51
    assert wn.sx.p("X").qty == pytest.approx(0.0)
    pnl = wn.sx.equity(lab.books)["X"]
    assert pnl == pytest.approx(98.51 - 97.0 - (97.0 + 98.51) * MAKER)     # TP = 97 + 0.5 x (100.01 - 97), rounded up


def test_deepquote_buys_an_okx_only_dip_and_exits_at_fair():
    from moneymachine.mslab import strategies as S
    ct, tick = {"X": 1.0}, {"X": 0.01}
    meta = S.Meta(ct, tick, {"X": 1.0}, {"X": 1.0})
    dq = S.DeepQuote("dq", ["X"], meta, d_bp=20, hold_s=30, notional=100.0)
    lab = Lab(ct, tick, {"X": 1.0}, [dq])
    t = 0
    for k in range(300):                                    # OKX and Binance both at 100.00 / 100.02
        t = k * 10 * MS
        lab.feed((t, "B", "X", 100.0, 5.0, 100.02, 5.0, 0))
        lab.feed((t + 1, "X", "X", 100.0, 5.0, 100.02, 5.0, 0))
    bids = [o for o in dq.sx.open_orders("X") if o.side > 0]
    assert len(bids) == 1 and bids[0].px == pytest.approx(99.80)       # floor(100.01 x 0.998 = 99.80998)
    t += 100 * MS
    lab.feed((t, "T", "X", 99.7, 2.0, -1, 0.0, 0))          # OKX-only dump prints through our bid
    assert dq.sx.p("X").qty == pytest.approx(1.0)
    t += 50 * MS
    lab.feed((t, "B", "X", 99.7, 5.0, 99.8, 5.0, 0))        # exit order (at fair, 100.01) arrives: deep resting sell
    t += 50 * MS
    lab.feed((t, "T", "X", 100.02, 1.0, 1, 0.0, 0))         # snaps back through it
    assert dq.sx.p("X").qty == pytest.approx(0.0)
    assert dq.sx.equity(lab.books)["X"] == pytest.approx(100.01 - 99.80 - (99.80 + 100.01) * MAKER)


def test_tick_rounding_is_float_safe():
    from moneymachine.mslab.strategies import ce, fl
    assert fl(100.01, 0.01) == 100.01 and ce(100.01, 0.01) == 100.01
    assert fl(0.30000000000000004, 0.1) == 0.3 and ce(0.29999999999999993, 0.1) == 0.3
    assert fl(99.80998, 0.01) == 99.80 and ce(99.80002, 0.01) == 99.81


def _funding_lab(strats):
    ct, tick = {"X": 1.0}, {"X": 0.01}
    return Lab(ct, tick, {"X": 1.0}, strats)


def test_settlement_charges_open_positions_only():
    st = Echo()
    lab = _funding_lab([st])
    lab.feed((0, "B", "X", 100.0, 10.0, 100.1, 10.0, 0))     # Echo posts a probe bid at 100.05
    lab.feed((40 * MS, "T", "X", 100.05, 1.0, -1, 0.0, 0))    # filled: long 1
    lab.feed((50 * MS, "F", "X", -0.004, 1000.0, 5000.0, 0.0, 0))   # rate -0.4% for the settlement at t = 1 s
    lab.feed((999 * MS, "B", "X", 100.0, 10.0, 100.1, 10.0, 0))
    assert st.sx.p("X").funding == 0
    lab.feed((1001 * MS, "B", "X", 100.0, 10.0, 100.1, 10.0, 0))
    assert st.sx.p("X").funding == pytest.approx(1.0 * 100.05 * 0.004)     # longs receive when the rate is negative
    lab.feed((1002 * MS, "F", "X", -0.003, 5000.0, 9000.0, 0.0, 0))  # next period's push: no second charge
    lab.feed((1003 * MS, "B", "X", 100.0, 10.0, 100.1, 10.0, 0))
    assert st.sx.p("X").funding == pytest.approx(1.0 * 100.05 * 0.004)


def test_funding_payer_enters_after_settlement_and_pays_nothing():
    from moneymachine.mslab import strategies as S
    meta = S.Meta({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, {"X": 1.0})
    fp = S.FundingPayer("fp", ["X"], meta, min_abs=0.003, delay_s=0.2, hold_s=60, notional=100.0)
    lab = _funding_lab([fp])
    lab.feed((0, "F", "X", -0.005, 1000.0, 5000.0, 0.0, 0))
    for k in range(1, 40):                                     # quiet book through the settlement at 1 s
        lab.feed((k * 50 * MS, "B", "X", 100.0, 10.0, 100.02, 10.0, 0))
    assert fp.sx.p("X").qty == pytest.approx(-1.0)             # rate < 0: shorts paid, so the payer side is short
    assert fp.sx.p("X").funding == 0
    f = [x for x in fp.sx.fills if x[6] == "fp_in"][0]
    assert f[0] >= 1_200 * MS and f[3] == 100.0                 # after T + 0.2 s, sold at the bid
    for k in range(40, 1400):
        lab.feed((k * 50 * MS, "B", "X", 99.5, 10.0, 99.52, 10.0, 0))
    assert fp.sx.p("X").qty == pytest.approx(0.0)
    assert fp.sx.equity(lab.books)["X"] == pytest.approx((100.0 - 99.52) - (100.0 + 99.52) * TAKER)


def test_funding_receiver_collects_and_leaves_after_settlement():
    from moneymachine.mslab import strategies as S
    meta = S.Meta({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, {"X": 1.0})
    fr = S.FundingReceiver("fr", ["X"], meta, min_abs=0.003, lead_s=2.0, exit_s=0.5, notional=100.0)
    lab = _funding_lab([fr])
    lab.feed((0, "F", "X", -0.005, 3000.0, 7000.0, 0.0, 0))   # settlement at 3 s
    for k in range(1, 100):
        lab.feed((k * 50 * MS, "B", "X", 100.0, 10.0, 100.02, 10.0, 0))
    assert fr.sx.p("X").qty == pytest.approx(0.0)
    assert fr.sx.p("X").funding == pytest.approx(1.0 * 100.01 * 0.005)
    ins = [x for x in fr.sx.fills if x[6] == "fr_in"]
    outs = [x for x in fr.sx.fills if x[6] == "fr_out"]
    assert ins[0][2] == 1 and ins[0][0] < 3000 * MS <= outs[0][0]


class Shot(Strategy):
    """IOC market orders at fixed times; records when settlements reach it."""
    name = "shot"

    def __init__(self, plan):
        super().__init__(["X"])
        self.plan = list(plan)                                  # (t_ns, side, size)
        self.settled_at = []

    def on_timer(self, t):
        while self.plan and t >= self.plan[0][0]:
            _, side, sz = self.plan.pop(0)
            self.sx.place(t, "X", side, sz, None, "ioc", "shot")

    def on_settled(self, t, inst, rate, t_settle_ms):
        self.settled_at.append(t_settle_ms)


def _run_settlement(snapshot, plan, burst_at_ms=300, burst=True):
    """Settlement at T = 1 s with rate -0.5% (shorts pay longs, receivers = longs leave by selling).
    Quiet small trades before T, then (optionally) a burst of sells worth $2,000 at T + burst_at_ms."""
    st = Shot(plan)
    lab = Lab({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, [st], snapshot=snapshot)
    lab.feed((0, "F", "X", -0.005, 1000.0, 5000.0, 0.0, 0))
    for k in range(1, 80):                                      # 0..4 s, one book update and one tiny trade per 50 ms
        t = k * 50 * MS
        lab.feed((t, "B", "X", 100.0, 10.0, 100.02, 10.0, 0))
        lab.feed((t + MS, "T", "X", 100.0, 0.1, 1 if k % 2 else -1, 0.0, 0))
        if burst and t == (1000 + burst_at_ms) * MS:
            for j in range(4):
                lab.feed((t + (2 + j) * MS, "T", "X", 100.0, 5.0, -1, 0.0, 0))
    return st


def test_flow_snapshot_a_payer_entering_before_the_burst_pays():
    plan = [(1050 * MS, -1, 1.0)]                               # short (the paying side) 50 ms after T
    flow = _run_settlement("flow", plan)
    assert flow.sx.p("X").qty == pytest.approx(-1.0)
    assert flow.sx.p("X").funding == pytest.approx(-1.0 * 100.01 * 0.005)
    assert flow.settled_at and 1300 <= flow.settled_at[0] < 1360    # charged at the burst, not at T
    at_t = _run_settlement("T", plan)
    assert at_t.sx.p("X").funding == 0 and at_t.settled_at == [1000]


def test_flow_snapshot_a_receiver_leaving_before_the_burst_forfeits():
    plan = [(500 * MS, +1, 1.0), (1050 * MS, -1, 1.0)]          # long before T, out 50 ms after T
    flow = _run_settlement("flow", plan)
    assert flow.sx.p("X").qty == pytest.approx(0.0) and flow.sx.p("X").funding == 0
    at_t = _run_settlement("T", plan)
    assert at_t.sx.p("X").funding == pytest.approx(1.0 * 100.01 * 0.005)


def test_flow_snapshot_falls_back_two_seconds_after_T():
    st = _run_settlement("flow", [(500 * MS, +1, 1.0)], burst=False)
    assert st.settled_at and 3000 <= st.settled_at[0] <= 3101
    assert st.sx.p("X").funding == pytest.approx(1.0 * 100.01 * 0.005)


def test_flow_payer_with_no_delay_enters_on_the_burst():
    from moneymachine.mslab import strategies as S
    meta = S.Meta({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, {"X": 1.0})
    fp = S.FundingPayer("fs", ["X"], meta, min_abs=0.003, delay_s=0.0, hold_s=60, notional=100.0)
    lab = Lab({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, [fp], snapshot="flow")
    lab.feed((0, "F", "X", -0.005, 1000.0, 5000.0, 0.0, 0))
    for k in range(1, 60):
        t = k * 50 * MS
        lab.feed((t, "B", "X", 100.0, 10.0, 100.02, 10.0, 0))
        lab.feed((t + MS, "T", "X", 100.0, 0.1, 1 if k % 2 else -1, 0.0, 0))
        if t == 1300 * MS:
            for j in range(4):
                lab.feed((t + (2 + j) * MS, "T", "X", 100.0, 5.0, -1, 0.0, 0))
    f = [x for x in fp.sx.fills if x[6] == "fp_in"]
    assert f and 1300 * MS < f[0][0] < 1400 * MS                # the order went out on the burst, filled ~35 ms later
    assert fp.sx.p("X").qty == pytest.approx(-1.0) and fp.sx.p("X").funding == 0


def test_funding_window_is_flat_before_the_settlement():
    from moneymachine.mslab import strategies as S
    meta = S.Meta({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, {"X": 1.0})
    fw = S.FundingWindow("fw", ["X"], meta, side="pay", min_abs=0.003, start_s=-2.0, end_s=-0.5, notional=100.0)
    lab = Lab({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, [fw])
    lab.feed((0, "F", "X", -0.005, 3000.0, 7000.0, 0.0, 0))   # settlement at 3 s; rate < 0: shorts pay
    for k in range(1, 100):
        lab.feed((k * 50 * MS, "B", "X", 100.0, 10.0, 100.02, 10.0, 0))
    ins = [x for x in fw.sx.fills if x[6] == "fw_in"]
    outs = [x for x in fw.sx.fills if x[6] == "fw_out"]
    assert ins and ins[0][2] == -1 and 1000 * MS <= ins[0][0] < 1200 * MS
    assert outs and 2500 * MS <= outs[0][0] < 3000 * MS
    assert fw.sx.p("X").qty == pytest.approx(0.0) and fw.sx.p("X").funding == 0


def _bfade_run(strat_kw, okx_settles_at_T=False, rate=-0.005):
    """Binance settles X at T = 5 s with `rate`; OKX settles at 3600 s (or at T too). Books every 50 ms to 70 s."""
    from moneymachine.mslab import strategies as S
    meta = S.Meta({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, {"X": 1.0})
    bf = S.BinanceFade("bf", ["X"], meta, notional=100.0, **strat_kw)
    lab = Lab({"X": 1.0}, {"X": 0.01}, {"X": 1.0}, [bf])
    okx_T = 5000.0 if okx_settles_at_T else 3_600_000.0
    evs = [(0, "F", "X", -0.0001, okx_T, okx_T + 3_600_000, 0.0, 0),
           (1 * MS, "Y", "X", rate, 5000.0, 100.0, 0.0, 0),
           (4000 * MS + 1, "Y", "X", rate, 5000.0, 100.0, 0.0, 0),
           (5200 * MS + 1, "Y", "X", -0.001, 3_605_000.0, 100.0, 0.0, 0)]      # after T: next settlement's estimate
    evs += [(k * 50 * MS, "B", "X", 100.0, 10.0, 100.02, 10.0, 0) for k in range(1, 1400)]
    for ev in sorted(evs, key=lambda e: e[0]):
        lab.feed(ev)
    ins = [x for x in bf.sx.fills if x[6] == "bf_in"]
    outs = [x for x in bf.sx.fills if x[6] == "bf_out"]
    return bf, ins, outs


def test_binance_fade_takes_the_receiver_side_after_a_binance_only_settlement():
    bf, ins, outs = _bfade_run({"side": "recv", "min_abs": 0.003, "delay_s": 1.0, "exit_s": 60.0})
    assert len(ins) == 1 and ins[0][2] == 1                       # rate < 0: shorts paid, longs received -> long
    assert 6000 * MS <= ins[0][0] < 6200 * MS                      # sent at T + 1 s, arrives 35 ms later
    assert len(outs) == 1 and 65000 * MS <= outs[0][0] < 65200 * MS
    assert bf.sx.p("X").qty == pytest.approx(0.0)


def test_binance_fade_skips_when_okx_settles_too_or_the_rate_is_out_of_band():
    _, ins, _ = _bfade_run({"side": "recv", "min_abs": 0.003}, okx_settles_at_T=True)
    assert not ins
    _, ins, _ = _bfade_run({"side": "recv", "min_abs": 0.003}, rate=-0.0025)
    assert not ins
    _, ins, _ = _bfade_run({"side": "recv", "min_abs": 0.002, "max_abs": 0.003}, rate=-0.0025)
    assert len(ins) == 1
    _, ins, _ = _bfade_run({"side": "recv", "min_abs": 0.002, "max_abs": 0.003}, rate=-0.005)
    assert not ins


def test_binance_follow_takes_the_payer_side_and_leaves_at_half_a_second():
    bf, ins, outs = _bfade_run({"side": "pay", "min_abs": 0.003, "delay_s": 0.1, "exit_s": 0.5}, rate=0.004)
    assert len(ins) == 1 and ins[0][2] == 1                       # rate > 0: longs paid -> payer side is long
    assert 5100 * MS <= ins[0][0] < 5250 * MS
    assert len(outs) == 1 and 5500 * MS <= outs[0][0] < 5650 * MS


def test_watcher_tails_telegram_web_posts_as_feed_clwweb(tmp_path):
    """tg_web.py run writes posts to a file; the watcher turns an Upbit listing post into a first listing record
    (kind up_list_tg, the channel's detection time), writes it before the OKX tickers, and skips heartbeats."""
    import asyncio
    import json
    import time
    from moneymachine.mslab.ann_watch import Watch

    feed = tmp_path / "tgweb.jsonl"                       # created only after the tail starts: read from byte 0

    async def fake_ticker(inst):
        return {"inst": inst, "last": 1.0}

    async def go():
        w = Watch(str(tmp_path))
        w.okx_perps = {"AAA-USDT-SWAP"}
        w.ticker = fake_ticker
        task = asyncio.create_task(w.tail_tgweb("clwweb", "CLWfeed", str(feed)))
        await asyncio.sleep(0.1)
        now = time.time() * 1000
        with open(feed, "a") as f:
            f.write(json.dumps({"type": "hb", "posts": 0, "state": "logged_in"}) + "\n")
            f.write(json.dumps({"type": "sample", "recv_ms": now, "mid": "4294967528", "date": now - 9e7,
                                "text": "UPBIT Listing Notice – $OLD"}) + "\n")
            f.write(json.dumps({"type": "post", "recv_ms": now, "mid": str(2**32 + 234), "date": now,
                                "text": "UPBIT Listing Notice – $AAA, $BBB\nDetected (UTC): 2026-12-19T02:30:05.940503Z"}) + "\n")
        await asyncio.sleep(0.6)
        task.cancel()
        await w.okx.aclose()
        rows = [json.loads(x) for x in open(tmp_path / "seen.jsonl")]
        assert rows[0]["key"] == "clwweb" and rows[0]["kind"] == "up_list_tg" and rows[0]["first_of_keys"] is True
        assert rows[0]["coins"] == ["AAA", "BBB"] and rows[0]["okx"] == ["AAA-USDT-SWAP"] and rows[0]["id"] == "clwweb-234"
        assert rows[0]["feed_web_mid"] == str(2**32 + 234)
        assert abs(rows[0]["seen_ms"] - now) < 1 and rows[0]["feed_detected_ms"] == 1797647405940.503
        assert rows[1]["type"] == "tickers" and "seen_ms" not in rows[1] and rows[1]["tickers"][0]["inst"] == "AAA-USDT-SWAP"
        assert len(rows) == 2
    asyncio.run(go())


def test_web_k_message_id_maps_to_the_channel_post():
    from moneymachine.mslab.tg_web import channel_post
    assert channel_post("4294967528") == 232 and channel_post(233) == 233 and channel_post("x") is None


def test_watcher_reads_bithumb_and_binance_listing_posts_as_their_own_events(tmp_path):
    """Channel posts of other exchanges -> bt_list_tg / bn_list_spot_tg / bn_list_perp_tg records. 'first' is kept per
    exchange: a Bithumb or Binance notice about a coin never makes an Upbit listing of that coin 'not first' (the live
    follower enters only on first). Delistings, USDC-only perps and TradFi contracts give no record."""
    import asyncio
    import json
    import time
    from moneymachine.mslab.ann_watch import Watch, other_listing

    det = "\n\nDetected (UTC): 2026-12-19T02:30:05.940503Z (µs precision)"
    perp = "BINANCE Listing Announcement – $AAA\n\nBinance Futures Will Launch USDⓈ-Margined AAAUSDT Perpetual Contract"
    assert other_listing("BITHUMB", "listing notice", "$AAA (BTC)", "", ["AAA"]) == (None, [])
    assert other_listing("BINANCE", "listing announcement", "", perp + det, ["AAA"]) == ("bn_list_perp_tg", ["AAA"])
    assert other_listing("BINANCE", "listing announcement", "", "BINANCE Listing Announcement – $1000CAT\n\nBinance "
                         "Futures Will Launch USDⓈ-Margined 1000CATUSDT Perpetual Contract" + det,
                         ["1000CAT"]) == ("bn_list_perp_tg", ["CAT"])
    assert other_listing("BINANCE", "listing announcement", "",
                         "BINANCE Listing Announcement – $AAA\n\nBinance Futures Will Launch USDBRLUSDT USDⓈ-Margined "
                         "TradFi Perpetual Contract" + det, ["AAA"]) == (None, [])

    async def fake_ticker(inst):
        return {"inst": inst, "last": 1.0}

    async def go():
        w = Watch(str(tmp_path))
        w.okx_perps = {"AAA-USDT-SWAP"}
        w.ticker = fake_ticker
        posts = ["BITHUMB Listing Notice – $AAA" + det,
                 "BINANCE Listing Announcement – $AAA\n\nBinance Will List Aaa (AAA) with Seed Tag Applied" + det,
                 perp + " (2026-12-19)" + det,
                 "BINANCE Listing Announcement – $HYPE, $TRX\n\nBinance Futures Will Launch USDⓈ-Margined HYPEUSDC "
                 "and TRXUSDC Perpetual Contracts (2026-11-11)" + det,
                 "BINANCE Delisting Announcement – $ZZZ\n\nBinance Will Delist ZZZ on 2026-12-30" + det,
                 "UPBIT Listing Notice – $AAA" + det,
                 "BITHUMB Listing Notice – $AAA" + det]               # the same Bithumb event again: not first
        for pid, text in enumerate(posts, 1):
            await w.on_tg_text("clwtg", "CLWfeed", pid, text, None, time.time(), {})
        await w.okx.aclose()
        rows = [json.loads(x) for x in open(tmp_path / "seen.jsonl")]
        got = [(r["id"], r["kind"], r["coins"], r["first_of_keys"]) for r in rows if "seen_ms" in r]
        assert got == [("clwtg-1", "bt_list_tg", ["AAA"], True), ("clwtg-2", "bn_list_spot_tg", ["AAA"], True),
                       ("clwtg-3", "bn_list_perp_tg", ["AAA"], True), ("clwtg-6", "up_list_tg", ["AAA"], True),
                       ("clwtg-7", "bt_list_tg", ["AAA"], False)]
        assert all(r["feed_detected_ms"] == 1797647405940.503 for r in rows if "seen_ms" in r)
    asyncio.run(go())


def test_cryptolisting_messages_become_the_followers_kinds_and_nothing_else():
    """clw_parse: the channel's population, read from the exchange's own title. Redacted (SpeedTrial), service and
    unknown messages, delistings, Will Add, USDC-only and TradFi perps, BTC-market Bithumb listings give nothing."""
    from moneymachine.mslab.ann_watch import clw_parse
    base = {"type": "announcement", "detectedTimestampUs": 1797680000000000, "dispatchTimestampUs": 1797680000001000,
            "abnormalDetectionLatency": False}
    up = {**base, "publisher": "upbit", "listingType": "spot_listing", "ticker": "BICO,BMT", "markets": "KRW,USDT",
          "title": "[거래] 비코(BICO), 비트마트(BMT) KRW, USDT 마켓 디지털 자산 추가"}
    title, coins, x = clw_parse(up)
    assert coins == ["BICO", "BMT"] and x["kind_hint"] == "up_list_krw" and x["detected_us"] == 1797680000000000
    assert clw_parse({**up, "markets": "BTC,USDT"})[2]["kind_hint"] == "up_list_other"
    assert clw_parse({k: v for k, v in up.items() if k != "markets"})[2]["kind_hint"] == "up_list_tg"
    assert clw_parse({**up, "ticker": "", "title": "Upgrade your plan to see this announcement"}) is None
    assert clw_parse({**up, "listingType": "spot_delisting"}) is None
    bt = {**base, "publisher": "bithumb", "listingType": "spot_listing", "ticker": "IO",
          "title": "[마켓 추가] 아이오넷(IO) 원화 마켓 추가"}
    assert clw_parse(bt)[1:] == (["IO"], {**clw_parse(bt)[2], "kind_hint": "bt_list_tg"})
    assert clw_parse({**bt, "title": "[마켓 추가] 아이오넷(IO) BTC 마켓 추가"}) is None
    assert clw_parse({**bt, "ticker": "IO,ZZZ"})[1] == ["IO"]           # a coin the title does not name is dropped
    bn = {**base, "publisher": "binance", "listingType": "spot_listing", "ticker": "AAA",
          "title": "Binance Will List Aaa (AAA) with Seed Tag Applied"}
    assert clw_parse(bn)[1] == ["AAA"] and clw_parse(bn)[2]["kind_hint"] == "bn_list_spot_tg"
    assert clw_parse({**bn, "title": "Binance Will Add Aaa (AAA) on Earn, Buy Crypto, Convert & Margin"}) is None
    fut = {**base, "publisher": "binance", "listingType": "futures_listing", "ticker": "1000CAT",
           "title": "Binance Futures Will Launch USDⓈ-Margined 1000CATUSDT Perpetual Contract (2026-12-19)"}
    assert clw_parse(fut)[1] == ["CAT"] and clw_parse(fut)[2]["kind_hint"] == "bn_list_perp_tg"
    assert clw_parse({**fut, "ticker": "HYPE,TRX", "title": "Binance Futures Will Launch USDⓈ-Margined HYPEUSDC "
                      "and TRXUSDC Perpetual Contracts"}) is None
    assert clw_parse({**fut, "ticker": "USDBRL", "title": "Binance Futures Will Launch USDBRLUSDT USDⓈ-Margined "
                      "TradFi Perpetual Contract"}) is None
    for other in ({"type": "welcome", "tier": "FreeDelayed"}, {"type": "heartbeat", "timestampNs": 1},
                  {"type": "changelog", "id": 1, "title": "New field"}, {**bn, "type": "test_announcement"},
                  {**bn, "type": "announcement_v2"}, {**bn, "publisher": "robinhood", "listingType": "cex_listing"},
                  "not a dict"):
        assert clw_parse(other) is None


def test_relay_hands_the_follower_real_listings_only(tmp_path):
    """A local server plays CryptoListing (binary frames): welcome, changelog, heartbeat, a redacted announcement, an
    Upbit KRW listing, and one whose ticker disagrees with its title. Only the listing is a first record, with the
    relay's detection time as the follower reads it; the mismatch claims nothing; the channel's later post of the
    same coins is not first; every frame is in feeds.jsonl; the key goes in the header."""
    import asyncio
    import json
    import time
    from websockets.asyncio.server import serve
    from moneymachine.listing.rules import parse_seen
    from moneymachine.mslab.ann_watch import Watch, clw_parse

    now_us = int(time.time() * 1e6)
    up = {"type": "announcement", "publisher": "upbit", "listingType": "spot_listing", "abnormalDetectionLatency": False}
    msgs = [{"type": "welcome", "tier": "FreeDelayed", "expiresInSecs": 2592000},
            {"type": "changelog", "id": 3, "title": "New optional field"},
            {"type": "heartbeat", "timestampNs": now_us * 1000},
            {**up, "ticker": "", "title": "Upgrade your plan", "markets": "KRW", "detectedTimestampUs": now_us},
            {**up, "ticker": "AAA", "title": "에이(AAA) 신규 거래지원 안내 (KRW, BTC 마켓)", "markets": "KRW,BTC",
             "detectedTimestampUs": now_us - 250_000, "dispatchTimestampUs": now_us - 5_000},
            {**up, "ticker": "CCC", "title": "디(DDD), 씨(CCC) 신규 거래지원 안내 (KRW 마켓)", "markets": "KRW",
             "detectedTimestampUs": now_us}]
    keys = []

    async def handler(ws):
        keys.append(ws.request.headers.get("X-API-Key"))
        for m in msgs:
            await ws.send(json.dumps(m, ensure_ascii=False).encode())
        await asyncio.sleep(5)

    async def fake_ticker(inst):
        return {"inst": inst, "last": 1.0}

    async def go():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            w = Watch(str(tmp_path))
            w.okx_perps = {"AAA-USDT-SWAP", "CCC-USDT-SWAP", "DDD-USDT-SWAP"}
            w.ticker = fake_ticker
            task = asyncio.create_task(w.relay("clw", f"ws://127.0.0.1:{port}", {"X-API-Key": "dsk_test"}, None,
                                               clw_parse, ping=None))
            await asyncio.sleep(0.8)
            await w.on_tg_text("clwtg", "CLWfeed", 9, "UPBIT Listing Notice – $AAA\n\nDetected (UTC): "
                               "2026-12-19T02:30:05.940503Z", None, time.time(), {})
            task.cancel()
            await w.okx.aclose()
    asyncio.run(go())
    rows = [r for r in (json.loads(x) for x in open(tmp_path / "seen.jsonl")) if "seen_ms" in r]
    assert keys == ["dsk_test"]
    assert [(r["key"], r["kind"], r["coins"], r["first_of_keys"]) for r in rows] == [
        ("clw", "up_list_krw", ["AAA"], True), ("clw", "up_list_krw", ["CCC"], False), ("clwtg", "up_list_tg", ["AAA"], False)]
    assert rows[0]["okx"] == ["AAA-USDT-SWAP"] and rows[1]["coin_mismatch"] == ["CCC", "DDD"] and "okx" not in rows[1]
    rec = parse_seen(rows[0])
    assert rec.detected_ms == (now_us - 250_000) / 1000 and rec.stated_ms is None and 0.2 < rec.detect_delay_s < 1.5
    assert len([r for r in (json.loads(x) for x in open(tmp_path / "feeds.jsonl")) if r["src"] == "clw"]) == len(msgs)


def test_upbit_notice_list_goes_quiet_after_a_429_until_it_is_answered(tmp_path, monkeypatch):
    """After HTTP 429 the poller sends nothing for PAUSE_S[0], then PAUSE_S[1] after a second 429, and goes back to
    its period once a request is answered (Upbit's blocks last ~30 min whatever we do: probing them is noise)."""
    import asyncio
    import time
    import httpx
    from moneymachine.mslab import ann_watch as A

    calls = []

    def handler(request):
        calls.append(time.time())
        if len(calls) in (2, 3):
            return httpx.Response(429)
        return httpx.Response(200, json={"data": {"notices": []}}, headers={"cf-cache-status": "HIT"})

    real = httpx.AsyncClient
    monkeypatch.setattr(A.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(A, "PAUSE_S", (0.3, 0.6))

    async def go():
        w = A.Watch(str(tmp_path))
        task = asyncio.create_task(w.poll("up_trade", "https://upbit.test/list", {}, 0.05))
        await asyncio.sleep(1.6)
        task.cancel()
        await w.okx.aclose()
    asyncio.run(go())
    gaps = [b - a for a, b in zip(calls, calls[1:])]
    assert 0.28 <= gaps[1] < 0.45 and 0.55 <= gaps[2] < 0.75 and len(gaps) > 6 and max(gaps[3:]) < 0.15


def test_old_notices_upbit_shows_again_are_not_new(tmp_path, monkeypatch):
    """2026-12-20 19:02 UTC one answer of Upbit's list held notices from 11-19..11-27. A notice missing at start whose
    stated time is more than OLD_S back is logged as OLD and never written as a new notice; a fresh one still is."""
    import asyncio
    import datetime as dt
    import json
    import time
    import httpx
    from moneymachine.mslab import ann_watch as A

    kst = dt.timezone(dt.timedelta(hours=9))
    now = time.time()

    def notice(i, t):
        iso = dt.datetime.fromtimestamp(t, kst).isoformat()
        return {"id": i, "title": f"공지 {i}", "category": "거래", "listed_at": iso, "first_listed_at": iso}

    pages = [[notice(100, now - 3600)], [notice(100, now - 3600), notice(90, now - 24 * 86400)],
             [notice(101, now), notice(100, now - 3600), notice(90, now - 24 * 86400)]]
    calls = []

    def handler(request):
        page = pages[min(len(calls), len(pages) - 1)]
        calls.append(1)
        return httpx.Response(200, json={"data": {"notices": page}}, headers={"cf-cache-status": "HIT"})

    real = httpx.AsyncClient
    monkeypatch.setattr(A.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def go():
        w = A.Watch(str(tmp_path))
        task = asyncio.create_task(w.poll("up_trade", "https://upbit.test/list", {}, 0.05))
        await asyncio.sleep(0.4)
        task.cancel()
        await w.okx.aclose()
    asyncio.run(go())
    assert len(calls) >= 3
    new = [json.loads(x) for x in open(tmp_path / "seen.jsonl") if '"stated_ms"' in x]
    assert [r["id"] for r in new] == [101]


def test_bithumb_probe_times_new_notices_and_goes_quiet_when_refused(tmp_path, monkeypatch):
    """Notices present at start are not new; a later one is timed against its stated KST second; HTTP 429 = silence."""
    import datetime as dt
    import json
    import time
    import httpx
    from moneymachine.mslab import bithumb_probe as B

    def row(i, t):
        return {"pc_url": f"u{i}", "title": f"t{i}", "categories": ["거래지원추가"],
                "published_at": dt.datetime.fromtimestamp(t, B.KST).strftime("%Y-%m-%d %H:%M:%S")}

    now, calls = time.time(), []

    def handler(request):
        calls.append(time.time())
        if len(calls) == 3:
            return httpx.Response(429)
        return httpx.Response(200, json=[row(1, now - 9e4)] if len(calls) == 1 else [row(2, now), row(1, now - 9e4)])

    monkeypatch.setattr(B, "PAUSE_S", (0.3,))
    tot = B.run(str(tmp_path), 0.7, httpx.Client(transport=httpx.MockTransport(handler)), period=0.05)
    new = [json.loads(x) for x in open(tmp_path / "notices.jsonl")]
    assert [n["url"] for n in new] == ["u2"] and -1 < new[0]["delay_ms"] < 2000
    assert tot["refused"] == 1 and tot["new"] == 1 and tot["err"] == 0 and calls[3] - calls[2] >= 0.28


def test_an_odd_upbit_answer_costs_one_poll_not_the_watcher(tmp_path, monkeypatch):
    """2026-12-23/24 the watcher died 7 times. An HTTP 200 with null data, null notices, a list, or a notice without a
    title is noted in anomalies.jsonl; the poller goes on, reads the good notice of the same page, and reads the bad
    one again once it is complete."""
    import asyncio
    import datetime as dt
    import json
    import time
    import httpx
    from moneymachine.mslab import ann_watch as A

    iso = dt.datetime.fromtimestamp(time.time(), dt.timezone(dt.timedelta(hours=9))).isoformat()

    def notice(i, title):
        return {"id": i, "title": title, "category": "거래", "listed_at": iso, "first_listed_at": iso}

    ok = {"data": {"notices": [notice(1, "공지 1")]}}
    pages = [ok, {"success": False, "data": None}, {"data": {"notices": None}}, [],
             {"data": {"notices": [notice(3, None), notice(2, "공지 2"), notice(1, "공지 1")]}},
             {"data": {"notices": [notice(3, "공지 3"), notice(2, "공지 2"), notice(1, "공지 1")]}}]
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=pages[min(len(calls), len(pages)) - 1])

    real = httpx.AsyncClient
    monkeypatch.setattr(A.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def go():
        w = A.Watch(str(tmp_path))
        task = asyncio.create_task(w.poll("up_trade", "https://upbit.test/list", {}, 0.03))
        await asyncio.sleep(0.5)
        assert not task.done()
        task.cancel()
        await w.okx.aclose()
    asyncio.run(go())
    new = [json.loads(x)["id"] for x in open(tmp_path / "seen.jsonl") if '"stated_ms"' in x]
    odd = [json.loads(x) for x in open(tmp_path / "anomalies.jsonl")]
    assert new == [2, 3] and len(calls) > len(pages)
    assert len(odd) == 4 and all(o["key"] == "up_trade" and o["status"] == 200 for o in odd) and '"data":null' in odd[0]["body"].replace(" ", "")


def test_a_failing_source_is_restarted_alone(tmp_path):
    import asyncio
    import json
    from moneymachine.mslab import ann_watch as A
    n = {"bad": 0, "good": 0}

    async def bad():
        n["bad"] += 1
        raise RuntimeError("boom")

    async def good():
        while True:
            n["good"] += 1
            await asyncio.sleep(0.05)

    async def go():
        w = A.Watch(str(tmp_path))
        t = asyncio.gather(w.keep("bad", bad), w.keep("good", good))
        await asyncio.sleep(1.3)
        t.cancel()
        await w.okx.aclose()
    asyncio.run(go())
    assert n["bad"] == 2 and n["good"] > 15
    assert [json.loads(x)["error"] for x in open(tmp_path / "anomalies.jsonl")] == ["RuntimeError: boom"]
