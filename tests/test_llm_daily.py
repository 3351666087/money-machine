import numpy as np
import pandas as pd

from moneymachine.ml import llm_daily as L

DAY = L.DAY


def fake(days=200, seed=0):
    rng = np.random.default_rng(seed)
    t0 = int(pd.Timestamp("2025-01-01", tz="UTC").value // 10**6)
    idx = pd.Index([t0 + i * DAY for i in range(days)])
    px = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, days))) for c in ("BTC", "ETH")}, index=idx)
    fund = pd.DataFrame(0.0001, index=idx, columns=px.columns)
    dvol = pd.DataFrame(0.5, index=idx, columns=px.columns)
    adv = pd.DataFrame(1e10, index=idx, columns=px.columns)
    return {"px": px, "fund": fund, "dvol": dvol, "adv": adv, "days": idx}


def test_state_uses_nothing_after_the_decision():
    d = fake()
    t = int(d["days"][150])
    news = pd.DataFrame({"day": [pd.Timestamp(t - DAY, unit="ms").strftime("%Y%m%d"),
                                 pd.Timestamp(t, unit="ms").strftime("%Y%m%d")],
                         "seendate": ["x", "y"], "domain": ["a.com", "b.com"], "title": ["yesterday", "today"], "url": ["", ""]})
    s1 = L.state(d, t, {"BTC": 0.0, "ETH": 0.0}, [], news)
    d2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in d.items()}
    for k in ("px", "fund", "dvol"):
        d2[k].loc[d2[k].index > t] *= 3                # change the future
    d2["fund"].loc[t] = 9.0                           # funding settled during day t is not known at t
    s2 = L.state(d2, t, {"BTC": 0.0, "ETH": 0.0}, [], news)
    assert s1 == s2
    assert s1["headlines_previous_day"] == ["[a.com] yesterday"]
    assert "headlines_previous_day" not in L.state(d, t, {"BTC": 0.0, "ETH": 0.0}, [], None)


def test_parse_bounds():
    assert L.parse('{"BTC": 0.5, "ETH": -0.5, "reason": "x"}')["ok"]
    assert not L.parse('{"BTC": 0.6, "ETH": 0}')["ok"]
    assert not L.parse('{"BTC": 0.5, "ETH": 0.51}')["ok"]
    assert not L.parse("not json")["ok"]
    assert L.parse('{"BTC": 0}')["weights"] == {"BTC": 0.0, "ETH": 0.0}


def test_execute_constant_weights_matches_hand_calculation():
    d = fake()
    days = d["days"][10:20]
    W = pd.DataFrame({"BTC": 0.5, "ETH": -0.5}, index=days)
    ex = L.execute(d, W)
    r = d["px"].shift(-1) / d["px"] - 1
    t0 = days[0]
    first_cost = ex.loc[t0, "cost"]
    assert first_cost > 0 and ex["cost"].iloc[1:].max() < first_cost      # only drift trades after day 1
    expect = 0.5 * r.loc[t0, "BTC"] - 0.5 * r.loc[t0, "ETH"] - 0.5 * 0.0001 + 0.5 * 0.0001 - first_cost
    assert abs(ex.loc[t0, "net"] - expect) < 1e-12


def test_optcond_never_sells_when_conditions_fail(monkeypatch):
    from moneymachine.ml import multi as M
    from moneymachine.ml import optcond as O

    d = fake(days=400)
    d["spot"] = d["px"]
    t0 = int(d["days"][0])
    d["lend"] = {"USDT": pd.DataFrame({"lendingRate": 0.02, "rate": 0.03}, index=d["days"])}
    d["px"].loc[:] = np.linspace(200, 100, len(d["px"]))[:, None]       # steady fall: trend never long
    monkeypatch.setattr(M, "START", int(d["days"][150]))
    monkeypatch.setattr(M, "END", int(d["days"][-2]))
    r = O.cond_short_put(d)
    assert (r["idle"] == 1.0).all() and r["net"].abs().max() == 0.0
    r2 = O.cond_short_put(d, use_trend=False, use_iv=False)
    assert (r2["idle"] < 1.0).any()


def test_news_windows_split_at_cap_and_keep_day_order(tmp_path):
    from moneymachine.ml import news as Nw

    calls = []

    def fake_query(a, b, http):
        calls.append((a.strftime("%m%d"), b.strftime("%m%d")))
        if len(calls) == 1:
            return None                                                  # refused once
        days = [d.strftime("%Y%m%d") for d in pd.date_range(a, b, freq="D")][::-1]
        n = 300 if (b - a).days >= 3 else 2                              # a long window hits the cap
        out = []
        for d in days:
            if d.endswith("03"):
                continue                                                 # a day without articles
            out += [{"day": d, "seendate": f"{d}T{h:02d}0000Z", "domain": "x", "title": f"{d}-{h}", "url": ""} for h in (20, 10)]
        return (out * 100)[:300] if n == 300 else out

    orig = Nw._query
    Nw._query = fake_query
    try:
        df = Nw.fetch_windows("2025-01-01", "2025-01-06", days=6, path=tmp_path / "n.parquet", sleep=lambda s: None, http=object())
    finally:
        Nw._query = orig
    assert calls[0] == calls[1] == ("0101", "0106")                      # retried after the refusal, then split
    assert ("0101", "0103") in calls and ("0104", "0106") in calls
    assert sorted(df["day"].unique()) == ["20250101", "20250102", "20250104", "20250105", "20250106"]
    assert list(df[df["day"] == "20250102"]["title"]) == ["20250102-20", "20250102-10"]   # newest first
    import json as _j
    assert "20250103" in _j.loads((tmp_path / "n.empty.json").read_text())


def test_wayback_rss_parse_pick_and_build(tmp_path):
    from moneymachine.ml import news_wayback as W

    raw = """<rss><channel><title>Feed</title>
    <item><title><![CDATA[Bitcoin &amp; ETH rally]]></title><link>https://x.co/a</link><pubDate>Thu, 05 Feb 2026 02:05:17 +0000</pubDate></item>
    <item><title>Older &#39;one&#39;</title><link>https://x.co/b</link><pubDate>Wed, 04 Feb 2026 23:30:00 -0200</pubDate></item>
    <item><title>No date</title><link>https://x.co/c</link></item></channel></rss>"""
    rows = W.parse_rss(raw, "x.co")
    assert [r["title"] for r in rows] == ["Bitcoin & ETH rally", "Older 'one'"]
    assert rows[1]["day"] == "20260205" and rows[1]["seendate"] == "20260205T013000Z"     # -0200 → next UTC day
    assert W.pick(["20260101000000", "20260101060000", "20260101130000", "20260102000000"], 12) == ["20260101000000", "20260101130000"]
    p = tmp_path / "w.parquet"
    with p.with_suffix(".items.jsonl").open("w") as f:
        for r in rows + rows[:1]:                                                       # the same link twice
            f.write(__import__("json").dumps(r) + "\n")
    df = W.build(p)
    assert len(df) == 2 and list(df["title"]) == ["Bitcoin & ETH rally", "Older 'one'"]  # same day, newest first


def test_wayback_build_unions_old_and_per_feed_files(tmp_path):
    import json as _j

    from moneymachine.ml import news_wayback as W

    p = tmp_path / "w.parquet"
    a = {"day": "20260101", "seendate": "20260101T010000Z", "domain": "a.co", "title": "A", "url": "u1"}
    b = {"day": "20260101", "seendate": "20260101T050000Z", "domain": "b.co", "title": "B", "url": "u2"}
    p.with_suffix(".items.jsonl").write_text(_j.dumps(a) + "\n")
    p.with_suffix(".b.co.items.jsonl").write_text(_j.dumps(b) + "\n" + _j.dumps(a) + "\n")
    df = W.build(p)
    assert list(df["title"]) == ["B", "A"]
