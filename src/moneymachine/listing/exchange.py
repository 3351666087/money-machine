"""OKX access for the listing follower: a private REST client (async) with its own allow-lists, and public data.

Safety properties of ``OkxListing`` (by construction):
- Endpoint allow-list: account config, balance, positions, isolated leverage info, one order, fills, pending
  trailing-stop algos, public time; place order, close position, set leverage, place algo order, cancel algo orders.
  Nothing here can transfer, withdraw, borrow, change the account or position mode, or touch spot or margin.
- Instruments: USDT-margined perps (``*-USDT-SWAP``) only, never BTC-USDT-SWAP / ETH-USDT-SWAP (the trend program's).
- Orders: an entry is a buy, ``optimal_limit_ioc``, ``tdMode: isolated``, in contracts, no posSide (net mode). The
  exits are ``close-position`` (isolated) and the exchange-side backstop, a ``move_order_stop`` sell with
  ``reduceOnly`` and a callbackRatio between 1% and 10%. Leverage: isolated, whole numbers 1..MAX_ISO_LEVER.
  Why optimal_limit_ioc and not a limit IOC at ask × 1.05: OKX refuses a limit price outside its price-limit band, and
  on the candidate perps that band was only 1.0-2.6% above the last price (median 2.0%, 40 perps, 2026-12-19), so
  such an order would be rejected exactly when the price runs. optimal_limit_ioc fills up to the band and cancels the
  rest: the band is the price bound.
- ``check()`` refuses a live key that can withdraw, a key that cannot trade, a live key not bound to an IP, an account
  that is not single-currency margin (acctLv 2, OKX 合约模式; demo also 3) or not in net position mode. It reports
  the isolated-margin transfer setting (ctIsoMode) without changing anything.
- Credentials: live = MM_PERP_API_KEY / MM_PERP_SECRET_KEY / MM_PERP_PASSPHRASE (the main account's key, shared with
  the perp trend program); demo = MM_REAL_* (the demo-trading keys of the combination trial), with
  ``x-simulated-trading: 1``. Never logged or printed.
- Orders and cancels are never re-sent here (a lost answer is resolved by asking for the client id); reads are retried
  when OKX is busy.
"""
from __future__ import annotations

import asyncio
import base64
import datetime as dt
import hashlib
import hmac
import importlib.util
import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from urllib.parse import urlencode

import httpx

from moneymachine.listing import config as C
from moneymachine.realtrade.exchange import BASE, BUSY, DUPLICATE_ID, NOT_FOUND, READ_TRIES, TradeError, _plain

LIVE_ENV = ("MM_PERP_API_KEY", "MM_PERP_SECRET_KEY", "MM_PERP_PASSPHRASE")
DEMO_ENV = ("MM_REAL_API_KEY", "MM_REAL_SECRET_KEY", "MM_REAL_PASSPHRASE")
GET_ALLOWED = ("/api/v5/account/config", "/api/v5/account/balance", "/api/v5/account/positions",
               "/api/v5/account/leverage-info", "/api/v5/trade/order", "/api/v5/trade/fills",
               "/api/v5/trade/orders-algo-pending", "/api/v5/public/time")
POST_ALLOWED = ("/api/v5/trade/order", "/api/v5/trade/close-position", "/api/v5/account/set-leverage",
                "/api/v5/trade/order-algo", "/api/v5/trade/cancel-algos")
PROTECTED_INSTS = ("BTC-USDT-SWAP", "ETH-USDT-SWAP")
INST_RE = re.compile(r"^[A-Z0-9]{1,20}-USDT-SWAP$")
UPBIT_MARKETS = "https://api.upbit.com/v1/market/all"


def async_client(timeout: float = 10.0) -> httpx.AsyncClient:
    """IPv4 (the key is bound to the server's IPv4 address; a dual-stack server would otherwise go out over IPv6 and be
    refused, 50110), long keep-alive so the connections stay warm between rare orders, HTTP/2 when the h2 package is
    there (one warm connection then carries concurrent orders)."""
    h2 = importlib.util.find_spec("h2") is not None
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=150)
    return httpx.AsyncClient(timeout=timeout, transport=httpx.AsyncHTTPTransport(
        local_address="0.0.0.0", http2=h2, limits=limits))


def _d(x) -> Decimal:
    return Decimal(str(x)) if x not in (None, "") else Decimal(0)


@dataclass(frozen=True)
class Fill:
    cl_id: str
    state: str               # live | partially_filled | filled | canceled | mmp_canceled
    fill_sz: Decimal
    avg_px: Decimal
    fee: Decimal             # negative = paid (USDT)
    fill_ms: int             # exchange time of the last fill (0 if none)
    upd_ms: int

    @property
    def final(self) -> bool:
        return self.state in ("filled", "canceled", "mmp_canceled")


class OkxListing:
    def __init__(self, *, demo: bool, key: str | None = None, secret: str | None = None, passphrase: str | None = None,
                 http: httpx.AsyncClient | None = None, sleep=asyncio.sleep):
        names = DEMO_ENV if demo else LIVE_ENV
        vals = [v if v is not None else os.environ.get(n, "") for v, n in zip((key, secret, passphrase), names)]
        missing = [n for v, n in zip(vals, names) if not v]
        if missing:
            raise TradeError(f"credentials missing in .env: {', '.join(missing)}")
        if not demo and key is None and os.environ.get("MM_PERP_DEMO", "") == "1":
            raise TradeError("MM_PERP_DEMO=1 says the MM_PERP_* keys are demo keys: use --demo, or unset it for live")
        self._key, self._secret, self._pass = vals
        self.demo = bool(demo)
        self.http = http or async_client()
        self._sleep = sleep

    def __repr__(self) -> str:  # never show credentials
        return f"OkxListing(<credentials hidden>, demo={self.demo})"

    # ── transport ────────────────────────────────────────────────────────
    async def _request(self, method: str, path: str, params: dict | None = None, body=None) -> list:
        if (method == "GET" and path not in GET_ALLOWED) or (method == "POST" and path not in POST_ALLOWED) \
                or method not in ("GET", "POST"):
            raise PermissionError(f"listing client: {method} {path} is not allowed")
        query = ("?" + urlencode(params)) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        for attempt in range(READ_TRIES):
            again = method == "GET" and attempt < READ_TRIES - 1
            ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            mac = hmac.new(self._secret.encode(), f"{ts}{method}{path}{query}{payload}".encode(), hashlib.sha256)
            headers = {"OK-ACCESS-KEY": self._key, "OK-ACCESS-SIGN": base64.b64encode(mac.digest()).decode(),
                       "OK-ACCESS-TIMESTAMP": ts, "OK-ACCESS-PASSPHRASE": self._pass,
                       "Content-Type": "application/json"}
            if self.demo:
                headers["x-simulated-trading"] = "1"
            try:
                r = await self.http.request(method, BASE + path + query, headers=headers, content=payload or None)
            except httpx.TransportError as e:
                if again:
                    await self._sleep(0.2 * 2 ** attempt)
                    continue
                # a POST may or may not have arrived: the caller asks for its client id
                raise TradeError(f"network error on {method} {path}: {type(e).__name__}", "net", "net") from None
            try:
                j = r.json()
            except ValueError:
                if again and r.status_code in (429, 503):
                    await self._sleep(0.2 * 2 ** attempt)
                    continue
                raise TradeError(f"HTTP {r.status_code} from OKX (not JSON)") from None
            data = j.get("data") or []
            code = str(j.get("code"))
            if again and code in BUSY:
                await self._sleep(0.2 * 2 ** attempt)
                continue
            if code != "0":
                d0 = data[0] if data and isinstance(data[0], dict) else {}
                scode = str(d0.get("sCode", ""))
                why = str(d0.get("sMsg") or j.get("msg")).replace(self._key, "<api key>")
                raise TradeError(f"OKX error {code}/{scode}: {why}", code, scode or code)
            return data
        raise TradeError("unreachable")

    @staticmethod
    def _inst(inst: str) -> str:
        if not INST_RE.match(inst or "") or inst in PROTECTED_INSTS:
            raise PermissionError(f"listing client: {inst} is not tradable here (USDT perps only, never BTC/ETH)")
        return inst

    # ── account ──────────────────────────────────────────────────────────
    async def check(self) -> dict:
        cfg = (await self._request("GET", "/api/v5/account/config"))[0]
        perm = str(cfg.get("perm", ""))
        warnings = []
        if "withdraw" in perm:
            if not self.demo:
                raise TradeError("this key can withdraw: create a key with read and trade permission only")
            warnings.append("demo key has withdraw permission (demo only; refused for live keys)")
        if "trade" not in perm:
            raise TradeError(f"this key has permission '{perm}': it cannot trade")
        if not self.demo and not cfg.get("ip"):
            raise TradeError("this key is not bound to an IP address: bind it to the server's IP")
        level, pos_mode = str(cfg.get("acctLv", "")), str(cfg.get("posMode", ""))
        if level not in (("2", "3") if self.demo else ("2",)):
            raise TradeError(f"account mode acctLv={level}: needs single-currency margin (acctLv 2, OKX 合约模式)")
        if pos_mode != "net_mode":
            raise TradeError(f"position mode {pos_mode or '?'}: needs one-way (net) mode (买卖模式)")
        return {"perm": perm, "acct_level": level, "pos_mode": pos_mode, "ct_iso_mode": cfg.get("ctIsoMode"),
                "mgn_iso_mode": cfg.get("mgnIsoMode"), "auto_loan": cfg.get("autoLoan"),
                "ip_bound": bool(cfg.get("ip")), "demo": self.demo, "warnings": warnings}

    async def balance(self) -> dict[str, float]:
        """USDT: eq (equity, includes isolated positions and unrealised PnL), avail_eq (OKX availEq; availBal if the
        account mode has no availEq)."""
        d = (await self._request("GET", "/api/v5/account/balance", {"ccy": "USDT"}))[0]
        for x in d.get("details", []):
            if x.get("ccy") == "USDT":
                avail = x.get("availEq") if x.get("availEq") not in (None, "") else x.get("availBal")
                return {"eq": float(_d(x.get("eq"))), "avail_eq": float(_d(avail)), "avail_bal": float(_d(x.get("availBal"))),
                        "iso_eq": float(_d(x.get("isoEq")))}
        return {"eq": 0.0, "avail_eq": 0.0, "avail_bal": 0.0, "iso_eq": 0.0}

    async def positions(self, inst: str | None = None) -> list[dict]:
        """Open perp positions (any instrument: the follower must see what it did not open)."""
        params = {"instType": "SWAP"} | ({"instId": inst} if inst else {})
        out = []
        for r in await self._request("GET", "/api/v5/account/positions", params):
            pos = _d(r.get("pos"))
            if pos == 0:
                continue
            out.append({"inst": r.get("instId"), "pos": pos, "mgn_mode": r.get("mgnMode"), "pos_side": r.get("posSide"),
                        "avg_px": _d(r.get("avgPx")), "lever": r.get("lever"), "margin": _d(r.get("margin") or r.get("imr")),
                        "liq_px": _d(r.get("liqPx")), "upl": _d(r.get("upl")), "c_time": int(r.get("cTime") or 0)})
        return out

    async def leverage(self, insts: list[str]) -> dict[str, float]:
        """Isolated leverage per perp (OKX takes up to 20 instruments a request)."""
        out: dict[str, float] = {}
        insts = [self._inst(i) for i in insts]
        for k in range(0, len(insts), 20):
            rows = await self._request("GET", "/api/v5/account/leverage-info",
                                       {"instId": ",".join(insts[k:k + 20]), "mgnMode": "isolated"})
            for r in rows:
                out[r.get("instId")] = float(r.get("lever") or 0)
        return out

    async def set_leverage(self, inst: str, lever: int) -> None:
        if not (isinstance(lever, int) and 1 <= lever <= C.MAX_ISO_LEVER):
            raise PermissionError(f"listing client: leverage {lever} is not allowed (1..{C.MAX_ISO_LEVER})")
        await self._request("POST", "/api/v5/account/set-leverage",
                            body={"instId": self._inst(inst), "lever": str(lever), "mgnMode": "isolated"})

    # ── orders ───────────────────────────────────────────────────────────
    async def buy(self, inst: str, sz: Decimal, cl_id: str) -> None:
        if not (Decimal(sz) > 0) or not (cl_id.isalnum() and len(cl_id) <= 32):
            raise ValueError(f"bad order: sz={sz} cl_id={cl_id}")
        body = {"instId": self._inst(inst), "tdMode": "isolated", "side": "buy", "ordType": "optimal_limit_ioc",
                "sz": _plain(sz), "clOrdId": cl_id}
        try:
            await self._request("POST", "/api/v5/trade/order", body=body)
        except TradeError as e:
            if e.scode not in DUPLICATE_ID:      # the same client id twice = the first one went through
                raise

    async def order(self, inst: str, cl_id: str) -> Fill | None:
        try:
            d = (await self._request("GET", "/api/v5/trade/order", {"instId": self._inst(inst), "clOrdId": cl_id}))[0]
        except TradeError as e:
            if e.scode in NOT_FOUND:
                return None
            raise
        return Fill(cl_id, str(d.get("state")), _d(d.get("accFillSz")), _d(d.get("avgPx")), _d(d.get("fee")),
                    int(d.get("fillTime") or 0), int(d.get("uTime") or 0))

    async def close(self, inst: str, cl_id: str) -> None:
        """Close the whole isolated position at market (bounded by OKX's price-limit band); pending close orders are
        cancelled by OKX first (autoCxl)."""
        if not (cl_id.isalnum() and len(cl_id) <= 32):
            raise ValueError(f"bad client id {cl_id}")
        await self._request("POST", "/api/v5/trade/close-position",
                            body={"instId": self._inst(inst), "mgnMode": "isolated", "autoCxl": True, "clOrdId": cl_id})

    async def fills(self, inst: str, begin_ms: int) -> list[dict]:
        rows = await self._request("GET", "/api/v5/trade/fills",
                                   {"instType": "SWAP", "instId": self._inst(inst), "begin": str(int(begin_ms))})
        return [{"side": r.get("side"), "px": _d(r.get("fillPx")), "sz": _d(r.get("fillSz")), "fee": _d(r.get("fee")),
                 "ts": int(r.get("ts") or 0), "cl_id": r.get("clOrdId") or "", "ord_id": r.get("ordId")} for r in rows]

    # ── the exchange-side backstop ───────────────────────────────────────
    async def backstop(self, inst: str, sz: Decimal, ratio: float, algo_cl_id: str) -> str:
        """A reduce-only trailing stop (move_order_stop) that sells sz contracts once the price falls ``ratio`` from
        its high after placement. Returns OKX's algoId."""
        if not 0.01 <= float(ratio) <= 0.10:
            raise PermissionError(f"listing client: callbackRatio {ratio} outside [0.01, 0.10]")
        if not (Decimal(sz) > 0) or not (algo_cl_id.isalnum() and len(algo_cl_id) <= 32):
            raise ValueError(f"bad backstop: sz={sz} algo_cl_id={algo_cl_id}")
        d = await self._request("POST", "/api/v5/trade/order-algo", body={
            "instId": self._inst(inst), "tdMode": "isolated", "side": "sell", "ordType": "move_order_stop",
            "sz": _plain(sz), "callbackRatio": _plain(round(float(ratio), 4)), "reduceOnly": True,
            "algoClOrdId": algo_cl_id})
        algo = str((d[0] if d else {}).get("algoId") or "")
        if not algo:
            raise TradeError("OKX accepted the backstop but returned no algoId")
        return algo

    async def cancel_backstops(self, inst: str, algo_ids: list[str]) -> None:
        ids = [a for a in algo_ids if a]
        for k in range(0, len(ids), 10):                        # OKX takes up to 10 a request
            await self._request("POST", "/api/v5/trade/cancel-algos",
                                body=[{"algoId": a, "instId": self._inst(inst)} for a in ids[k:k + 10]])

    async def backstops(self, inst: str | None = None) -> list[dict]:
        """Pending trailing-stop algos on perps (all of them, or one instrument's)."""
        params = {"ordType": "move_order_stop", "instType": "SWAP"} | ({"instId": self._inst(inst)} if inst else {})
        return [{"algo_id": str(r.get("algoId") or ""), "algo_cl_id": r.get("algoClOrdId") or "", "inst": r.get("instId"),
                 "sz": _d(r.get("sz")), "side": r.get("side"), "reduce_only": str(r.get("reduceOnly")).lower() == "true",
                 "ratio": r.get("callbackRatio"), "state": r.get("state")}
                for r in await self._request("GET", "/api/v5/trade/orders-algo-pending", params)]

    async def ping(self) -> None:
        """A cheap request on the trading connection pool, so it is warm when a listing comes."""
        await self._request("GET", "/api/v5/public/time")


class PublicData:
    """Unauthenticated reads: OKX perp specifications and tickers, Upbit's market list (one request an hour)."""

    def __init__(self, http: httpx.AsyncClient | None = None, demo: bool = False):
        self.http = http or async_client()
        self.demo = demo

    async def swap_instruments(self) -> list[dict]:
        r = await self.http.get(BASE + "/api/v5/public/instruments", params={"instType": "SWAP"})
        return r.json()["data"]

    async def upbit_markets(self) -> list[dict]:
        r = await self.http.get(UPBIT_MARKETS, headers={"Accept": "application/json"})
        return r.json()

    async def ticker(self, inst: str) -> dict[str, float]:
        h = {"x-simulated-trading": "1"} if self.demo else {}
        d = (await self.http.get(BASE + "/api/v5/market/ticker", params={"instId": inst}, headers=h)).json()["data"][0]
        return {"bid": float(d["bidPx"] or 0), "ask": float(d["askPx"] or 0), "last": float(d["last"] or 0),
                "ts": int(d.get("ts") or 0)}
