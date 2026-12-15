"""OKX private REST for the real-money trend account (T1c): spot only, by construction.

Safety properties (research/2026-12-13_趋势策略上真钱评审规则.md §5):
- Endpoint allow-list: a handful of queries, place order and cancel order. Nothing in this file
  can transfer, withdraw, borrow, set leverage or touch a derivative.
- Instrument allow-list: BTC-USDT and ETH-USDT. ``tdMode`` is always ``cash`` (no margin).
- Order types: ``post_only`` and ``ioc`` limit orders only. Never a market order, so every order
  carries a price bound.
- ``check()`` reads the key's permissions and the account mode and refuses to go on if the key can
  withdraw (live only; a demo key's withdraw permission is reported and ignored), cannot trade, is not
  bound to an IP (live only), or the account is not in spot mode (demo also accepts acctLv 2 and 3).
- Demo trading (``MM_REAL_DEMO=1``) sends ``x-simulated-trading: 1`` and needs demo keys.
- Credentials come from the environment, separate from the read-only monitoring key:
  MM_REAL_API_KEY / MM_REAL_SECRET_KEY / MM_REAL_PASSPHRASE. They are never logged or printed.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from urllib.parse import urlencode

import httpx

BASE = "https://www.okx.com"
INSTS = ("BTC-USDT", "ETH-USDT")
GET_ALLOWED = ("/api/v5/account/config", "/api/v5/account/balance", "/api/v5/trade/order",
               "/api/v5/trade/orders-pending", "/api/v5/public/instruments", "/api/v5/market/ticker")
POST_ALLOWED = ("/api/v5/trade/order", "/api/v5/trade/cancel-order")
ORDER_KINDS = ("post_only", "ioc")
# OKX "try again" answers (docs-v5 error codes): service unavailable, endpoint timeout, rate limit, systems busy
BUSY = ("50001", "50004", "50011", "50013")
READ_TRIES = 4
FINAL_STATES = ("filled", "canceled", "mmp_canceled")
NOT_FOUND = ("51603",)                              # order does not exist
ALREADY_DONE = ("51400", "51401", "51402", "51410")  # cancel: already filled / cancelled / being cancelled
DUPLICATE_ID = ("51016",)                           # client order id already exists
INSUFFICIENT = ("51008",)                           # insufficient balance


class TradeError(RuntimeError):
    def __init__(self, msg: str, code: str = "", scode: str = ""):
        super().__init__(msg)
        self.code, self.scode = code, scode


@dataclass(frozen=True)
class OrderState:
    cl_id: str
    state: str                 # live | partially_filled | filled | canceled | mmp_canceled
    fill_sz: Decimal
    avg_px: Decimal            # 0 when nothing filled
    fee: Decimal               # negative = paid, in fee_ccy
    fee_ccy: str

    @property
    def final(self) -> bool:
        return self.state in FINAL_STATES


def floor_to(x, step: Decimal) -> Decimal:
    return (Decimal(str(x)) / step).to_integral_value(ROUND_DOWN) * step


def ceil_to(x, step: Decimal) -> Decimal:
    return (Decimal(str(x)) / step).to_integral_value(ROUND_UP) * step


def _plain(x) -> str:
    return format(Decimal(str(x)).normalize(), "f")


def ipv4_client() -> httpx.Client:
    """The key is bound to the server's IPv4 address. A server that also has IPv6 reaches OKX over IPv6
    by default and is refused (error 50110, seen 2026-12-14), so every connection starts from an IPv4 socket."""
    return httpx.Client(timeout=15, transport=httpx.HTTPTransport(local_address="0.0.0.0"))


class OkxSpot:
    def __init__(self, key: str | None = None, secret: str | None = None, passphrase: str | None = None,
                 demo: bool | None = None, http: httpx.Client | None = None, sleep=time.sleep):
        self._key = key if key is not None else os.environ.get("MM_REAL_API_KEY", "")
        self._secret = secret if secret is not None else os.environ.get("MM_REAL_SECRET_KEY", "")
        self._pass = passphrase if passphrase is not None else os.environ.get("MM_REAL_PASSPHRASE", "")
        self.demo = (os.environ.get("MM_REAL_DEMO", "") == "1") if demo is None else demo
        missing = [n for n, v in (("MM_REAL_API_KEY", self._key), ("MM_REAL_SECRET_KEY", self._secret),
                                  ("MM_REAL_PASSPHRASE", self._pass)) if not v]
        if missing:
            raise TradeError(f"trading credentials missing in .env: {', '.join(missing)}")
        self.http = http or ipv4_client()
        self._sleep = sleep
        self._acct_level = "1"                   # set by check(), which every run calls first

    def __repr__(self) -> str:  # never show credentials
        return f"OkxSpot(<credentials hidden>, demo={self.demo})"

    # ── transport ────────────────────────────────────────────────────────
    def _request(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> list:
        if (method == "GET" and path not in GET_ALLOWED) or (method == "POST" and path not in POST_ALLOWED) \
                or method not in ("GET", "POST"):
            raise PermissionError(f"spot trading client: {method} {path} is not allowed")
        query = ("?" + urlencode(params)) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        for attempt in range(READ_TRIES):
            # a read can simply be asked again when OKX is busy or rate-limits; an order or a cancel is never
            # re-sent here: the trader decides that, after asking what happened to it
            again = method == "GET" and attempt < READ_TRIES - 1
            ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            mac = hmac.new(self._secret.encode(), f"{ts}{method}{path}{query}{payload}".encode(), hashlib.sha256)
            headers = {"OK-ACCESS-KEY": self._key, "OK-ACCESS-SIGN": base64.b64encode(mac.digest()).decode(),
                       "OK-ACCESS-TIMESTAMP": ts, "OK-ACCESS-PASSPHRASE": self._pass,
                       "Content-Type": "application/json"}
            if self.demo:
                headers["x-simulated-trading"] = "1"
            r = self.http.request(method, BASE + path + query, headers=headers, content=payload or None)
            try:
                j = r.json()
            except ValueError:
                if again and r.status_code in (429, 503):
                    self._sleep(0.5 * 2 ** attempt)
                    continue
                raise TradeError(f"HTTP {r.status_code} from OKX (not JSON)") from None
            data = j.get("data") or []
            code = str(j.get("code"))
            if again and code in BUSY:
                self._sleep(0.5 * 2 ** attempt)
                continue
            if code != "0":
                d0 = data[0] if data and isinstance(data[0], dict) else {}
                scode = str(d0.get("sCode", ""))
                why = str(d0.get("sMsg") or j.get("msg")).replace(self._key, "<api key>")   # OKX may quote the key id
                raise TradeError(f"OKX error {code}/{scode}: {why}", code, scode or code)
            return data
        raise TradeError("unreachable")       # the last attempt always returns or raises

    # ── account ──────────────────────────────────────────────────────────
    def check(self) -> dict:
        """Refuse unsafe keys and account modes. Called at the start of every run."""
        cfg = self._request("GET", "/api/v5/account/config")[0]
        perm = str(cfg.get("perm", ""))
        warnings = []
        if "withdraw" in perm:
            # A demo-trading key works only in OKX's demo environment and cannot move real money, so there the
            # permission is noted and ignored (the user's call, 2026-12-15). A live key that can withdraw is refused.
            if not self.demo:
                raise TradeError("this key can withdraw: create a key with trade permission only")
            warnings.append("demo key has withdraw permission (ignored in demo; refused for live keys)")
        if "trade" not in perm:
            raise TradeError(f"this key has permission '{perm}': it cannot trade")
        level = str(cfg.get("acctLv", ""))
        # demo: the account was switched to multi-currency margin (acctLv 3) on 2026-12-15 for the combination
        # trial; there spot orders go out as cross (see place) and auto-borrow must stay off, so the trend account
        # can still only spend what it has
        if level not in (("1", "2", "3") if self.demo else ("1",)):
            raise TradeError(f"account mode acctLv={level}: the trend account needs spot mode (no margin, no derivatives)")
        if level == "3" and cfg.get("autoLoan"):
            raise TradeError("account auto-borrow is on: the trend account must not borrow")
        self._acct_level = level
        if not self.demo and not cfg.get("ip"):
            raise TradeError("this key is not bound to an IP address: bind it to the server's IP")
        return {"perm": perm, "acct_level": level, "ip_bound": bool(cfg.get("ip")), "demo": self.demo,
                "warnings": warnings}

    def balances(self) -> dict[str, dict[str, Decimal]]:
        """{'USDT': {'total', 'avail'}, 'BTC': …, 'ETH': …} in the trading account."""
        ccys = ["USDT"] + [i.split("-")[0] for i in INSTS]
        det = self._request("GET", "/api/v5/account/balance", {"ccy": ",".join(ccys)})[0].get("details", [])
        out = {c: {"total": Decimal(0), "avail": Decimal(0)} for c in ccys}
        for d in det:
            if d.get("ccy") in out:
                out[d["ccy"]] = {"total": Decimal(d.get("cashBal") or "0"), "avail": Decimal(d.get("availBal") or "0")}
        return out

    # ── market ───────────────────────────────────────────────────────────
    @staticmethod
    def _inst(inst: str) -> str:
        if inst not in INSTS:
            raise PermissionError(f"spot trading client: {inst} is not on the instrument allow-list")
        return inst

    def instrument(self, inst: str) -> dict[str, Decimal]:
        d = self._request("GET", "/api/v5/public/instruments", {"instType": "SPOT", "instId": self._inst(inst)})[0]
        if d.get("state") != "live":
            raise TradeError(f"{inst} is not tradable (state {d.get('state')})")
        return {"lot": Decimal(d["lotSz"]), "min": Decimal(d["minSz"]), "tick": Decimal(d["tickSz"])}

    def ticker(self, inst: str) -> dict[str, Decimal]:
        d = self._request("GET", "/api/v5/market/ticker", {"instId": self._inst(inst)})[0]
        bid, ask = Decimal(d["bidPx"]), Decimal(d["askPx"])
        if not (0 < bid <= ask):
            raise TradeError(f"{inst}: unusable quote bid {bid} ask {ask}")
        return {"bid": bid, "ask": ask}

    # ── orders ───────────────────────────────────────────────────────────
    def place(self, inst: str, side: str, sz: Decimal, px: Decimal, kind: str, cl_id: str) -> None:
        if side not in ("buy", "sell") or kind not in ORDER_KINDS:
            raise PermissionError(f"spot trading client: side={side} kind={kind} is not allowed")
        if not (Decimal(sz) > 0 and Decimal(px) > 0) or not (cl_id.isalnum() and len(cl_id) <= 32):
            raise ValueError(f"bad order: sz={sz} px={px} cl_id={cl_id}")
        body = {"instId": self._inst(inst), "tdMode": "cash", "side": side, "ordType": kind,
                "sz": _plain(sz), "px": _plain(px), "clOrdId": cl_id}
        if self.demo and self._acct_level == "3":
            # multi-currency margin refuses cash spot orders (OKX answers 50013 "busy"); cross with the account's
            # auto-borrow off (checked in check()) trades only the balance it has, like cash (tested 2026-12-15)
            body.update({"tdMode": "cross", "ccy": "USDT"})
        try:
            self._request("POST", "/api/v5/trade/order", body=body)
        except TradeError as e:
            if e.scode not in DUPLICATE_ID:      # the same client id twice = the first one went through
                raise

    def order(self, inst: str, cl_id: str) -> OrderState | None:
        try:
            d = self._request("GET", "/api/v5/trade/order", {"instId": self._inst(inst), "clOrdId": cl_id})[0]
        except TradeError as e:
            if e.scode in NOT_FOUND:
                return None
            raise
        return OrderState(cl_id, d["state"], Decimal(d.get("accFillSz") or "0"), Decimal(d.get("avgPx") or "0"),
                          Decimal(d.get("fee") or "0"), d.get("feeCcy") or "")

    def cancel(self, inst: str, cl_id: str) -> None:
        try:
            self._request("POST", "/api/v5/trade/cancel-order", body={"instId": self._inst(inst), "clOrdId": cl_id})
        except TradeError as e:
            if e.scode not in ALREADY_DONE + NOT_FOUND:
                raise

    def pending(self) -> list[tuple[str, str]]:
        """(instrument, client order id) of every open spot order in the account."""
        rows = self._request("GET", "/api/v5/trade/orders-pending", {"instType": "SPOT"})
        return [(r["instId"], r.get("clOrdId") or "") for r in rows]
