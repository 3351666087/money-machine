"""OKX private REST for the combination trial: demo trading only, four instruments, by construction.

Safety properties (registration §6; research/2026-12-15_组合前向试验登记.md):
- Demo only: the constructor refuses unless ``MM_REAL_DEMO=1`` (or ``demo=True``), before any credential is read
  or any request is made, and every request carries ``x-simulated-trading: 1``. Live use needs a separate review.
- Endpoint allow-list: account config, balance, positions, one order, pending orders, instruments, ticker; place
  order, cancel order, and ``set-auto-loan`` (used only by ``setup-demo``). Nothing here can transfer, withdraw,
  borrow or repay by hand, set leverage or change the position mode.
- Instrument allow-list: BTC-USDT, ETH-USDT spot and BTC-USDT-SWAP, ETH-USDT-SWAP perps.
- Orders: ``post_only`` and ``ioc`` limit orders only, ``tdMode: cross``. Spot orders carry ``ccy: USDT`` exactly like
  the T1c demo orders tested on 2026-12-15 (multi-currency margin refuses ``cash``); a spot sell beyond the
  holding is borrowed by the account's auto-borrow. Perp orders are in contracts, one-way (net) position mode.
- ``check()`` refuses an account that is not in multi-currency margin (acctLv 3), not in net position mode, without
  auto-borrow (except for ``setup-demo``), or a key that cannot trade. A demo key's withdraw permission is noted.
- Credentials: the trend account's MM_REAL_API_KEY / MM_REAL_SECRET_KEY / MM_REAL_PASSPHRASE (the demo keys);
  never logged or printed.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import time
from decimal import Decimal
from urllib.parse import urlencode

import httpx

from moneymachine.combo.rules import COINS, INSTS, PERP, SPOT
from moneymachine.realtrade.exchange import (BASE, BUSY, DUPLICATE_ID, ORDER_KINDS, READ_TRIES, OkxSpot, TradeError,
                                             _plain)

SPOTS, SWAPS = tuple(SPOT.values()), tuple(PERP.values())
CCYS = ("USDT", *COINS)
GET_ALLOWED = ("/api/v5/account/config", "/api/v5/account/balance", "/api/v5/account/positions",
               "/api/v5/trade/order", "/api/v5/trade/orders-pending", "/api/v5/public/instruments",
               "/api/v5/market/ticker")
POST_ALLOWED = ("/api/v5/trade/order", "/api/v5/trade/cancel-order", "/api/v5/account/set-auto-loan")
NOT_DEMO = ("the combination trial runs on OKX demo trading only (MM_REAL_DEMO=1 with demo-trading keys); "
            "live use needs a separate review")


def _d(x) -> Decimal:
    return Decimal(str(x)) if x not in (None, "") else Decimal(0)


def parse_spec(inst: str, d: dict) -> dict[str, Decimal]:
    """lot / min / tick from OKX's instrument record; ``ct`` = coin per contract (1 for spot)."""
    if d.get("instId") not in (None, inst):
        raise TradeError(f"instrument record for {d.get('instId')} returned for {inst}")
    if d.get("state") != "live":
        raise TradeError(f"{inst} is not tradable (state {d.get('state')})")
    spec = {"lot": Decimal(d["lotSz"]), "min": Decimal(d["minSz"]), "tick": Decimal(d["tickSz"]), "ct": Decimal(1)}
    if inst in SWAPS:
        if d.get("ctType") != "linear" or d.get("settleCcy") != "USDT" or d.get("ctValCcy") != inst.split("-")[0] \
                or _d(d.get("ctMult") or "1") != 1:
            raise TradeError(f"{inst}: unexpected contract terms {({k: d.get(k) for k in ('ctType', 'settleCcy', 'ctValCcy', 'ctMult')})}")
        spec["ct"] = Decimal(d["ctVal"])
    return spec


class OkxCombo(OkxSpot):
    """OkxSpot's signing, retries and order queries with the combination's allow-lists, demo trading only."""

    def __init__(self, key: str | None = None, secret: str | None = None, passphrase: str | None = None,
                 demo: bool | None = None, http: httpx.Client | None = None, sleep=time.sleep):
        demo = (os.environ.get("MM_REAL_DEMO", "") == "1") if demo is None else demo
        if demo is not True:
            raise TradeError(NOT_DEMO)
        super().__init__(key, secret, passphrase, demo=True, http=http, sleep=sleep)
        self._acct_level = "3"

    def __repr__(self) -> str:  # never show credentials
        return "OkxCombo(<credentials hidden>, demo=True)"

    # ── transport: OkxSpot._request with this client's allow-lists, always against demo trading ──
    def _request(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> list:
        if self.demo is not True:
            raise PermissionError(NOT_DEMO)
        if (method == "GET" and path not in GET_ALLOWED) or (method == "POST" and path not in POST_ALLOWED) \
                or method not in ("GET", "POST"):
            raise PermissionError(f"combination client: {method} {path} is not allowed")
        query = ("?" + urlencode(params)) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        for attempt in range(READ_TRIES):
            again = method == "GET" and attempt < READ_TRIES - 1        # orders and cancels are never re-sent here
            ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            mac = hmac.new(self._secret.encode(), f"{ts}{method}{path}{query}{payload}".encode(), hashlib.sha256)
            headers = {"OK-ACCESS-KEY": self._key, "OK-ACCESS-SIGN": base64.b64encode(mac.digest()).decode(),
                       "OK-ACCESS-TIMESTAMP": ts, "OK-ACCESS-PASSPHRASE": self._pass,
                       "Content-Type": "application/json", "x-simulated-trading": "1"}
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
                why = str(d0.get("sMsg") or j.get("msg")).replace(self._key, "<api key>")
                raise TradeError(f"OKX error {code}/{scode}: {why}", code, scode or code)
            return data
        raise TradeError("unreachable")

    @staticmethod
    def _inst(inst: str) -> str:
        if inst not in INSTS:
            raise PermissionError(f"combination client: {inst} is not on the instrument allow-list")
        return inst

    # ── account ──────────────────────────────────────────────────────────
    def check(self, require_auto_loan: bool = True) -> dict:
        """Refuse account modes the combination cannot run in. Called at the start of every run."""
        cfg = self._request("GET", "/api/v5/account/config")[0]
        perm = str(cfg.get("perm", ""))
        warnings = []
        if "withdraw" in perm:
            warnings.append("demo key has withdraw permission (demo keys cannot move real money; noted, not refused)")
        if "trade" not in perm:
            raise TradeError(f"this key has permission '{perm}': it cannot trade")
        level, pos_mode = str(cfg.get("acctLv", "")), str(cfg.get("posMode", ""))
        if level != "3":
            raise TradeError(f"account mode acctLv={level}: the combination needs multi-currency margin (acctLv 3)")
        if pos_mode != "net_mode":
            raise TradeError(f"position mode {pos_mode or '?'}: the perp leg needs one-way (net) mode; "
                             "switch it in the OKX demo account's settings")
        auto = cfg.get("autoLoan") in (True, "true")
        if require_auto_loan and not auto:
            raise TradeError("account auto-borrow is off: the short side needs it (run 'setup-demo')")
        self._acct_level = level
        return {"perm": perm, "acct_level": level, "pos_mode": pos_mode, "auto_loan": auto, "demo": True,
                "warnings": warnings}

    def set_auto_loan(self, on: bool = True) -> list:
        """One-time account setting for the short side (setup-demo only)."""
        return self._request("POST", "/api/v5/account/set-auto-loan", body={"autoLoan": bool(on)})

    def account(self) -> dict:
        """Per currency (USDT, BTC, ETH): cash (signed; negative = borrowed), eq (USDT's includes the perps'
        unrealised PnL), avail, liab, interest. Account level: mgn_ratio (None = no margin in use), total_eq (USD)."""
        d = self._request("GET", "/api/v5/account/balance", {"ccy": ",".join(CCYS)})[0]
        bal = {c: {"cash": Decimal(0), "eq": Decimal(0), "avail": Decimal(0), "liab": Decimal(0), "interest": Decimal(0)}
               for c in CCYS}
        for x in d.get("details", []):
            c = x.get("ccy")
            if c in bal:
                cash = _d(x.get("cashBal"))
                bal[c] = {"cash": cash, "eq": _d(x.get("eq")) if x.get("eq") not in (None, "") else cash,
                          "avail": _d(x.get("availBal")), "liab": _d(x.get("liab")), "interest": _d(x.get("interest"))}
        mr = d.get("mgnRatio")
        return {"bal": bal, "mgn_ratio": float(mr) if mr not in (None, "") else None,
                "total_eq": float(_d(d.get("totalEq"))), "adj_eq": float(_d(d.get("adjEq"))),
                "imr": float(_d(d.get("imr"))), "mmr": float(_d(d.get("mmr")))}

    def balances(self) -> dict[str, dict[str, Decimal]]:
        """The trend account's shape ({'USDT': {'total', 'avail'}, …}); the shared order code uses it."""
        return {c: {"total": v["cash"], "avail": v["avail"]} for c, v in self.account()["bal"].items()}

    def positions(self) -> dict:
        """{'perp': {inst: {'pos' (contracts, signed), 'mark', 'upl', 'avg'}}, 'foreign': [other instruments held]}."""
        rows = self._request("GET", "/api/v5/account/positions", {"instType": "SWAP"})
        out = {i: {"pos": Decimal(0), "mark": Decimal(0), "upl": Decimal(0), "avg": Decimal(0)} for i in SWAPS}
        foreign = []
        for r in rows:
            i, pos = r.get("instId"), _d(r.get("pos"))
            if i in out:
                if pos != 0 and (r.get("mgnMode") != "cross" or r.get("posSide", "net") != "net"):
                    raise TradeError(f"{i}: a {r.get('mgnMode')}/{r.get('posSide')} position is open; the combination "
                                     "trades cross margin in net mode only: close it by hand")
                out[i] = {"pos": out[i]["pos"] + pos, "mark": _d(r.get("markPx")), "upl": out[i]["upl"] + _d(r.get("upl")),
                          "avg": _d(r.get("avgPx"))}
            elif pos != 0:
                foreign.append(str(i))
        return {"perp": out, "foreign": foreign}

    # ── market ───────────────────────────────────────────────────────────
    def instrument(self, inst: str) -> dict[str, Decimal]:
        kind = "SWAP" if inst in SWAPS else "SPOT"
        d = self._request("GET", "/api/v5/public/instruments", {"instType": kind, "instId": self._inst(inst)})[0]
        return parse_spec(inst, d)

    # ticker(), order() and cancel() are OkxSpot's: they go through this class's _request and _inst

    # ── orders ───────────────────────────────────────────────────────────
    def place(self, inst: str, side: str, sz: Decimal, px: Decimal, kind: str, cl_id: str) -> None:
        if side not in ("buy", "sell") or kind not in ORDER_KINDS:
            raise PermissionError(f"combination client: side={side} kind={kind} is not allowed")
        if not (Decimal(sz) > 0 and Decimal(px) > 0) or not (cl_id.isalnum() and len(cl_id) <= 32):
            raise ValueError(f"bad order: sz={sz} px={px} cl_id={cl_id}")
        body = {"instId": self._inst(inst), "tdMode": "cross", "side": side, "ordType": kind,
                "sz": _plain(sz), "px": _plain(px), "clOrdId": cl_id}
        if inst in SPOTS:
            body["ccy"] = "USDT"
        try:
            self._request("POST", "/api/v5/trade/order", body=body)
        except TradeError as e:
            if e.scode not in DUPLICATE_ID:      # the same client id twice = the first one went through
                raise

    def pending(self) -> list[tuple[str, str]]:
        """(instrument, client order id) of every open order in the account, any instrument type."""
        rows = self._request("GET", "/api/v5/trade/orders-pending")
        return [(r["instId"], r.get("clOrdId") or "") for r in rows]
