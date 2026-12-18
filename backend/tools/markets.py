"""The market at a glance: crypto, risk gauges, derivatives, the calendar.

One call instead of the dozen fetches a "big picture" otherwise costs. On
prod, 2026-11-03 .. 11-12, a position check that was told to weigh macro and
liquidity ran 401 times and wrote "macro: not checked" in the reports it
sent: gathering the picture piece by piece was more than a half-hourly run
could afford, so it gathered the price and named the rest as missing. In
Nov-Dec, once the runs did search, the same gaps came back for a different
reason — the sources they reached for refuse this server (Yahoo 429, Stooq
404 for DXY and yields) or were asked for the wrong contract (PEPEUSDT on
the futures market, where PEPE trades as 1000PEPEUSDT).

Every source is public and keyless, each fails on its own (a dead source is
listed under `unavailable`, never guessed), and results are cached briefly
because several scheduled checks ask within the same minute.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import httpx

from .web_search import BROWSER_UA

log = logging.getLogger(__name__)

_BINANCE = "https://data-api.binance.vision/api/v3/ticker/24hr"
_FUTURES = "https://fapi.binance.com"
_COINGECKO_GLOBAL = "https://api.coingecko.com/api/v3/global"
_FEAR_GREED = "https://api.alternative.me/fng/?limit=2"
_CALENDAR = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
_CNBC = ("https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
         "?symbols={symbols}&requestMethod=itv&noform=1&partnerId=2&fund=1"
         "&exthrs=1&output=json")
# CNBC symbol -> the name the model reads.
_TRADFI = {
    ".SPX": "S&P 500", "@SP.1": "S&P 500 futures", ".IXIC": "Nasdaq",
    "@ND.1": "Nasdaq futures", ".DXY": "US dollar index (DXY)",
    "US10Y": "US 10-year yield", ".VIX": "VIX", "@GC.1": "Gold",
    "@CL.1": "Oil (WTI)",
}
_ASSET = re.compile(r"^[A-Z0-9]{2,12}$")
_cache: dict[str, tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def _get_json(url: str) -> Any:
    r = httpx.get(url, timeout=httpx.Timeout(8.0, connect=4.0),
                  follow_redirects=True,
                  headers={"User-Agent": BROWSER_UA, "Accept": "application/json"})
    r.raise_for_status()
    return r.json()


def _cached(key: str, ttl: float, make: Callable[[], Any]) -> Any:
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
    value = make()
    with _cache_lock:
        _cache[key] = (now + ttl, value)
    return value


def _num(v, digits: int = 2):
    try:
        f = float(str(v).replace(",", "").replace("%", ""))
    except (TypeError, ValueError):
        return None
    if f != 0 and abs(f) < 0.01:
        return float(f"{f:.4g}")
    return round(f, digits)


def _spot(symbol: str) -> dict:
    d = _get_json(f"{_BINANCE}?symbol={symbol}USDT")
    return {
        "price": _num(d.get("lastPrice"), 2),
        "change_24h_pct": _num(d.get("priceChangePercent")),
        "high_24h": _num(d.get("highPrice"), 2),
        "low_24h": _num(d.get("lowPrice"), 2),
        "volume_24h_usd": _num(d.get("quoteVolume"), 0),
    }


def _global() -> dict:
    g = _get_json(_COINGECKO_GLOBAL)["data"]
    share = g.get("market_cap_percentage") or {}
    return {
        "total_market_cap_usd": _num((g.get("total_market_cap") or {}).get("usd"), 0),
        "total_change_24h_pct": _num(g.get("market_cap_change_percentage_24h_usd")),
        "btc_dominance_pct": _num(share.get("btc")),
        "eth_dominance_pct": _num(share.get("eth")),
    }


def _sentiment() -> dict:
    rows = _get_json(_FEAR_GREED)["data"]
    out = {"fear_greed": int(rows[0]["value"]),
           "label": rows[0].get("value_classification", "")}
    if len(rows) > 1:
        out["yesterday"] = int(rows[1]["value"])
    return out


def _perp(sym: str) -> dict:
    """Funding, open interest and the accounts' long/short ratio of a coin's
    USDT perpetual on Binance. Low-priced coins trade there per 1000 units
    (PEPE as 1000PEPEUSDT): asked for PEPEUSDT, the exchange answers with
    an error, which runs on prod reported as "derivatives unavailable"."""
    last_error: Exception = ValueError(f"no perpetual for {sym}")
    for contract in (f"{sym}USDT", f"1000{sym}USDT"):
        try:
            prem = _get_json(f"{_FUTURES}/fapi/v1/premiumIndex?symbol={contract}")
        except Exception as e:
            last_error = e
            continue
        out = {"contract": contract,
               "funding_rate_pct": _num(float(prem["lastFundingRate"]) * 100, 4)}
        mark = _num(prem.get("markPrice"), 8) or 0
        try:
            oi = _get_json(f"{_FUTURES}/fapi/v1/openInterest?symbol={contract}")
            out["open_interest_usd"] = _num(float(oi["openInterest"]) * mark, 0)
        except Exception:
            pass
        try:
            ls = _get_json(f"{_FUTURES}/futures/data/globalLongShortAccountRatio"
                           f"?symbol={contract}&period=1h&limit=1")
            out["long_short_accounts"] = _num(ls[0].get("longShortRatio"))
        except Exception:
            pass
        return out
    raise last_error


def _tradfi() -> dict:
    from urllib.parse import quote
    url = _CNBC.format(symbols=quote("|".join(_TRADFI), safe=""))
    quotes = _get_json(url)["FormattedQuoteResult"]["FormattedQuote"]
    out = {}
    for q in quotes:
        name = _TRADFI.get(q.get("symbol") or "")
        if not name or q.get("last") in (None, ""):
            continue
        out[name] = {"last": str(q.get("last")),
                     "change_pct": _num(q.get("change_pct")),
                     "as_of": str(q.get("last_time") or "")[:16]}
    if not out:
        raise ValueError("no quotes")
    return out


def _calendar(now: datetime) -> list[dict]:
    """High-impact releases from three hours back to two days ahead."""
    events = _cached("calendar", 3600.0, lambda: _get_json(_CALENDAR))
    out = []
    for e in events or []:
        if str(e.get("impact") or "").lower() != "high":
            continue
        try:
            when = datetime.fromisoformat(str(e.get("date"))).astimezone(timezone.utc)
        except ValueError:
            continue
        delta = when - now
        if not (-timedelta(hours=3) <= delta <= timedelta(hours=48)):
            continue
        minutes = int(delta.total_seconds() // 60)
        rel = (f"in {minutes // 60}h{minutes % 60:02d}m" if minutes >= 0
               else f"{-minutes // 60}h{-minutes % 60:02d}m ago")
        out.append({"when_utc": when.strftime("%m-%d %H:%M"), "rel": rel,
                    "currency": e.get("country") or "",
                    "event": e.get("title") or "",
                    "forecast": e.get("forecast") or "",
                    "previous": e.get("previous") or ""})
    return out[:12]


def snapshot(assets="") -> dict:
    """Markets right now. `assets`: extra coins by ticker ("PEPE, SOL"),
    priced against USDT on Binance. Never raises."""
    if isinstance(assets, str):
        assets = re.split(r"[,\s;]+", assets)
    extra = []
    for a in assets or []:
        sym = str(a).strip().upper().removesuffix("USDT")
        if _ASSET.match(sym) and sym not in ("BTC", "ETH") and sym not in extra:
            extra.append(sym)
    coins = ["BTC", "ETH", *extra[:8]]
    now = datetime.now(timezone.utc)

    parts: dict[str, Callable[[], Any]] = {
        f"coin:{c}": (lambda c=c: _cached(f"coin:{c}", 45.0, lambda: _spot(c)))
        for c in coins
    }
    for c in coins[:6]:
        parts[f"perp:{c}"] = (lambda c=c: _cached(f"perp:{c}", 120.0,
                                                   lambda: _perp(c)))
    parts["global"] = lambda: _cached("global", 240.0, _global)
    parts["sentiment"] = lambda: _cached("sentiment", 1800.0, _sentiment)
    parts["tradfi"] = lambda: _cached("tradfi", 240.0, _tradfi)
    parts["calendar"] = lambda: _calendar(now)

    def run(item):
        name, fn = item
        try:
            return name, fn(), ""
        except Exception as e:
            return name, None, f"{name}: {type(e).__name__}"

    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(run, parts.items()))

    out: dict = {"as_of": now.strftime("%Y-%m-%d %H:%M UTC"), "crypto": {}}
    missing = []
    for name, value, err in got:
        if err:
            missing.append(err)
        elif name.startswith("coin:"):
            out["crypto"][name[5:]] = value
        elif name.startswith("perp:"):
            out.setdefault("derivatives", {})[name[5:]] = value
        elif name == "global":
            out["crypto"].update(value)
        elif name == "sentiment":
            out["sentiment"] = value
        elif name == "tradfi":
            out["tradfi"] = value
        elif name == "calendar":
            out["calendar_high_impact"] = value
    if missing:
        out["unavailable"] = missing
    return out
