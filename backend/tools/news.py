"""Recent headlines, newest first — read from the publishers' own feeds.

Why this exists (prod, 2026-10-28 .. 11-12). The owner asked for position
monitoring that weighs news, macro and geopolitics. For two weeks the
half-hourly checks reported "news: not checked". They had tried: web_search
answered "PEPE price November 9 2026 latest market news" with a Google
Chrome help page, a travel guide to Oslo and a paper on Lake Sevan, and its
one news engine returned three undated results for "bitcoin" in the last
day. A withdrawal halt at Binance moved the market for eight hours before
the owner asked what had happened.

News sites publish feeds. Reading them is dated, sourced and free, and it
does not depend on what a search engine decides a query means. Measured
from the box the same morning: 30 of 33 feeds answered in under a second,
their newest items minutes old.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import quote_plus
from xml.etree import ElementTree

import httpx

from .web_search import BROWSER_UA

log = logging.getLogger(__name__)

# name -> [(source, feed url)]. A topic is a desk, not a keyword filter: what
# these feeds carry is what an editor on that desk thought mattered.
TOPICS: dict[str, list[tuple[str, str]]] = {
    "crypto": [
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Cointelegraph", "https://cointelegraph.com/rss"),
        ("The Block", "https://www.theblock.co/rss.xml"),
        ("Decrypt", "https://decrypt.co/feed"),
        ("Bitcoin Magazine", "https://bitcoinmagazine.com/feed"),
    ],
    "markets": [
        ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
        ("CNBC Economy", "https://www.cnbc.com/id/20910258/device/rss/rss.html"),
        ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
        ("ForexLive", "https://www.forexlive.com/feed/news"),
        ("FXStreet", "https://www.fxstreet.com/rss/news"),
        ("Investing.com", "https://www.investing.com/rss/news_14.rss"),
        ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml"),
    ],
    "world": [
        ("BBC", "https://feeds.bbci.co.uk/news/world/rss.xml"),
        ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
        ("The Guardian", "https://www.theguardian.com/world/rss"),
        ("France 24", "https://www.france24.com/en/rss"),
        ("Google News",
         "https://news.google.com/rss/headlines/section/topic/WORLD?hl=en-US&gl=US&ceid=US:en"),
    ],
    "business": [
        ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
        ("Financial Times", "https://www.ft.com/world?format=rss"),
        ("Google News",
         "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en"),
    ],
    "tech": [
        ("Google News",
         "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-US&gl=US&ceid=US:en"),
        ("The Verge", "https://www.theverge.com/rss/index.xml"),
    ],
}
DEFAULT_TOPICS = ("world", "markets")
_CACHE_SECONDS = 180.0
_PER_SOURCE = 5
_cache: dict[str, tuple[float, list[dict]]] = {}
_cache_lock = threading.Lock()
_CYRILLIC = re.compile(r"[Ѐ-ӿ]")
_TAG = re.compile(r"<[^>]+>")


def _when(raw: str) -> Optional[datetime]:
    """A feed's date in UTC, or None. RFC 822, ISO 8601, or bare
    'YYYY-MM-DD HH:MM:SS' (taken as UTC)."""
    s = (raw or "").strip()
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)
    except (TypeError, ValueError, IndexError):
        dt = None
    if dt is None:
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T", 1))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_feed(xml, source: str) -> list[dict]:
    """Items of an RSS / Atom / RDF feed: title, url, source, when (UTC).

    Give it the response BYTES: the parser then honours the encoding the
    feed declares. Decoded by guess first, some feeds came out with U+FFFD
    where their non-ASCII letters were."""
    raw = xml if isinstance(xml, (bytes, bytearray)) else str(xml).encode("utf-8", "replace")
    try:
        root = ElementTree.fromstring(raw)
    except ElementTree.ParseError:
        return []
    out = []
    for node in root.iter():
        if _local(node.tag) not in ("item", "entry"):
            continue
        title = url = when = src = ""
        for child in node:
            name, text = _local(child.tag), (child.text or "").strip()
            if name == "title":
                title = _TAG.sub("", text)
            elif name == "link":
                url = url or text or (child.get("href") or "")
            elif name in ("pubdate", "published", "updated", "date") and not when:
                when = text
            elif name == "source":
                src = text
        title = " ".join(title.split())
        if not title:
            continue
        # Google News appends the publisher to the headline and names it too.
        if src and title.endswith(f" - {src}"):
            title = title[: -len(src) - 3].rstrip()
        out.append({"title": title, "url": url.strip(), "source": src or source,
                    "when": _when(when)})
    return out


def _fetch(source: str, url: str) -> tuple[list[dict], str]:
    """(items, error) for one feed, cached for a few minutes: several
    scheduled checks in one tick read the same desks."""
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(url)
        if hit and hit[0] > now:
            return hit[1], ""
    try:
        r = httpx.get(url, timeout=httpx.Timeout(8.0, connect=4.0),
                      follow_redirects=True,
                      headers={"User-Agent": BROWSER_UA, "Accept": "*/*"})
        if r.status_code >= 400:
            return [], f"{source}: HTTP {r.status_code}"
        items = parse_feed(r.content, source)
    except Exception as e:
        return [], f"{source}: {type(e).__name__}"
    if not items:
        return [], f"{source}: no items"
    with _cache_lock:
        _cache[url] = (now + _CACHE_SECONDS, items)
    return items, ""


def _search_url(query: str, hours: float) -> str:
    window = f"{max(1, round(hours))}h" if hours <= 48 else f"{max(1, round(hours / 24))}d"
    loc = ("hl=ru&gl=RU&ceid=RU:ru" if _CYRILLIC.search(query)
           else "hl=en-US&gl=US&ceid=US:en")
    return f"https://news.google.com/rss/search?q={quote_plus(f'{query} when:{window}')}&{loc}"


def _age(delta: timedelta) -> str:
    minutes = max(0, int(delta.total_seconds() // 60))
    if minutes < 60:
        return f"{minutes}m"
    if minutes < 48 * 60:
        return f"{minutes // 60}h{minutes % 60:02d}m"
    return f"{minutes // 1440}d"


def headlines(query: str = "", topics="", hours: float = 24,
              limit: int = 15) -> dict:
    """Headlines of the last `hours`, newest first. Never raises."""
    try:
        hours = min(max(float(hours or 24), 0.25), 24 * 30)
    except (TypeError, ValueError):
        hours = 24.0
    try:
        limit = min(max(int(limit or 15), 1), 60)
    except (TypeError, ValueError):
        limit = 15
    query = (query or "").strip()
    if isinstance(topics, str):
        topics = [t for t in re.split(r"[,\s;]+", topics) if t]
    wanted = [str(t).strip().lower() for t in (topics or []) if str(t).strip()]
    unknown = [t for t in wanted if t not in TOPICS]
    wanted = [t for t in wanted if t in TOPICS]
    if not wanted and not query:
        wanted = list(DEFAULT_TOPICS)

    jobs: list[tuple[str, str]] = []
    for t in wanted:
        jobs.extend(TOPICS[t])
    if query:
        jobs.append((f"search “{query}”", _search_url(query, hours)))
    with ThreadPoolExecutor(max_workers=min(8, len(jobs) or 1)) as pool:
        results = list(pool.map(lambda j: _fetch(*j), jobs))

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours)
    failed = [err for _items, err in results if err]
    seen: set[str] = set()
    pool_items: list[dict] = []
    for items, _err in results:
        for it in items:
            if it["when"] is None or it["when"] < cutoff or it["when"] > now + timedelta(minutes=10):
                continue
            key = re.sub(r"[^a-z0-9а-я]+", "", it["title"].lower())[:70]
            if not key or key in seen:
                continue
            seen.add(key)
            pool_items.append(it)
    pool_items.sort(key=lambda it: it["when"], reverse=True)
    # No one desk fills the page: the point of several is a second view.
    per_source: dict[str, int] = {}
    picked = []
    for it in pool_items:
        n = per_source.get(it["source"], 0)
        if n >= _PER_SOURCE and len(per_source) > 1:
            continue
        per_source[it["source"]] = n + 1
        picked.append(it)
        if len(picked) >= limit:
            break

    out: dict = {
        "as_of": now.strftime("%Y-%m-%d %H:%M UTC"),
        "window_hours": hours,
        "count": len(picked),
        "items": [{
            "age": _age(now - it["when"]),
            "time": it["when"].strftime("%m-%d %H:%M UTC"),
            "source": it["source"],
            "title": it["title"][:220],
            "url": it["url"],
        } for it in picked],
    }
    if query:
        out["query"] = query
    if wanted:
        out["topics"] = wanted
    if unknown:
        out["unknown_topics"] = unknown
        out["known_topics"] = sorted(TOPICS)
    if failed:
        out["unavailable"] = failed[:8]
    if not picked:
        out["note"] = ("No headlines in this window from the feeds that answered. "
                       "Widen `hours` or change the query; this is not evidence "
                       "that nothing happened.")
    return out
