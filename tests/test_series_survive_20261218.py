"""Standing tasks survive a failed run; market checks get their data.

Prod, 2026-11 .. 12: every standing task the owner set up died the same
way — one run failed and the series was never queued again. Three of five
died of a deploy or a reboot landing mid-run ("interrupted by restart"),
one of an API timeout, one of an exhausted provider quota. Each time the
owner found out days later by asking "aren't you monitoring?".

The same weeks, the checks that did run wrote "DXY, yields, ETF flows,
derivatives: not confirmed" in report after report: the sources they
reached for refuse this server, or were asked for PEPEUSDT on a futures
market where PEPE trades as 1000PEPEUSDT.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from backend import scheduled_messages as sm


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "scheduled.jsonl"
    monkeypatch.setattr(sm, "_path", lambda: path)
    told = []
    monkeypatch.setattr(sm, "send_to_speaker",
                        lambda target, text, label="", **kw: told.append(
                            (target, text, label)) or (True, ""))
    return told


def _task(repeat="30m", meta=None, due=None):
    return sm.schedule(
        target_speaker="telegram:1", text="watch the market",
        due_at=_iso(due or datetime.now(timezone.utc) - timedelta(minutes=1)),
        requested_by="telegram:1", kind="agent_task", repeat=repeat,
        meta=meta or {"name": "market watch"})


def _pending():
    return [r for r in sm.list_all() if r["status"] == "pending"]


# ── a failed run does not end the series ────────────────────────────

def test_a_failed_run_queues_the_next_one(ledger, monkeypatch):
    _task()

    def boom(row):
        raise RuntimeError("OpenAI API error after 5 retries: timed out")
    monkeypatch.setattr(sm, "run_agent_task", boom)

    summary = sm.deliver_due()

    assert summary["failed"]
    nxt = _pending()
    assert len(nxt) == 1, "one failed run ended the series"
    meta = nxt[0]["meta"]
    assert meta["failed_in_a_row"] == 1
    assert meta["last_outcome"] == "failed"
    assert "timed out" in meta["last_error"]
    assert meta["failing_since"]
    assert not ledger, "a single failure is not worth a message"


def test_a_good_run_clears_the_failure_count(ledger, monkeypatch):
    _task(meta={"name": "w", "failed_in_a_row": 2,
                "failing_since": "2026-12-07T23:51:04Z",
                "last_error": "quota exhausted"})
    monkeypatch.setattr(sm, "run_agent_task", lambda row: ("silent", ""))

    sm.deliver_due()

    meta = _pending()[0]["meta"]
    assert "failed_in_a_row" not in meta
    assert "failing_since" not in meta
    assert "last_error" not in meta
    assert meta["last_outcome"] == "silent"


def test_a_restart_mid_run_does_not_end_the_series(ledger):
    row = _task()
    sm.mark_delivering(row["id"])

    assert sm.recover_stuck_deliveries() == 1

    rows = {r["id"]: r for r in sm.list_all()}
    assert rows[row["id"]]["status"] == "failed"
    assert rows[row["id"]]["last_error"] == "interrupted by restart"
    nxt = _pending()
    assert len(nxt) == 1, "a restart mid-run ended the series"
    assert nxt[0]["meta"]["last_error"] == "interrupted by restart"
    assert nxt[0]["meta"]["series"] == row["id"]


def test_a_one_off_that_fails_is_not_repeated(ledger, monkeypatch):
    _task(repeat="")
    monkeypatch.setattr(sm, "run_agent_task",
                        lambda row: (_ for _ in ()).throw(RuntimeError("x")))
    sm.deliver_due()
    assert _pending() == []


def test_a_cancelled_series_stays_cancelled_after_a_failure(ledger, monkeypatch):
    row = _task()

    def cancel_then_fail(r):
        sm.cancel(row["id"])
        raise RuntimeError("quota exhausted")
    monkeypatch.setattr(sm, "run_agent_task", cancel_then_fail)
    sm.deliver_due()
    assert _pending() == []


# ── when failures do not end, the series stops and says so ─────────

def test_a_series_failing_for_a_day_stops_and_tells_the_owner(ledger, monkeypatch):
    since = datetime.now(timezone.utc) - timedelta(hours=25)
    _task(meta={"name": "PEPE watch",
                "failed_in_a_row": sm.GIVE_UP_MIN_FAILURES - 1,
                "failing_since": _iso(since)})
    monkeypatch.setattr(sm, "run_agent_task",
                        lambda row: (_ for _ in ()).throw(
                            RuntimeError("Codex subscription quota exhausted")))

    summary = sm.deliver_due()

    assert _pending() == [], "a series that cannot succeed ran forever"
    assert summary.get("stopped")
    assert len(ledger) == 1
    target, text, _label = ledger[0]
    assert target == "telegram:1"
    assert "PEPE watch" in text and "quota exhausted" in text


def test_many_quick_failures_do_not_stop_a_series(ledger, monkeypatch):
    """A provider outage of a few hours must not end a half-hourly watch."""
    _task(meta={"name": "w", "failed_in_a_row": 10,
                "failing_since": _iso(datetime.now(timezone.utc)
                                      - timedelta(hours=5))})
    monkeypatch.setattr(sm, "run_agent_task",
                        lambda row: (_ for _ in ()).throw(RuntimeError("quota")))
    sm.deliver_due()
    assert len(_pending()) == 1
    assert _pending()[0]["meta"]["failed_in_a_row"] == 11
    assert not ledger


def test_a_repeating_message_that_fails_to_send_goes_on(ledger, monkeypatch):
    sm.schedule(target_speaker="telegram:1", text="drink water",
                due_at=_iso(datetime.now(timezone.utc) - timedelta(minutes=1)),
                requested_by="telegram:1", kind="message", repeat="daily")
    def failed_send(row):       # the real deliver() marks its row failed
        sm.mark_failed(row["id"], "send_text returned False")
        return False, "send_text returned False"
    monkeypatch.setattr(sm, "deliver", failed_send)
    sm.deliver_due()
    nxt = _pending()
    assert len(nxt) == 1 and nxt[0]["meta"]["failed_in_a_row"] == 1


# ── "are you monitoring?" sees the failures ────────────────────────

def test_the_list_shows_a_failing_series_and_its_inputs(ledger, monkeypatch):
    from backend import builtin_tools as bt
    from backend import roles
    _task(meta={"name": "w", "runs": 4, "last_run_at": "2026-12-07T23:51:04Z",
                "last_outcome": "failed", "failed_in_a_row": 2,
                "failing_since": "2026-12-07T23:21:04Z",
                "last_error": "quota exhausted",
                "inputs": [{"tool": "market_snapshot", "args": {}}]})
    token = roles.set_current_speaker("telegram:1")
    try:
        out = json.loads(bt._list_scheduled_handler())
    finally:
        roles.reset_current_speaker(token)
    entry = out["reminders"][0]
    assert entry["last_run_result"] == "failed"
    assert entry["failing"]["runs_in_a_row"] == 2
    assert entry["failing"]["last_error"] == "quota exhausted"
    assert entry["inputs"] == ["market_snapshot"]


# ── inputs: data fetched by code before every run ──────────────────

def _registered():
    from backend import builtin_tools as bt
    bt.register_builtin_tools()


def test_only_reading_tools_can_be_inputs():
    from backend.scheduled_runs import check_inputs
    _registered()
    ok, err = check_inputs([{"tool": "news", "args": {"topics": "crypto"}},
                            {"tool": "market_snapshot"}])
    assert err == "" and [i["tool"] for i in ok] == ["news", "market_snapshot"]
    # Judged by the call, not the name: `ls` reads, `rm` does not.
    assert check_inputs([{"tool": "terminal_exec", "args": {"command": "rm -f x"}}])[1]
    assert check_inputs([{"tool": "save_user_fact", "args": {"fact": "x"}}])[1]
    assert check_inputs([{"tool": "no_such_tool"}])[1]
    assert check_inputs('[{"tool": "news"}]')[0][0]["tool"] == "news"
    assert check_inputs("not json")[1]
    assert check_inputs(None) == ([], "")


def test_gathered_data_is_in_front_of_the_run(monkeypatch):
    from backend import scheduled_runs as bg
    from backend.tool_registry import get_registry
    _registered()
    reg = get_registry()
    monkeypatch.setattr(reg, "execute",
                        lambda name, args: (f'{{"tool": "{name}", "BTC": 86000}}', False))
    block = bg.gather([{"tool": "market_snapshot", "args": {"assets": "PEPE"}}],
                      "telegram:1")
    assert "BTC" in block and "market_snapshot" in block
    prompt = bg.run_prompt("check PEPE", gathered=block)
    assert "## Gathered for this run" in prompt
    assert prompt.index("## Gathered for this run") < prompt.index("## The task")


def test_a_task_run_receives_its_inputs(monkeypatch):
    from backend import agent as agent_mod
    from backend import scheduled_runs as bg
    seen = {}
    monkeypatch.setattr(bg, "gather", lambda inputs, target: "PRICES 123")

    class FakeAgent:
        def run(self, prompt, **kw):
            seen["prompt"] = prompt
            return type("A", (), {"answer": "[SILENT]"})()
    monkeypatch.setattr(agent_mod, "Agent", FakeAgent)
    row = {"id": "r1", "target_speaker": "telegram:1", "text": "check",
           "meta": {"inputs": [{"tool": "market_snapshot", "args": {}}]}}
    assert sm.run_agent_task(row) == ("silent", "")
    assert "PRICES 123" in seen["prompt"]


def test_schedule_task_stores_inputs_and_refuses_bad_ones(ledger, monkeypatch):
    from backend import builtin_tools as bt
    from backend import roles
    _registered()
    monkeypatch.setattr(roles, "current_role", lambda: "owner")
    token = roles.set_current_speaker("telegram:1")
    try:
        bad = json.loads(bt._schedule_task_handler(
            instruction="x", every="30m",
            inputs=[{"tool": "terminal_exec", "args": {"command": "rm x"}}]))
        good = json.loads(bt._schedule_task_handler(
            instruction="x", every="30m",
            inputs=[{"tool": "market_snapshot", "args": {"assets": "PEPE"}}]))
    finally:
        roles.reset_current_speaker(token)
    assert bad["ok"] is False
    assert good["ok"] is True and good["inputs"] == ["market_snapshot"]
    stored = _pending()[0]["meta"]["inputs"]
    assert stored == [{"tool": "market_snapshot", "args": {"assets": "PEPE"}}]


# ── the tools themselves ───────────────────────────────────────────

def test_news_and_markets_are_always_on_read_tools():
    from backend.tool_bundles import BASE_TOOLS
    from backend.tool_registry import ToolEffect, get_registry
    _registered()
    reg = get_registry()
    for name in ("news", "market_snapshot"):
        assert name in BASE_TOOLS
        assert reg.tools[name].resolve_semantics({}).effect == ToolEffect.READ


def test_a_low_priced_coin_is_found_on_the_1000_contract(monkeypatch):
    from backend.tools import markets
    asked = []

    def fake(url):
        asked.append(url)
        if "symbol=PEPEUSDT" in url and "fapi" in url:
            raise RuntimeError("400 Invalid symbol")
        if "premiumIndex" in url:
            return {"lastFundingRate": "0.0001", "markPrice": "0.0037"}
        if "openInterest" in url:
            return {"openInterest": "1000000"}
        return [{"longShortRatio": "2.1"}]
    monkeypatch.setattr(markets, "_get_json", fake)
    out = markets._perp("PEPE")
    assert out["contract"] == "1000PEPEUSDT"
    assert out["funding_rate_pct"] == 0.01
    assert out["long_short_accounts"] == 2.1


def test_a_dead_source_is_named_not_guessed(monkeypatch):
    from backend.tools import markets
    monkeypatch.setattr(markets, "_cache", {})

    def fake(url):
        if "cnbc" in url:
            raise RuntimeError("blocked")
        if "binance.vision" in url:
            return {"lastPrice": "86000", "priceChangePercent": "-1.2",
                    "highPrice": "87000", "lowPrice": "85000",
                    "quoteVolume": "1000"}
        raise RuntimeError("down")
    monkeypatch.setattr(markets, "_get_json", fake)
    out = markets.snapshot("PEPE")
    assert out["crypto"]["BTC"]["price"] == 86000
    assert "PEPE" in out["crypto"]
    assert "tradfi" not in out
    assert any(u.startswith("tradfi") for u in out["unavailable"])


def test_a_feed_is_read_in_the_encoding_it_declares():
    from backend.tools.news import parse_feed
    xml = ('<?xml version="1.0" encoding="ISO-8859-1"?><rss><channel><item>'
           '<title>Caf\xe9 prices \x96 up</title><link>https://x/1</link>'
           '<pubDate>Fri, 18 Dec 2026 09:00:00 GMT</pubDate></item>'
           '</channel></rss>').encode("latin-1")
    items = parse_feed(xml, "X")
    assert items[0]["title"].startswith("Café")
    assert "\ufffd" not in items[0]["title"]
    assert items[0]["when"] == datetime(2026, 12, 18, 9, tzinfo=timezone.utc)


def test_atom_and_google_news_items_are_read():
    from backend.tools.news import parse_feed
    atom = (b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Fed holds'
            b'</title><link href="https://x/2"/><updated>2026-12-18T08:00:00Z'
            b'</updated></entry></feed>')
    assert parse_feed(atom, "A")[0]["url"] == "https://x/2"
    gn = (b'<rss><channel><item><title>BTC slides - Reuters</title>'
          b'<link>https://n/1</link><source>Reuters</source>'
          b'<pubDate>Fri, 18 Dec 2026 07:00:00 GMT</pubDate></item></channel></rss>')
    item = parse_feed(gn, "Google News")[0]
    assert item["title"] == "BTC slides" and item["source"] == "Reuters"


def test_headlines_name_unknown_topics_and_failed_feeds(monkeypatch):
    from backend.tools import news
    now = datetime.now(timezone.utc)

    def fake_fetch(source, url):
        if source == "BBC":
            return [], "BBC: HTTP 403"
        return [{"title": f"{source} story", "url": url, "source": source,
                 "when": now - timedelta(minutes=5)}], ""
    monkeypatch.setattr(news, "_fetch", fake_fetch)
    out = news.headlines(topics="world, astrology", hours=2)
    assert out["unknown_topics"] == ["astrology"]
    assert "BBC: HTTP 403" in out["unavailable"]
    assert out["count"] >= 1 and out["items"][0]["age"] == "5m"
