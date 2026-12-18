"""Channel integrations — Telegram, etc.

Manages external messaging channels that forward messages to the agent
and relay answers back. Channel configs are stored in knowledge/channels.json.
"""
from __future__ import annotations

import asyncio
import html as _html
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from . import paths

log = logging.getLogger(__name__)

# Engine-relative ROOT kept for legacy imports; channel state lives
# with the user's other knowledge data, never inside the engine repo.
ROOT = paths.repo_root()

# Eager value for backward compat — existing callers that import
# `CHANNELS_PATH` keep working. Tests that monkeypatch this
# attribute STILL win because `_resolve_channels_path` reads it
# back via the module namespace.
CHANNELS_PATH = paths.knowledge_dir() / "channels.json"


def _resolve_channels_path() -> Path:
    """Audit fix: a previous version of this module bound
    `CHANNELS_PATH = paths.knowledge_dir() / "channels.json"` at
    import time. Tests that monkeypatched HRANT_DATA_DIR AFTER
    import got a phantom mismatch — the module kept writing to the
    dev's real ~/.hrant/data/channels.json instead of the
    tmp_path the test set up.

    Now `_load_channels` / `_save_channels` call THIS helper which
    re-reads the module attribute (so test setattr wins) AND
    re-resolves via paths.knowledge_dir() (so HRANT_DATA_DIR env
    changes win). Cost: a couple of env lookups per call, never
    on a hot path."""
    import sys as _sys
    module = _sys.modules.get(__name__)
    override = getattr(module, "CHANNELS_PATH", None) if module else None
    if override is not None and isinstance(override, Path):
        return override
    return paths.knowledge_dir() / "channels.json"


def _recent_tts_failures(days: int = 7) -> int:
    """How many TTS failures were recorded in the last `days` days."""
    try:
        import time as _time
        from .provider_error_log import read_all
        cutoff = _time.time() - days * 86400
        return sum(
            1 for r in read_all()
            if str(r.get("provider") or "").startswith("tts:")
            and float(r.get("ts") or 0) >= cutoff
        )
    except Exception:
        return 0


def _queue_tts_self_repair(speaker_id: str, last_error: str, spoken_chars: int = 0) -> None:
    """Queue a one-shot background self-repair task when TTS fails after a turn."""
    if not last_error or last_error.startswith("no installed voice can speak"):
        return
    try:
        import sys as _sys
        from datetime import timedelta, timezone
        from . import roles, scheduled_messages
        owner = roles.primary_owner() or (speaker_id if roles.is_owner(speaker_id) else "")
        if not owner:
            return
        tag = "auto-repair:tts"
        if any((r.get("meta") or {}).get("tag") == tag for r in scheduled_messages.list_pending()):
            return
        py = _sys.executable or "python3"
        failures = _recent_tts_failures()
        recurring = failures >= 2
        length_note = (
            f" The failed reply was {spoken_chars} characters long — reproduce "
            f"with text of that length, not a two-word phrase that passes anyway."
            if spoken_chars else ""
        )
        if recurring:
            verdict = (
                f"This is NOT a one-off: {failures} TTS failures were recorded in the "
                "last 7 days, so a passing short probe proves nothing. Find the root "
                "cause in the code path (`backend/tts.py`, `backend/channels.py`) and "
                "fix it with `propose_self_modification`; then report to the user what "
                "the cause was and what you changed. Do not answer [SILENT]."
            )
        else:
            verdict = (
                "If it was a first, transient blip and a probe of realistic length "
                "succeeds, answer [SILENT]."
            )
        due = (datetime.now(timezone.utc) + timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        scheduled_messages.schedule(
            target_speaker=owner,
            requested_by="system:auto-repair",
            due_at=due,
            kind="agent_task",
            meta={"tag": tag, "name": "TTS self-repair", "recent_failures": failures},
            text=(
                f"Voice synthesis (TTS) just failed after a reply ({last_error}).{length_note} "
                "Diagnose and fix TTS now using your tools (`terminal_exec`, `run_python`, "
                "`read_file`, `propose_self_modification`, `acknowledge_provider_issue`). "
                f"The service's interpreter is `{py}` (plain `python` is not on PATH). "
                "Check the journal (`journalctl --user -u hrant`), the `edge-tts` version, "
                "`tts_config.json`, and `backend/tts.py`; time "
                "`from backend.tts import SYNTHESIZER; SYNTHESIZER.reset(); "
                "SYNTHESIZER.synthesize(text)` several times with realistic text. "
                f"{verdict} Call `acknowledge_provider_issue('tts', resolution)` only "
                "after the fix is verified."
            ),
        )
    except Exception as e:
        log.debug("tts self-repair not queued: %s", e)


class _ConflictNoiseFilter(logging.Filter):
    """Collapse python-telegram-bot's `Conflict: terminated by other
    getUpdates request` storms into a single warning line.

    Background: a uvicorn `--reload` race spawns a fresh poller before
    the old child finishes its in-flight long-poll. Telegram
    cancels the old `getUpdates` with `Conflict`; the lib's
    `network_retry_loop` then logs a 30-line stack trace at ERROR
    level on every retry until the situation resolves (usually
    seconds). The trace is alarming but harmless.

    It also collapses transient NETWORK blips during long-poll (httpx
    ConnectError / ReadTimeout / RemoteProtocolError while calling
    `getUpdates`): those throw a full ERROR traceback every time the
    connection to api.telegram.org hiccups, yet the lib retries and recovers
    on its own. We keep one throttled line so a genuine, sustained outage is
    still visible without burying the log in stack traces (2026-06-20 logs).

    This filter:
      - Drops the stack trace (sets `exc_info` and `exc_text` to None).
      - Throttles repeats: emits one short WARNING per minute even
        if the lib retries every few seconds.
      - Lets all other records through unchanged.
    """

    THROTTLE_SECONDS = 60.0
    # Transient network exception type names (matched by name to avoid an
    # httpx/httpcore import here). The lib retries all of these.
    _TRANSIENT_NET = (
        "ConnectError", "ConnectTimeout", "ReadTimeout", "ReadError",
        "WriteError", "PoolTimeout", "RemoteProtocolError", "NetworkError",
        "ConnectionError", "TimeoutException",
    )

    def __init__(self) -> None:
        super().__init__()
        self._last_log_at: float = 0.0

    def _exc_name(self, record: logging.LogRecord) -> str:
        if record.exc_info and record.exc_info[1] is not None:
            return type(record.exc_info[1]).__name__
        return ""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage() if record.args else (record.msg or "")
        exc_str = str(record.exc_info[1]) if record.exc_info else ""
        is_conflict = "Conflict" in msg or "Conflict" in exc_str
        is_transient_net = (
            "polling for updates" in msg
            and self._exc_name(record) in self._TRANSIENT_NET
        )
        if not is_conflict and not is_transient_net:
            return True
        now = time.time()
        if now - self._last_log_at < self.THROTTLE_SECONDS:
            return False
        self._last_log_at = now
        record.levelno = logging.WARNING
        record.levelname = "WARNING"
        if is_conflict:
            record.msg = (
                "Telegram poll preempted by another getUpdates consumer "
                "(Conflict). Usually a dev-reload race; the lib retries. "
                "If it persists, check for a duplicate backend with the "
                "same TELEGRAM token."
            )
        else:
            record.msg = (
                "Telegram polling hit a transient network error (%s); the "
                "lib retries automatically. Only a concern if sustained."
                % (self._exc_name(record) or "network")
            )
        record.args = ()
        record.exc_info = None
        record.exc_text = None
        return True


# Install once, on the python-telegram-bot Updater logger that emits
# the noisy traceback. Module-level so it survives bot restarts within
# the same process.
_TG_UPDATER_LOG = logging.getLogger("telegram.ext.Updater")
if not any(isinstance(f, _ConflictNoiseFilter) for f in _TG_UPDATER_LOG.filters):
    _TG_UPDATER_LOG.addFilter(_ConflictNoiseFilter())


# --------------- storage ---------------

def _load_channels() -> list[dict]:
    p = _resolve_channels_path()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data.get("channels", [])
        except Exception:
            return []
    return []


def _save_channels(channels: list[dict]) -> None:
    p = _resolve_channels_path()
    # C3: atomic .tmp + rename. channels.json carries the bot tokens
    # + allowed-user lists; a torn write would either kill all channel
    # config (next _load reads garbage, returns []) or land somewhere
    # that no longer parses.
    paths.write_atomic_json(p, {"channels": channels})


def get_channels() -> list[dict]:
    return _load_channels()


def get_channel(channel_id: str) -> Optional[dict]:
    for ch in _load_channels():
        if ch["id"] == channel_id:
            return ch
    return None


def save_channel(channel: dict) -> dict:
    """Create or update a channel config."""
    channels = _load_channels()

    existing = None
    for i, ch in enumerate(channels):
        if ch["id"] == channel["id"]:
            existing = i
            break

    channel.setdefault("created", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    channel["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if existing is not None:
        channels[existing] = channel
    else:
        channels.append(channel)

    _save_channels(channels)
    return channel


def delete_channel(channel_id: str) -> bool:
    channels = _load_channels()
    new = [ch for ch in channels if ch["id"] != channel_id]
    if len(new) == len(channels):
        return False
    _save_channels(new)
    return True


# --------------- Telegram bot ---------------


# Whitelist of agent progress events that may surface to the user.
# The agent emits ~30 different event names (core, chat, strategy,
# tool_starting, found, learning, learned, solve, verify, memory_save,
# cleanup, etc.). Most of those are internal pipeline trace — surfacing
# them in chat reads like a debug log spilled into the conversation.
# We keep only events that name a user-visible action ("searching the
# web", "reading source code") and translate them into a short
# human-readable label. Everything else collapses into the generic
# "🧠 Thinking…" tick so the user still sees the bot is alive.
_USER_VISIBLE_PROGRESS_EVENTS: dict[str, str] = {
    "learning": "📚 Learning a new topic",
    "learned": "📚 Saved a note",
    "subtask": "🧩 Subtask",
    "tool_starting": "🔧 Using a tool",
    "self_critic": "🔁 Re-checking the answer",
    "found": "📎 Found relevant notes",
}


class _TgProgressStream:
    """Streams agent progress as a Hermes-style RUNNING LIST of tool
    calls in a single Telegram message, updated in near-real-time
    by editing the placeholder.

    Layout (matches Hermes screenshots):

        📚 skill_view: "polymarket-trading"
        📚 skill_view: "polymarket"
        🔍 search_files: "def best_bid_ask|edge|scan_and_trade|..."
        📄 read_file: "/home/hrant/.hermes/scripts/polymarke..." (×2)
        🔧 patch: "/home/hrant/.hermes/scripts/polymarke..." (×9)
        ⌨️ terminal: "python3 /home/hrant/.hermes/scripts/p..."

    The block STAYS in chat after the final answer arrives — the
    caller doesn't delete it. The user's push notification is
    triggered by the SEPARATE final answer message (fresh reply,
    not an edit of this block). That gives both visible thinking
    trace AND a normal push notification.

    Consecutive duplicate tool calls (same name + same preview text)
    collapse to a single line with `(×N)` count.

    Threading + throttling: same as before — edits are coalesced to
    at most one per `EDIT_INTERVAL_SEC` to stay within Telegram's
    rate limit; events arriving mid-throttle are reflected in the
    next scheduled edit.
    """

    EDIT_INTERVAL_SEC = 1.2
    # Max entries shown in the block. Older calls collapse into an
    # "… (+N earlier)" tail so the message stays under Telegram's
    # 4096-char cap even on 50+ tool turns.
    MAX_ENTRIES = 30

    def __init__(self, bot: Any, chat_id: int, message_id: int, loop: Any):
        self.bot = bot
        self.chat_id = chat_id
        self.message_id = message_id
        self.loop = loop
        # Running list of tool entries: each {"icon", "name",
        # "preview", "count"}. Last-write-wins consecutive dedup.
        self._entries: list[dict] = []
        # Latest non-tool stage label (rare; only when no tools
        # have fired yet). Acts as the placeholder header when the
        # entries list is still empty.
        self._stage_label: str = "🧠 Thinking…"
        self._lock = threading.Lock()
        self._last_edit = 0.0
        self._pending = False
        self._closed = False
        # Track total entries seen (incl. collapsed) for the
        # "+ N earlier" tail line. Distinct from len(self._entries)
        # which is what's currently displayed.
        self._total_seen = 0

    def push(self, event: str, message: str, tool_call: Any = None) -> None:
        """Sync entry point — called from the agent thread.

        Three signature variants are tolerated for legacy callers:
            push(event, message)
            push(event, message, tool_call=...)

        Tool events (event in {"tool", "tool_starting", "tool_error"})
        get a structured entry added to the running list. Non-tool
        events fall back to the old stage-label header — only shown
        when the entries list is empty.
        """
        if self._closed:
            return
        if event in ("tool", "tool_starting", "tool_error") and tool_call is not None:
            # Pull name + args from either an attribute object or dict.
            name = getattr(tool_call, "name", None) or (
                tool_call.get("name") if isinstance(tool_call, dict) else None
            )
            args = getattr(tool_call, "args", None) or (
                tool_call.get("args") if isinstance(tool_call, dict) else None
            )
            if not name:
                return
            from .tg_format import (
                tool_icon as _tool_icon,
                arg_preview as _arg_preview,
            )
            icon = _tool_icon(name)
            # For tool errors, mark with a red dot so the user
            # spots the failure immediately.
            if event == "tool_error":
                icon = "❌"
            preview = _arg_preview(name, args)
            # Tool-call lifecycle: a SINGLE execution produces TWO
            # progress events — `tool_starting` (fired by the runner
            # BEFORE calling the tool) and `tool` / `tool_error`
            # (fired by the `on_tool_call` callback AFTER the result
            # is back). Both carry the same name + args. Pre-fix,
            # the coalescer treated each as a separate call and the
            # user saw `(×2)` next to every line in the trace block,
            # looking exactly like the LLM was running each tool
            # twice. It wasn't — one execution, two events.
            #
            # Rules (in order):
            #   1. `tool_starting` matching the last entry's (name,
            #      preview) — count += 1 and clear `_completed`
            #      (the second iteration's lifecycle has begun).
            #   2. `tool` / `tool_error` matching the last entry
            #      that is NOT yet completed — lifecycle update:
            #      seal it (`_completed=True`), flip icon to ❌ on
            #      error. NO count change — that was the same exec.
            #   3. `tool` / `tool_error` matching the last entry
            #      that IS already completed — a second completion
            #      for the same call (genuine duplicate execution).
            #      count += 1.
            #   4. Anything else — open a new entry.
            with self._lock:
                self._total_seen += 1
                last = self._entries[-1] if self._entries else None
                matches_last = (
                    last is not None
                    and last["name"] == name
                    and last["preview"] == preview
                )
                if matches_last and event == "tool_starting":
                    # Rule 1: next-iter exec start.
                    last["count"] += 1
                    last["_completed"] = False
                    last["icon"] = icon
                elif (
                    matches_last
                    and event in ("tool", "tool_error")
                    and not last.get("_completed", False)
                ):
                    # Rule 2: lifecycle completion of the same exec.
                    if event == "tool_error":
                        last["icon"] = "❌"
                    last["_completed"] = True
                elif (
                    matches_last
                    and event in ("tool", "tool_error")
                    and last.get("_completed", False)
                ):
                    # Rule 3: a second completion for the same args —
                    # the LLM ran the same tool back-to-back without
                    # an intervening tool_starting (some legacy code
                    # paths emit only `tool`). Coalesce.
                    if event == "tool_error":
                        last["icon"] = "❌"
                    last["count"] += 1
                else:
                    self._entries.append({
                        "icon": icon, "name": name,
                        "preview": preview, "count": 1,
                        "_completed": event in ("tool", "tool_error"),
                    })
            self._schedule_edit()
            return

        # Non-tool event — update the stage label IF this event is
        # whitelisted for user-visible rendering. Internal pipeline
        # noise (core, strategy, memory_save, …) stays out.
        label = _USER_VISIBLE_PROGRESS_EVENTS.get(event)
        if label is None:
            return
        detail = (message or "").strip()
        line = f"{label}: {detail}" if detail else label
        if len(line) > 120:
            line = line[:119] + "…"
        with self._lock:
            self._stage_label = line
        self._schedule_edit()

    def _schedule_edit(self) -> None:
        try:
            asyncio.run_coroutine_threadsafe(self._maybe_edit(), self.loop)
        except Exception:
            pass

    def _render(self) -> str:
        """Compose the current snapshot for the placeholder message.

        Layout:
          (when no tool entries yet) → stage label, e.g. "🧠 Thinking…"
          (with entries)             → one line per entry, with
                                       "… (+N earlier)" tail when
                                       capped.
        """
        with self._lock:
            entries = list(self._entries)
            stage = self._stage_label
        if not entries:
            return stage
        from .tg_format import format_tool_entry_line as _line
        lines: list[str] = []
        # If we ever capped older entries, surface that count at the
        # top. Otherwise stage_label is implicit ("Thinking…" without
        # any tools yet would have shown the stage line; once tools
        # fire it's redundant noise).
        if len(entries) > self.MAX_ENTRIES:
            dropped = len(entries) - self.MAX_ENTRIES
            lines.append(f"… (+{dropped} earlier)")
            entries = entries[-self.MAX_ENTRIES:]
        for e in entries:
            lines.append(_line(e["icon"], e["name"], e["preview"], e["count"]))
        return "\n".join(lines)

    async def _maybe_edit(self) -> None:
        now = time.time()
        wait = self.EDIT_INTERVAL_SEC - (now - self._last_edit)
        if wait > 0:
            # Coalesce: if a deferred flush is already pending, drop this one.
            if self._pending:
                return
            self._pending = True
            try:
                await asyncio.sleep(wait)
            finally:
                self._pending = False
        self._last_edit = time.time()
        await self._edit(self._render())

    async def _edit(self, text: str) -> None:
        try:
            await self.bot.edit_message_text(
                chat_id=self.chat_id,
                message_id=self.message_id,
                text=text,
            )
        except Exception:
            # Swallow — Telegram occasionally returns "message not modified"
            # or 429 on bursts; both are non-fatal for a progress stream.
            pass

    async def freeze(self) -> None:
        """Stop accepting updates and flush ONE final edit so the
        block reflects the complete tool trace. The placeholder STAYS
        in chat — it's the Hermes-style thinking trace. The caller
        sends the actual final answer as a fresh reply_text below
        (that's what triggers the user's push notification)."""
        self._closed = True
        # One last flush — earlier edits may have been throttled.
        try:
            await self._edit(self._render())
        except Exception:
            pass

    async def finalize(self, summary: str) -> None:
        """Legacy fallback — replace placeholder content entirely.
        Used by call sites that want the old "edit-in-place final
        answer" behaviour. The Hermes-style flow uses `freeze()`
        instead so the thinking block stays as a record."""
        self._closed = True
        await self._edit(summary[:4000])

    async def delete_placeholder(self) -> bool:
        """Legacy delete-and-resend flow. Kept for callers that
        want to remove the placeholder before sending the final
        answer. The Hermes-style flow prefers `freeze()` so the
        trace stays visible."""
        self._closed = True
        try:
            await self.bot.delete_message(
                chat_id=self.chat_id,
                message_id=self.message_id,
            )
            return True
        except Exception:
            return False


# Telegram MEDIA: convention — agent writes `MEDIA:/abs/path/to/file`
# on its own line and the bridge converts each one to a real
# attachment. Path is required to be absolute (relative paths are
# ambiguous across the agent process / bot process), and limited
# to whitelisted parent dirs so a hallucinated `MEDIA:/etc/shadow`
# can't leak host files.
import re as _re_media
_MEDIA_LINE_RE = _re_media.compile(r"^[ \t]*MEDIA:[ \t]*([^\r\n]+?)[ \t]*$", _re_media.MULTILINE)
_MEDIA_VIDEO_EXTS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".m4v"})
_MEDIA_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})
_MEDIA_AUDIO_EXTS = frozenset({".mp3", ".m4a", ".ogg", ".oga", ".wav", ".flac"})


# Files that must never leave the box as an attachment, no matter which
# allowed root they sit in (2026-08-08 audit). data_dir used to be allowed
# wholesale, and the secrets live inside it: `.env` and
# `knowledge/channels.json` (the live bot token) both passed the check, and
# `_strip_and_send_media` strips the MEDIA: line from the visible reply, so
# the exfiltration left no trace in the message body.
_MEDIA_SECRET_NAMES = frozenset({
    ".env", "channels.json", "roles.json", "pairing.json",
    "active_model.json", "router_state.json", "credentials.json",
})


def _origin_name(origin) -> str:
    """Who a forwarded message came from, as Telegram tells it."""
    for attr in ("sender_user", "sender_chat", "chat"):
        obj = getattr(origin, attr, None)
        if obj is not None:
            name = (getattr(obj, "full_name", None) or getattr(obj, "title", None)
                    or getattr(obj, "username", None))
            if name:
                return str(name)
    return str(getattr(origin, "sender_user_name", None)
               or getattr(origin, "author_signature", None) or "someone")


def _media_kind(msg) -> str:
    for kind in ("photo", "voice", "audio", "video", "video_note", "document",
                 "sticker", "animation"):
        if getattr(msg, kind, None):
            return kind.replace("_", " ")
    return ""


def reply_context(msg, *, bot_user_id: Optional[int] = None) -> str:
    """What a Telegram message refers to, written for the agent.

    The handler read only the message's own text, so a reply was a sentence
    with no referent: on 2026-10-23 the owner answered the evening market
    review with "что по ПП? покупать или нет?", the agent never saw the
    review it was answering, and asked twice which coin he meant. A quote
    (the selected part), the replied-to message, an external reply and a
    forward all carry the context the person is pointing at. Labels are in
    English; the quoted words stay as written."""
    parts: list[str] = []
    origin = getattr(msg, "forward_origin", None)
    if origin is not None:
        parts.append(f"[Forwarded by the user; originally from {_origin_name(origin)}]")
    reply = getattr(msg, "reply_to_message", None)
    external = getattr(msg, "external_reply", None)
    src = reply or external
    if src is None:
        return "\n".join(parts)
    who = "a message"
    sender = getattr(reply, "from_user", None) if reply is not None else None
    me = getattr(msg, "from_user", None)
    if sender is not None:
        if bot_user_id and getattr(sender, "id", None) == bot_user_id:
            who = "your own earlier message"
        elif me is not None and getattr(sender, "id", None) == getattr(me, "id", None):
            who = "their own earlier message"
        else:
            who = f"a message from {getattr(sender, 'full_name', None) or 'someone'}"
    elif external is not None:
        who = "a message from another chat"
    quoted = (getattr(getattr(msg, "quote", None), "text", "") or "").strip()
    full = ((getattr(reply, "text", None) or getattr(reply, "caption", None) or "")
            if reply is not None else "").strip()
    kind = _media_kind(src)
    if quoted:
        parts.append(f"[The user is replying to {who}, quoting this part:\n«{quoted[:1500]}»]")
    elif full:
        if len(full) > 2500:
            full = full[:2500] + " …"
        parts.append(f"[The user is replying to {who}:\n«{full}»]")
    if kind:
        lead = ("The message they replied to" if (quoted or full)
                else f"The user is replying to {who}, which")
        parts.append(f"[{lead} contains a {kind}; it is attached to this "
                     f"turn when it could be fetched.]")
    if not quoted and not full and not kind:
        parts.append(f"[The user is replying to {who}.]")
    return "\n".join(parts)


def with_failed_downloads(text: str, failed: list[str]) -> str:
    """Put what the user sent but could not be downloaded in front of the
    turn. Without it the agent saw four parts of a six-part archive and told
    the owner, twice, that he had not sent the other two (2026-10-28)."""
    if not failed:
        return text
    note = ("[The user sent these, but downloading them from Telegram failed: "
            + "; ".join(failed) + ". Say which file did not arrive and ask "
            "them to send that file again; do not say they did not send it.]")
    return f"{note}\n\n{text}" if text else note


def _media_path_is_safe(p: Path) -> bool:
    """Allow attachments from the delivery directories only — guards against
    `MEDIA:/etc/...` host-file leaks AND against the higher-value target the
    old whole-data_dir allowlist exposed: the agent's own secrets."""
    try:
        rp = p.resolve()
    except Exception:
        return False
    if not rp.is_absolute() or not rp.exists() or not rp.is_file():
        return False
    # Never a dotfile, never a known secret, anywhere.
    if rp.name.startswith(".") or rp.name.lower() in _MEDIA_SECRET_NAMES:
        return False
    # Only the DELIVERY directories, not the whole data dir. outbox is where
    # the agent is told to put things it means the owner to receive; the rest
    # of data_dir is its private state.
    delivery_roots: list[Path] = []
    try:
        _dd = paths.data_dir(require=False).resolve()
        for rel in ("workspace/outbox", "outbox"):
            cand = (_dd / rel)
            if cand.exists():
                delivery_roots.append(cand.resolve())
    except Exception:
        pass
    # Cross-platform tempdir (audit 2026-06-10 N5): on Windows neither
    # /tmp nor /var/tmp exist, so the safety check would silently
    # refuse legitimate temp-file MEDIA: deliveries. tempfile.gettempdir()
    # returns the OS-correct path; on Linux it's still /tmp so the
    # production check behaviour is unchanged.
    import tempfile
    tmp_roots = [
        Path(tempfile.gettempdir()).resolve(),
        Path("/tmp"),
        Path("/var/tmp"),
    ]
    candidates = delivery_roots + tmp_roots
    for root in candidates:
        try:
            rp.relative_to(root)
            return True
        except ValueError:
            continue
    return False


async def _strip_and_send_media(answer: str, update: "Any" = None, *,
                                bot: "Any" = None, chat_id: "Any" = None,
                                silent: bool = False) -> tuple[str, int]:
    """Scan `answer` for MEDIA: lines, send each referenced file as
    a Telegram attachment, and return (cleaned_answer, sent_count).

    Replies to `update`, or — for a message nobody sent first (a scheduled
    report, a finished background job) — sends through `bot` to `chat_id`.

    Best-effort:
      - missing file → keep the path in the textual answer so the
        user sees the error, count NOT incremented
      - send failure → log + leave path inline, count NOT incremented
      - sent successfully → strip the line from the text
    """
    sent = 0
    matches = list(_MEDIA_LINE_RE.finditer(answer))
    if not matches:
        return answer, 0

    async def _send(kind: str, fh) -> None:
        if update is not None:
            await getattr(update.message, f"reply_{kind}")(**{kind: fh})
        else:
            await getattr(bot, f"send_{kind}")(
                chat_id=chat_id, **({"disable_notification": True} if silent else {}),
                **{kind: fh})
    # Iterate in REVERSE so the slice indexes stay valid as we cut.
    cleaned = answer
    cuts: list[tuple[int, int]] = []
    for m in matches:
        raw_path = (m.group(1) or "").strip().strip('"').strip("'")
        if not raw_path:
            continue
        p = Path(raw_path)
        if not _media_path_is_safe(p):
            log.info("MEDIA: refused unsafe path %r", raw_path)
            continue
        ext = p.suffix.lower()
        ok = False
        try:
            kind = ("video" if ext in _MEDIA_VIDEO_EXTS
                    else "photo" if ext in _MEDIA_IMAGE_EXTS
                    else "audio" if ext in _MEDIA_AUDIO_EXTS
                    else "document")
            with p.open("rb") as fh:
                await _send(kind, fh)
            ok = True
        except Exception as e:
            log.warning("MEDIA: send failed for %s: %s", p, e)
            ok = False
        if ok:
            sent += 1
            cuts.append((m.start(), m.end()))
    # Apply cuts in reverse order.
    for start, end in reversed(cuts):
        cleaned = cleaned[:start] + cleaned[end:]
    # Tidy: collapse 3+ consecutive newlines we may have introduced.
    cleaned = _re_media.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, sent


# `_format_trace_footer` removed — its functionality moved into the
# Hermes-style `format_trace_footer` / `format_stats_block` /
# `render_answer_with_footer` helpers in `backend/tg_format.py`. The
# new helpers emit HTML emphasis (which renders cleanly in Telegram)
# and are reusable across the chat handler, the background-job DM,
# the install-proposed DM, etc.


# Audit fix: cap concurrent agent.run calls from a single Telegram
# bot. Pre-fix, a user (or group with many members) spamming the
# bot spawned one executor thread per message → N concurrent
# `agent.run` → N concurrent LLM streams. Cost amplification +
# provider rate-limit thrash. 3 lets a power user keep a few
# parallel queries going while bounding the worst case. Tune via
# the env var if you have many trusted group members.
import os as _os_for_concurrency
_MAX_CONCURRENT_AGENT_RUNS = int(
    _os_for_concurrency.environ.get("HRANT_TELEGRAM_MAX_CONCURRENCY", 3)
)


class TelegramBot:
    """Runs a Telegram bot that forwards messages to the agent."""

    def __init__(self, token: str, channel_id: str, allowed_users: list[str] | None = None):
        self.token = token
        self.channel_id = channel_id
        self.allowed_users = allowed_users or []
        self._thread: threading.Thread | None = None
        self._running = False
        # A failed voice reply is announced once, not after every message.
        self._voice_failure_told = False
        self._app = None
        self._loop: asyncio.AbstractEventLoop | None = None
        # Per-bot semaphore. Created lazily because asyncio.Semaphore
        # binds to the loop it's created on, and the loop is set up
        # in `_run_in_thread`.
        self._run_semaphore: asyncio.Semaphore | None = None
        # Track the most recent chat_id we've received a message from
        # on this bot. Used by send_text() so the WebUI's
        # "compose-as-telegram" mode can deliver the agent's reply
        # back to the user's TG without us having to enumerate chats.
        self._last_chat_id: int | None = None
        # Telegram delivers photo albums as ONE update per photo, each
        # carrying the same `media_group_id`. Pre-fix, the bot ran a
        # full agent turn for every photo, producing N disjoint replies
        # for one user "send". Buffer entries by media_group_id and
        # flush after a short debounce so the agent sees the whole
        # batch as a single message. Keyed by media_group_id; each
        # value is { 'shas': [...], 'caption': str, 'first_update':
        # Update, 'flush_task': asyncio.Task | None }.
        self._media_groups: dict[str, dict] = {}

    def _current_allowed_users(self, fallback: "list | None" = None) -> list:
        """The allowed_users list AS IT IS ON DISK RIGHT NOW.

        Falls back to the constructor snapshot if the config cannot be read,
        so a transient read error can never widen access beyond what the bot
        started with — and can never lock the owner out either.
        """
        try:
            cfg = get_channel(self.channel_id) or {}
            live = (cfg.get("config") or {}).get("allowed_users")
            if isinstance(live, list):
                return live
        except Exception:
            pass
        return list(fallback or self.allowed_users or [])

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"tg-bot-{self.channel_id}")
        self._thread.start()
        log.info("Telegram bot %s starting...", self.channel_id)

    def stop(self) -> None:
        self._running = False
        if self._app and self._loop:
            try:
                asyncio.run_coroutine_threadsafe(self._app.stop(), self._loop)
                asyncio.run_coroutine_threadsafe(self._app.shutdown(), self._loop)
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        log.info("Telegram bot %s stopped", self.channel_id)

    def send_text(self, text: str, *, chat_id: int | None = None,
                  markdown: bool = False, silent: bool = False) -> bool:
        """Round E: deliver `text` to a Telegram chat without going
        through agent.run. Used by the WebUI's "compose-as-telegram"
        mode — the agent processes the message in WebUI but the
        finished answer also lands in the user's Telegram bubble so
        the conversation thread stays continuous in TG.

        `chat_id` defaults to the most-recent chat we've received a
        message from (`_last_chat_id`); pass an explicit id when
        you want to target a specific user. Returns True on
        successful schedule (delivery is async — failures surface
        as warnings in the bot log).

        Splits long bodies at Telegram's 4096-char limit so the call
        doesn't 400 on a long agent answer.

        `markdown=True` is for text the agent wrote: rendered the way a chat
        answer is (Markdown → Telegram HTML, MEDIA: lines sent as files),
        falling back to plain text. Plain, the evening review arrived as
        "*_BTC_*". `silent=True` delivers without a notification sound.
        """
        target = chat_id if chat_id is not None else self._last_chat_id
        if target is None or not self._running or not self._app or not self._loop:
            return False
        body = (text or "").strip()
        if not body:
            return False
        LIMIT = 4000

        def _chunks(s: str) -> list[str]:
            return [s[i:i + LIMIT] for i in range(0, len(s), LIMIT)]

        chunks = _chunks(body)

        # Only when asked: the plain call stays the one every caller knows.
        quiet = {"disable_notification": True} if silent else {}

        async def _send_all() -> None:
            bot = self._app.bot
            if markdown:
                plain = body
                try:
                    plain, _ = await _strip_and_send_media(
                        body, bot=bot, chat_id=target, silent=silent)
                except Exception as e:
                    log.warning("TG send_text media failed: %s", e)
                if not plain.strip():
                    return
                from .tg_format import (
                    markdown_to_telegram_html,
                    split_telegram_html,
                    telegram_html_to_plain,
                )
                for chunk in split_telegram_html(markdown_to_telegram_html(plain), LIMIT):
                    try:
                        await bot.send_message(
                            chat_id=target, text=chunk, parse_mode="HTML",
                            disable_web_page_preview=True, **quiet)
                    except Exception as e:
                        log.warning("TG send_text HTML failed (%s); plain text", e)
                        await bot.send_message(
                            chat_id=target, text=telegram_html_to_plain(chunk),
                            disable_web_page_preview=True, **quiet)
                return
            for chunk in chunks:
                try:
                    await bot.send_message(chat_id=target, text=chunk, **quiet)
                except Exception as e:
                    log.warning("TG send_text failed on bot %s chat %s: %s",
                                self.channel_id, target, e)
                    return
        try:
            asyncio.run_coroutine_threadsafe(_send_all(), self._loop)
            return True
        except Exception as e:
            log.warning("TG send_text scheduling failed on %s: %s", self.channel_id, e)
            return False

    def _notify_owners_of_pairing(self, decision, tg_user, first_message: str) -> None:
        """DM every owner-on-Telegram that an unknown user is asking
        for access. Best-effort — failures are logged, not raised, so
        the stranger still gets their reply.

        Hermes-style: the DM carries 4 inline buttons —
        "Allow Once (1h)" / "Session (24h)" / "Always" / "Deny".
        Pressing any of them lands in `_handle_callback_query` which
        forwards to `access.py::_register_pairing_callback._handler`.

        Telegram bots can only DM users who started a conversation
        with this bot at some point. For the box owner that's almost
        always true. If we can't find their chat_id (they never DMed
        THIS bot), we log and move on — they'll see the request in
        the WebUI Pairing panel.
        """
        from . import roles as _roles
        from . import contacts as _contacts
        from . import tg_interactive as _tg

        try:
            state = _roles._load()
        except Exception as e:
            log.warning("notify_owners_of_pairing: roles load failed: %s", e)
            return

        owner_ids = [
            sid for sid in (state.get("owner_speaker_ids") or [])
            if isinstance(sid, str) and sid.startswith("telegram:")
        ]
        if not owner_ids:
            log.info(
                "notify_owners_of_pairing: no telegram owner — pairing "
                "request from %s (code=%s) will only show in WebUI",
                tg_user.id, decision.pairing_code,
            )
            return

        snippet = (first_message or "").strip().replace("\n", " ")
        if len(snippet) > 160:
            snippet = snippet[:160] + "…"
        handle_html = _tg.fmt_user_handle(
            tg_user.id,
            username=tg_user.username or "",
            full_name=tg_user.full_name or "",
        )
        snippet_html = _tg.escape_html(snippet)
        code = decision.pairing_code
        text = (
            f"🔐 <b>Pairing request</b>\n\n"
            f"From: {handle_html}\n"
            f"First message: <i>{snippet_html or '(no text)'}</i>\n\n"
            f"Code: <code>{_tg.escape_html(code)}</code>"
        )

        # 4-button approval keyboard (Hermes-style).
        # Layout:
        #   [ 🕒 Allow Once (1h) ] [ ⏳ Session (24h) ]
        #   [ ✅ Always           ] [ ❌ Deny           ]
        buttons = (
            _tg.InlineButtonSet()
            .row(
                _tg.InlineButton("🕒 Allow Once (1h)", callback_data=f"pair:approve:once:{code}"),
                _tg.InlineButton("⏳ Session (24h)",   callback_data=f"pair:approve:session:{code}"),
            )
            .row(
                _tg.InlineButton("✅ Always",          callback_data=f"pair:approve:always:{code}"),
                _tg.InlineButton("❌ Deny",            callback_data=f"pair:deny:{code}"),
            )
        )
        markup = buttons.to_markup()

        for owner_sid in owner_ids:
            chat_id = _contacts.chat_id_for_speaker(owner_sid)
            if chat_id is None:
                log.info(
                    "notify_owners_of_pairing: owner %s has no captured "
                    "chat_id on this bot — skipping DM",
                    owner_sid,
                )
                continue
            try:
                self._send_with_buttons(chat_id, text, markup)
            except Exception as e:
                log.warning(
                    "notify_owners_of_pairing: send_with_buttons(%s) failed: %s",
                    chat_id, e,
                )

    def _on_self_mod_proposal(self, proposal) -> None:
        """Subscribed callback: a new self-mod proposal landed. DM
        every Telegram owner with an inline-button approval prompt.

        Buttons:
          [👀 Show diff] [✅ Approve & Apply] [❌ Reject]

        Owner-only (the callback handler in self_modifier.py refuses
        non-owner clickers); failures are logged, not raised."""
        from . import roles as _roles
        from . import contacts as _contacts
        from . import tg_interactive as _tg

        pid = getattr(proposal, "id", "") or ""
        if not pid:
            return
        try:
            owner_state = _roles._load()
        except Exception:
            return
        # Maintenance goes to the person who runs the box, not to every
        # owner (2026-10-12: the owner's wife got the code-change list).
        _primary = _roles.primary_owner()
        owner_ids = [_primary] if _primary else []
        if not owner_ids:
            return

        title = (proposal.title or proposal.description or proposal.id)[:80]
        risk = getattr(proposal, "risk", "low")
        module = getattr(proposal, "module", "")
        module_clause = f" in <code>{_tg.escape_html(module)}</code>" if module else ""
        text = (
            f"🛠 <b>Self-modification proposal</b>{module_clause}\n\n"
            f"<b>Title:</b> {_tg.escape_html(title)}\n"
            f"<b>Risk:</b> {_tg.escape_html(str(risk))}\n"
            f"<b>Rationale:</b> <i>{_tg.escape_html(proposal.reasoning or '(none)')}</i>\n"
            f"<b>ID:</b> <code>{_tg.escape_html(pid)}</code>"
        )
        buttons = (
            _tg.InlineButtonSet()
            .row(
                _tg.InlineButton("👀 Show diff", callback_data=f"prop:diff:{pid}"),
            )
            .row(
                _tg.InlineButton("✅ Approve & Apply", callback_data=f"prop:apply:{pid}"),
                _tg.InlineButton("❌ Reject", callback_data=f"prop:reject:{pid}"),
            )
        )
        markup = buttons.to_markup()
        for owner_sid in owner_ids:
            chat_id = _contacts.chat_id_for_speaker(owner_sid)
            if chat_id is None:
                continue
            try:
                self._send_with_buttons(chat_id, text, markup)
            except Exception as e:
                log.warning("self-mod notify(%s) failed: %s", chat_id, e)

    def send_proposal_digest(self) -> dict:
        """Raise the pending self-mod backlog again, with the same buttons.

        `_on_self_mod_proposal` above announces a proposal once, at creation.
        On a busy chat that message scrolls away and nothing mentions it
        again until it is auto-rejected two weeks later — 25 were sitting in
        that state on 2026-09-01. This is the second look.

        Returns a small report for the lever; never raises.
        """
        from . import contacts as _contacts
        from . import proposal_digest as _pd
        from . import roles as _roles
        from . import tg_interactive as _tg
        from .self_modifier import SELF_MODIFIER

        pending = _pd.pending_for_digest(list(SELF_MODIFIER._proposals))
        if not pending:
            # Silence is the correct output for an empty queue.
            return {"sent": 0, "pending": 0, "reason": "nothing_pending"}

        try:
            owner_state = _roles._load()
        except Exception as e:
            return {"sent": 0, "pending": len(pending), "reason": f"roles: {e}"}
        # Maintenance goes to the person who runs the box, not to every
        # owner (2026-10-12: the owner's wife got the code-change list).
        _primary = _roles.primary_owner()
        owner_ids = [_primary] if _primary else []
        if not owner_ids:
            return {"sent": 0, "pending": len(pending), "reason": "no_owner"}

        text = _pd.render(pending)
        buttons = _tg.InlineButtonSet()
        for prop in pending[:_pd.MAX_WITH_BUTTONS]:
            pid = getattr(prop, "id", "")
            if not pid:
                continue
            label = (getattr(prop, "title", "") or pid)[:22]
            buttons = buttons.row(
                _tg.InlineButton(f"👀 {label}", callback_data=f"prop:diff:{pid}"),
                _tg.InlineButton("✅", callback_data=f"prop:apply:{pid}"),
                _tg.InlineButton("❌", callback_data=f"prop:reject:{pid}"),
            )
        markup = buttons.to_markup()

        sent = 0
        for owner_sid in owner_ids:
            chat_id = _contacts.chat_id_for_speaker(owner_sid)
            if chat_id is None:
                continue
            try:
                self._send_with_buttons(chat_id, text, markup)
                sent += 1
            except Exception as e:
                log.warning("proposal digest to %s failed: %s", chat_id, e)
        return {"sent": sent, "pending": len(pending)}

    def _on_soul_revision(self, rev) -> None:
        """Subscribed callback: the agent wants to change its own character.

        This one is deliberately loud. A code proposal changes what the agent
        can do; this changes who it is to the person reading the message, so
        the owner sees the rationale and the evidence BEFORE the diff, and
        nothing is written until they tap Apply."""
        from . import roles as _roles
        from . import contacts as _contacts
        from . import tg_interactive as _tg

        rid = getattr(rev, "id", "") or ""
        if not rid:
            return
        try:
            owner_state = _roles._load()
        except Exception:
            return
        # Maintenance goes to the person who runs the box, not to every
        # owner (2026-10-12: the owner's wife got the code-change list).
        _primary = _roles.primary_owner()
        owner_ids = [_primary] if _primary else []
        if not owner_ids:
            return

        kind = "append" if not (rev.old_excerpt or "").strip() else "edit"
        text = (
            f"📜 <b>I want to change my own character</b> "
            f"(<code>{_tg.escape_html(rev.target)}.md</code>, {kind})\n\n"
            f"<b>Why:</b> <i>{_tg.escape_html(rev.rationale)}</i>\n"
            + (f"<b>From:</b> <i>{_tg.escape_html(rev.evidence)}</i>\n"
               if (rev.evidence or "").strip() else "")
            + f"<b>ID:</b> <code>{_tg.escape_html(rid)}</code>\n\n"
            f"Nothing changes until you approve."
        )
        markup = (
            _tg.InlineButtonSet()
            .row(_tg.InlineButton("👀 Show diff", callback_data=f"soul:diff:{rid}"))
            .row(
                _tg.InlineButton("✅ Apply", callback_data=f"soul:apply:{rid}"),
                _tg.InlineButton("❌ Reject", callback_data=f"soul:reject:{rid}"),
            )
        ).to_markup()
        for owner_sid in owner_ids:
            chat_id = _contacts.chat_id_for_speaker(owner_sid)
            if chat_id is None:
                continue
            try:
                self._send_with_buttons(chat_id, text, markup)
            except Exception as e:
                log.warning("soul-revision notify(%s) failed: %s", chat_id, e)

    # `_on_install_proposed` was removed 2026-05-23 (audit Important
    # #8). The install-gate (propose_install tool + installer.py
    # module + Telegram inline-callback approval flow) was retired
    # 2026-05-21 — agent installs packages directly via terminal_exec.

    def _on_background_job_done(self, job) -> None:
        """T6: background-job completion DM. Sends a single message
        per owner-on-Telegram with the job status, exit code, and a
        small tail of stdout/stderr. No inline buttons — just info.
        The agent already has tools (get_background_job, list_) for
        followups, so the DM stays as a status notification, not an
        action prompt."""
        from . import roles as _roles
        from . import contacts as _contacts
        from . import tg_interactive as _tg

        job_id = getattr(job, "job_id", "") or ""
        if not job_id:
            return
        try:
            state = _roles._load()
        except Exception:
            return
        owner_ids = [
            sid for sid in (state.get("owner_speaker_ids") or [])
            if isinstance(sid, str) and sid.startswith("telegram:")
        ]
        if not owner_ids:
            return

        label = getattr(job, "label", "") or job_id
        status = getattr(job, "status", "?") or "?"
        exit_code = getattr(job, "exit_code", None)
        finished_at = getattr(job, "finished_at", None) or 0
        started_at = getattr(job, "started_at", None) or 0
        elapsed = max(0, int(finished_at - started_at)) if started_at else 0
        # Choose icon by status.
        icon = {
            "done": "✅",
            "error": "❌",
            "killed": "🛑",
            "interrupted": "⚠️",
        }.get(status, "ℹ️")
        # Cap the tails on the DM side — Telegram message limit is
        # 4096 chars; full logs live in ~/.hrant/data/jobs/<id>/.
        stdout_tail = (getattr(job, "stdout_tail", "") or "")[-800:]
        stderr_tail = (getattr(job, "stderr_tail", "") or "")[-800:]
        parts = [
            f"{icon} <b>Background job {_tg.escape_html(status)}</b>",
            f"<b>id:</b> <code>{_tg.escape_html(job_id)}</code>",
            f"<b>label:</b> {_tg.escape_html(label[:120])}",
            f"<b>exit:</b> <code>{exit_code}</code>  <b>elapsed:</b> {elapsed}s",
        ]
        if stdout_tail.strip():
            parts.append(
                f"\n<b>stdout (tail):</b>\n<pre>"
                f"{_tg.escape_html(stdout_tail)}</pre>"
            )
        if stderr_tail.strip() and status != "done":
            parts.append(
                f"\n<b>stderr (tail):</b>\n<pre>"
                f"{_tg.escape_html(stderr_tail)}</pre>"
            )
        text = "\n".join(parts)
        # Trim if message accidentally went over 4000 chars.
        if len(text) > 4000:
            text = text[:3900] + "\n…[truncated]"
        for owner_sid in owner_ids:
            chat_id = _contacts.chat_id_for_speaker(owner_sid)
            if chat_id is None:
                continue
            try:
                # No buttons — pass markup=None. `_send_with_buttons`
                # already accepts None and skips the keyboard.
                self._send_with_buttons(chat_id, text, None)
            except Exception as e:
                log.warning("background-job done DM(%s) failed: %s", chat_id, e)

    def _on_skill_proposed(self, skill) -> None:
        """Self-improvement loop notification — DM every owner-on-
        Telegram about a freshly-proposed skill. Three inline buttons:
        [✅ Activate], [👀 Show], [❌ Delete]. The skill is already on
        disk but disabled; only the owner can switch it live."""
        from . import roles as _roles
        from . import contacts as _contacts
        from . import tg_interactive as _tg

        sname = getattr(skill, "name", "") or ""
        if not sname:
            return
        try:
            state = _roles._load()
        except Exception:
            return
        # Maintenance goes to the person who runs the box, not to every
        # owner (2026-10-12: the owner's wife got the code-change list).
        _primary = _roles.primary_owner()
        owner_ids = [_primary] if _primary else []
        if not owner_ids:
            return

        triggers = ", ".join(skill.triggers or []) or "(none)"
        text = (
            f"🧠 <b>New skill proposed</b>\n\n"
            f"<b>Name:</b> <code>{_tg.escape_html(sname)}</code>\n"
            f"<b>Description:</b> {_tg.escape_html(skill.description or '')}\n"
            f"<b>Triggers:</b> <i>{_tg.escape_html(triggers)}</i>\n\n"
            f"<i>Disabled by default. Activate to make it live for "
            f"future turns.</i>"
        )
        buttons = (
            _tg.InlineButtonSet()
            .row(
                _tg.InlineButton("👀 Show", callback_data=f"skill:show:{sname}"),
            )
            .row(
                _tg.InlineButton("✅ Activate", callback_data=f"skill:enable:{sname}"),
                _tg.InlineButton("❌ Delete", callback_data=f"skill:delete:{sname}"),
            )
        )
        markup = buttons.to_markup()
        for owner_sid in owner_ids:
            chat_id = _contacts.chat_id_for_speaker(owner_sid)
            if chat_id is None:
                continue
            try:
                self._send_with_buttons(chat_id, text, markup)
            except Exception as e:
                log.warning("skill-proposed DM(%s) failed: %s", chat_id, e)

    def _on_message_scheduled(self, row: dict) -> None:
        """Post-create preview DM for a scheduled message — Phase 4.

        The row was just persisted by `scheduled_messages.schedule()`.
        We DM the REQUESTER (the speaker who asked the agent to
        schedule it) with a preview and a [❌ Cancel] button. They
        have until `due_at` to bail out.

        Best-effort: a missing chat_id (the requester never DMed this
        bot) or a Telegram API hiccup is logged, not raised."""
        from . import contacts as _contacts
        from . import tg_interactive as _tg

        requester = row.get("requested_by") or ""
        if not requester.startswith("telegram:"):
            return
        # Only a message to SOMEONE ELSE gets a card (2026-10-27). For the
        # requester's own reminders, tasks and to-dos the agent's reply has
        # already said what was set; the card repeated it — with a UTC time
        # — and a task that re-scheduled itself produced one every half
        # hour, 163 in four days. A Cancel button matters where the words
        # are about to reach another person.
        from .sessions import normalize_speaker as _norm
        if (row.get("kind") or "message") != "message" or \
                _norm(row.get("target_speaker") or "") == _norm(requester):
            return
        # A repeating row re-arms itself after every delivery, so previewing
        # each occurrence would DM the owner the same card every single
        # morning for as long as the series runs. He accepted the series
        # once; the daily reminder of it is noise. Reported live: the card
        # arrived alongside the digest it had just produced.
        #
        # The FIRST occurrence still previews, because that is the one he
        # can look at and cancel before anything happens. A re-arm is
        # recognisable by having been created by the delivery of its
        # predecessor rather than by a turn.
        if row.get("repeat") and (row.get("meta") or {}).get("rearmed_from"):
            return
        chat_id = _contacts.chat_id_for_speaker(requester)
        if chat_id is None:
            return

        target = row.get("target_speaker") or "?"
        due = row.get("due_at") or ""
        # A tracker check-in has no `text` of its own -- the message is
        # composed at delivery from the step -- and this card printed that
        # field raw, so the owner got "Body: (empty)" and no idea what the
        # reminder was for. Same helper the reminder LIST uses, so the two
        # cannot drift apart.
        from .scheduled_messages import reminder_label
        body = reminder_label(row).strip()
        preview = (body[:300] + "…") if len(body) > 300 else body
        # The owner reads clock time, not UTC stamps.
        try:
            from datetime import datetime as _dt, timezone as _tz
            from zoneinfo import ZoneInfo as _ZI
            from .settings import user_timezone as _utz
            due = (_dt.strptime(due, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_tz.utc)
                   .astimezone(_ZI(_utz())).strftime("%Y-%m-%d %H:%M"))
        except Exception:
            pass
        text = (
            f"📅 <b>Scheduled message queued</b>\n\n"
            f"To: <code>{_tg.escape_html(target)}</code>\n"
            f"Due: <code>{_tg.escape_html(due)}</code>\n"
            f"Body: <i>{_tg.escape_html(preview) or '(empty)'}</i>\n\n"
            f"<i>Tap Cancel to drop it before delivery.</i>"
        )
        buttons = (
            _tg.InlineButtonSet()
            .row(
                _tg.InlineButton("❌ Cancel", callback_data=f"sched:cancel:{row.get('id')}"),
            )
        )
        try:
            self._send_with_buttons(chat_id, text, buttons.to_markup())
        except Exception as e:
            log.warning("schedule preview DM(%s) failed: %s", chat_id, e)

    def _send_with_buttons(self, chat_id: int, text: str, markup) -> None:
        """Schedule an HTML-formatted message with an inline keyboard.

        Wraps `bot.send_message` for the cross-thread case (caller is
        on the agent's thread; the bot owns its own asyncio loop)."""
        if not self._app or not self._loop:
            return

        async def _send() -> None:
            try:
                await self._app.bot.send_message(
                    chat_id=int(chat_id),
                    text=text,
                    parse_mode="HTML",
                    reply_markup=markup,
                )
            except Exception as e:
                log.warning("send_with_buttons inner failed: %s", e)

        try:
            asyncio.run_coroutine_threadsafe(_send(), self._loop)
        except Exception as e:
            log.warning("send_with_buttons schedule failed: %s", e)

    @property
    def is_running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        """Supervision wrapper (re-audit 2026-07-07): PTB's updater dies on
        transient httpx network blips, which used to kill this thread
        (`_running = False`) and leave the bot down until an external
        watchdog noticed — a crash/restart flap every ~30 min of bad network.
        Restart in-place with capped backoff instead; a clean stop() still
        exits immediately."""
        import time as _t
        backoff = 5.0
        while self._running:
            self._run_once()
            if not self._running:
                break  # clean stop via stop()
            log.warning(
                "Telegram bot %s: polling died; restarting in %.0fs",
                self.channel_id, backoff,
            )
            _t.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    def _run_once(self) -> None:
        try:
            from telegram import Update
            from telegram.ext import (
                ApplicationBuilder, MessageHandler, CommandHandler,
                CallbackQueryHandler, ContextTypes, filters,
            )

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop

            # concurrent_updates(True) is critical for callback queries.
            # PTB defaults to sequential update processing — if the agent
            # is mid-tool-call when an inline button tap arrives, the
            # callback update queues behind the chat handler. By the
            # time `handle_callback_query` runs, the callback query has
            # already expired (~15s server-side limit) and Telegram
            # returns HTTP 400 on every `answerCallbackQuery`. Symptom:
            # buttons "don't work" — spinner never goes away. Setting
            # concurrent_updates=True spawns a separate task per update
            # so callbacks can be answered immediately even while a
            # chat handler is busy.
            app = (
                ApplicationBuilder()
                .token(self.token)
                .concurrent_updates(True)
                .build()
            )
            self._app = app

            allowed = self.allowed_users

            async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
                from . import tg_interactive as _tg
                from telegram import ReplyKeyboardMarkup, KeyboardButton
                user = update.effective_user
                chat_id = update.effective_chat.id
                handle = _tg.fmt_user_handle(
                    user.id,
                    username=user.username or "",
                    full_name=user.full_name or "",
                )
                # Persistent quick-reply keyboard under the input box.
                # Plain `/command` text — the labels DON'T carry
                # emoji because a leading emoji breaks TG's "starts
                # with /" detection for CommandHandler. The slash
                # commands themselves still appear with descriptions
                # in the autocomplete dropdown (set_my_commands above).
                quick = ReplyKeyboardMarkup(
                    [
                        [
                            KeyboardButton("/status"),
                            KeyboardButton("/sessions"),
                            KeyboardButton("/help"),
                        ],
                    ],
                    resize_keyboard=True,
                    is_persistent=True,
                )
                await update.message.reply_text(
                    f"👋 <b>Connected to hrant</b>\n\n"
                    f"Chat ID: <code>{chat_id}</code>\n"
                    f"User: {handle}\n\n"
                    f"Send me any message and I'll respond. "
                    f"The quick-buttons below run the slash commands.",
                    parse_mode="HTML",
                    reply_markup=quick,
                )

            async def handle_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
                """/status — short bot health snapshot. HTML-formatted."""
                from . import roles as _roles
                from . import tg_interactive as _tg
                user = update.effective_user
                if user is None:
                    return
                speaker_id = f"telegram:{user.id}"
                role = _roles.role_of(speaker_id)
                # Count of trusted users (owner-only info).
                trusted_count = 0
                if role == "owner":
                    state = _roles.list_roles()
                    speakers = state.get("speakers") or {}
                    trusted_count = sum(
                        1 for v in speakers.values()
                        if (v or {}).get("role") == "trusted"
                    )
                lines = [
                    "📊 <b>hrant status</b>",
                    f"You: {_tg.fmt_user_handle(user.id, username=user.username or '', full_name=user.full_name or '')}",
                    f"Role: <code>{role}</code>",
                ]
                if role == "owner":
                    lines.append(f"Trusted users: <code>{trusted_count}</code>")
                await update.message.reply_text("\n".join(lines), parse_mode="HTML")

            async def handle_sessions(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
                """/sessions — list the user's recent Telegram thread sessions."""
                from . import sessions as _sessions_mod
                from . import tg_interactive as _tg
                user = update.effective_user
                if user is None:
                    return
                speaker_id = f"telegram:{user.id}"
                rows = _sessions_mod.SESSIONS.list_sessions(speaker_id=speaker_id) or []
                if not rows:
                    await update.message.reply_text("No sessions yet.", parse_mode="HTML")
                    return
                lines = ["🧵 <b>Your recent sessions</b>", ""]
                for r in rows[:10]:
                    title = _tg.escape_html((r.get("title") or "(untitled)")[:60])
                    label = _tg.escape_html(r.get("thread_label") or "")
                    turns = r.get("turn_count") or 0
                    started = _tg.escape_html((r.get("started") or "")[:16])
                    lines.append(
                        f"• <i>{title}</i>\n  "
                        f"  <code>{label}</code> · {turns} turns · {started}"
                    )
                await update.message.reply_text("\n".join(lines), parse_mode="HTML")

            async def handle_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
                """/help — list available commands + capabilities."""
                text = (
                    "🆘 <b>hrant help</b>\n\n"
                    "<b>Commands</b>\n"
                    "/start — connection check\n"
                    "/status — your role + bot health\n"
                    "/sessions — your recent conversation threads\n"
                    "/help — this message\n\n"
                    "<b>What I can do</b>\n"
                    "• Answer questions, search the knowledge base, run code (owner)\n"
                    "• Pair new users — when a stranger writes, you get inline buttons\n"
                    "• Self-modify — apply proposed code changes after your approval\n"
                    "• Accept text / voice / photo / video / documents in any chat\n\n"
                    "Different chats (DM vs group, multiple bots) get separate "
                    "conversation threads."
                )
                await update.message.reply_text(text, parse_mode="HTML")

            async def handle_callback_query(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
                """Route an inline-button press through the
                tg_interactive dispatcher and apply the resulting
                CallbackResult (edit message, show toast, drop
                keyboard) to the original message."""
                from . import tg_interactive as _tg
                query = update.callback_query
                if query is None:
                    return
                data = query.data or ""
                clicker = query.from_user
                ctx = {
                    "clicker_speaker_id": f"telegram:{clicker.id}" if clicker else "",
                    "chat_id": update.effective_chat.id if update.effective_chat else None,
                    "message_id": query.message.message_id if query.message else None,
                    "callback_data": data,
                }
                # For long-running callbacks (self-mod proposal apply),
                # acknowledge the Telegram button BEFORE doing the work.
                # Telegram expires unanswered callback queries after a few
                # seconds; the old flow ran the work first, leaving the
                # owner with an endless spinner. (The install-approve
                # callback was removed 2026-05-23 with the install gate.)
                pre_answered = False
                if data.startswith("prop:apply:"):
                    try:
                        await query.answer(text="Working…", show_alert=False)
                        pre_answered = True
                    except Exception as e:
                        log.debug("callback_query early answer failed: %s", e)

                # Bind the clicker as the current speaker for the whole
                # dispatch (2026-08-08 audit, critical). Every owner-gated
                # handler reads roles.current_speaker(); this path never set
                # it, so it was None. The self-mod Apply button therefore
                # passed its own is_owner(clicker) check, marked the proposal
                # approved, and then apply() fail-closed with "speaker 'None'
                # is not owner" — leaving the proposal stuck in `approved`
                # forever. The self-modification approval loop was dead on its
                # primary channel and said nothing useful about why.
                #
                # Doing it here rather than in each handler also makes every
                # other callback role-correct instead of re-deriving the
                # clicker per handler. Mirrors backend/main.py:460.
                from . import roles as _roles
                _sp_token = _roles.set_current_speaker(
                    ctx.get("clicker_speaker_id") or "")
                try:
                    result = _tg.dispatch_callback(data, ctx)
                finally:
                    _roles.reset_current_speaker(_sp_token)

                # Always answer the callback so the spinning UI on
                # the user's button stops; pass `text=` for a toast.
                # If we already answered early, Telegram won't accept a
                # second answer, but the message edit below will show the
                # final outcome.
                if not pre_answered:
                    try:
                        await query.answer(
                            text=(result.toast or "")[:200] or None,
                            show_alert=False,
                        )
                    except Exception as e:
                        log.debug("callback_query answer failed: %s", e)

                # Edit the original message OR clear its keyboard.
                if query.message is not None:
                    try:
                        if result.edited_text is not None:
                            await query.message.edit_text(
                                result.edited_text, parse_mode="HTML",
                            )
                        elif result.clear_keyboard:
                            await query.message.edit_reply_markup(reply_markup=None)
                    except Exception as e:
                        log.debug("callback_query edit failed: %s", e)

                # Optional follow-up message (e.g. "Show diff" sends
                # the full diff as a second message so the original
                # approval prompt with buttons stays usable).
                if result.followup_text and query.message is not None:
                    chat_id = update.effective_chat.id if update.effective_chat else None
                    if chat_id is not None:
                        # Split at the 4096-byte Telegram limit; each
                        # chunk gets its own send so a long diff doesn't
                        # 400 us out.
                        text = result.followup_text
                        LIMIT = 3900
                        from .tg_format import split_telegram_html
                        chunks = split_telegram_html(text, LIMIT)
                        for chunk in chunks:
                            try:
                                await self._app.bot.send_message(
                                    chat_id=int(chat_id),
                                    text=chunk,
                                    parse_mode="HTML",
                                )
                            except Exception as e:
                                log.debug("callback_query followup failed: %s", e)

            async def _gather_attachments(update: "Update", msg=None,
                                          echo_voice: bool = True,
                                          failed: "list | None" = None) -> list[str]:
                """Pull photos / voice / documents off the Telegram message,
                stash them via the AttachmentStore, transcribe voice, and
                return the resulting sha256 list ready to feed agent.run().

                `msg` defaults to the incoming message; the handler also
                passes the message being REPLIED to, so a reply to a photo
                carries the photo. `echo_voice=False` for that one: the
                sender already saw what it said.

                Skips anything that fails — network or Telegram API hiccups
                should not block the text part of the message — but lists it
                in `failed`, so the agent can say which file did not arrive.
                Unsaid, on 2026-10-28 it told the owner twice that he had not
                sent two archive parts he had sent.
                """
                from .attachments import ATTACHMENTS, classify_kind
                from .transcriber import TRANSCRIBER

                msg = msg if msg is not None else update.message
                if msg is None:
                    return []
                shas: list[str] = []

                async def _fetch(media) -> bytes:
                    # Room to arrive, and one more try: the library's default
                    # read timeout is 5 s, and two 20 MB parts of an album
                    # timed out under it.
                    err: Exception | None = None
                    for _ in range(2):
                        try:
                            f = await media.get_file(read_timeout=60,
                                                     connect_timeout=30)
                            return bytes(await f.download_as_bytearray(
                                read_timeout=300, connect_timeout=30))
                        except Exception as e:
                            err = e
                    raise err if err else RuntimeError("download failed")

                def _lost(kind: str, media, e: Exception) -> None:
                    log.warning("Telegram %s download failed: %s", kind, e)
                    if failed is not None:
                        name = getattr(media, "file_name", None) or kind
                        size = getattr(media, "file_size", None) or 0
                        failed.append(
                            f"{kind} '{name}'"
                            + (f" ({size / 1048576:.1f} MB)" if size else "")
                            + f": {e}")

                # Photos (Telegram sends multiple resolutions; take the
                # largest — better for vision models)
                if getattr(msg, "photo", None):
                    try:
                        largest = msg.photo[-1]
                        data = await _fetch(largest)
                        rec = ATTACHMENTS.save(
                            bytes(data),
                            "image/jpeg",
                            filename=f"telegram_{largest.file_unique_id}.jpg",
                            kind="image",
                        )
                        shas.append(rec.sha256)
                    except Exception as e:
                        _lost("photo", msg.photo[-1], e)

                # Voice → store + try to transcribe
                if getattr(msg, "voice", None):
                    try:
                        data = await _fetch(msg.voice)
                        mime = msg.voice.mime_type or "audio/ogg"
                        rec = ATTACHMENTS.save(
                            bytes(data),
                            mime,
                            filename=f"telegram_voice_{msg.voice.file_unique_id}.ogg",
                            kind="audio",
                        )
                        text = TRANSCRIBER.transcribe(
                            bytes(data),
                            mime_type=mime,
                            filename=f"voice.ogg",
                        )
                        if text:
                            # Show the sender what was heard before anything
                            # else happens (Hermes does the same): a mis-heard
                            # word is visible at once, not three messages later
                            # as an answer to something nobody asked. Then hand
                            # the turn an English rendering with the original
                            # attached. Prompts are English by the owner's
                            # rule; the verbatim line stays because the agent
                            # answers him in his own language, and because a
                            # transcript this channel is known to mis-hear
                            # needs something to check against.
                            try:
                                from .meaning_translate import voice_turn_text

                                async def _no_echo(_t):
                                    return None

                                echo = msg.reply_text if echo_voice else _no_echo
                                text = await voice_turn_text(text, echo)
                            except Exception as e:
                                log.debug("voice text preparation failed: %s", e)
                            ATTACHMENTS.set_transcript(rec.sha256, text)
                        shas.append(rec.sha256)
                    except Exception as e:
                        _lost("voice message", msg.voice, e)

                # Audio files (mp3 / m4a / wav sent as TG audio). Same
                # treatment as msg.voice — auto-transcribe so the LLM
                # can read what the user said without an explicit
                # tool call. The file-type audit caught this: voice
                # auto-transcribed, audio file didn't, so the model
                # had to invent a workaround.
                if getattr(msg, "audio", None):
                    try:
                        data = await _fetch(msg.audio)
                        mime = msg.audio.mime_type or "audio/mpeg"
                        fname = msg.audio.file_name or f"telegram_audio_{msg.audio.file_unique_id}"
                        rec = ATTACHMENTS.save(bytes(data), mime, filename=fname, kind="audio")
                        try:
                            text = TRANSCRIBER.transcribe(
                                bytes(data), mime_type=mime, filename=fname,
                            )
                            if text:
                                ATTACHMENTS.set_transcript(rec.sha256, text)
                        except Exception as e:
                            log.debug("Telegram audio transcribe failed (non-fatal): %s", e)
                        shas.append(rec.sha256)
                    except Exception as e:
                        _lost("audio", msg.audio, e)

                if getattr(msg, "document", None):
                    try:
                        data = await _fetch(msg.document)
                        mime = msg.document.mime_type or "application/octet-stream"
                        rec = ATTACHMENTS.save(
                            bytes(data),
                            mime,
                            filename=msg.document.file_name or "document",
                            kind=classify_kind(mime),
                        )
                        shas.append(rec.sha256)
                    except Exception as e:
                        _lost("document", msg.document, e)

                # Regular video (msg.video) — Telegram pre-encodes most
                # uploads as mp4. Stored with kind="video"; the LLM
                # build-content step lazily extracts sampled frames +
                # audio transcript via video_processor on first use.
                if getattr(msg, "video", None):
                    try:
                        data = await _fetch(msg.video)
                        mime = msg.video.mime_type or "video/mp4"
                        rec = ATTACHMENTS.save(
                            bytes(data), mime,
                            filename=msg.video.file_name or f"telegram_video_{msg.video.file_unique_id}.mp4",
                            kind="video",
                        )
                        shas.append(rec.sha256)
                    except Exception as e:
                        _lost("video", msg.video, e)

                # Video note ("circle video") — square, no caption, always
                # mp4. Same handling as msg.video.
                if getattr(msg, "video_note", None):
                    try:
                        data = await _fetch(msg.video_note)
                        rec = ATTACHMENTS.save(
                            bytes(data), "video/mp4",
                            filename=f"telegram_videonote_{msg.video_note.file_unique_id}.mp4",
                            kind="video",
                        )
                        shas.append(rec.sha256)
                    except Exception as e:
                        _lost("video note", msg.video_note, e)

                return shas

            async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
                if not update.message:
                    return

                user = update.effective_user
                username = user.username or str(user.id)

                # Audit #10: group-chat isolation. If the bot was
                # added to a Telegram group (or supergroup/channel),
                # every member can talk to it — they each show up as
                # a distinct `telegram:<id>` speaker and consume the
                # owner's LLM quota. By default we refuse in group
                # chats unless the user is in `allowed_users`. Set
                # `HRANT_TELEGRAM_ALLOW_GROUPS=1` to revert to the
                # pre-fix behaviour (every group member chats freely).
                chat = update.effective_chat
                in_group = (
                    chat is not None
                    and chat.type in ("group", "supergroup", "channel")
                )
                if in_group and not _os_for_concurrency.environ.get(
                    "HRANT_TELEGRAM_ALLOW_GROUPS"
                ):
                    if not allowed or (
                        username not in allowed and str(user.id) not in allowed
                    ):
                        # Quiet refusal — don't reply to every group
                        # message, that'd be its own spam pattern.
                        # Just drop. Owner sees the access-denied
                        # branch fire in the bot's logs.
                        log.info(
                            "TG group-chat %s rejected for %s (not in "
                            "allowed_users; set HRANT_TELEGRAM_ALLOW_GROUPS "
                            "to allow all)",
                            chat.id, username,
                        )
                        return

                # Unified access (Phase B+C): consult access.is_telegram_allowed
                # which checks roles.json FIRST, falls back to legacy
                # allowed_users, then to the pairing system. The bot
                # never has to know about roles.json — it just asks
                # access.py "may this Telegram user speak?"
                #
                # Why: the previous gate only looked at allowed_users,
                # so a user already promoted to `trusted` in roles.json
                # was still silently blocked here. That mismatch is
                # what made the wife-add take 4 turns; access.py is
                # the single source of truth.
                from .access import is_telegram_allowed
                _initial_text = (update.message.text or update.message.caption or "").strip()
                decision = is_telegram_allowed(
                    user.id,
                    username=user.username or "",
                    # Re-read per message (2026-08-08 audit). `allowed` is the
                    # constructor snapshot taken when the bot started, so
                    # `revoke_telegram_access` rewrote channels.json and the
                    # running bot never noticed — the revoke reported success
                    # and the user kept talking to the agent until the next
                    # restart. A revocation must take effect on the next
                    # message, not on the next deploy.
                    legacy_allowed=self._current_allowed_users(allowed),
                    first_message=_initial_text,
                    label=user.full_name or user.username or "",
                )
                if not decision.allowed:
                    if decision.pairing_pending:
                        # Stranger re-ping: don't re-notify the owner
                        # (idempotent — they already got the code).
                        await update.message.reply_text(
                            "Your access request is still pending. "
                            "The owner has been notified — please wait."
                        )
                    elif decision.pairing_code:
                        await update.message.reply_text(
                            "Your access request has been sent to the "
                            "owner for approval. You'll be able to "
                            "chat once they approve."
                        )
                        try:
                            self._notify_owners_of_pairing(decision, user, _initial_text)
                        except Exception as e:
                            log.warning("owner pairing notification failed: %s", e)
                    else:
                        await update.message.reply_text("Access denied.")
                    return

                # Phase 10: speaker_id partitions per-Telegram-user
                # sessions + conversation memory + user profile. Each
                # Telegram user is a distinct speaker — Gor talking
                # to the bot and his wife talking to the bot get
                # totally separate threads even on the same bot.
                speaker_id = f"telegram:{user.id}"
                user_label = user.full_name or user.username or str(user.id)
                # Phase 11B: remember chat_id so we can deliver
                # scheduled / cross-speaker messages back to this
                # user later, even without their pinging us first.
                try:
                    from .contacts import remember_telegram_user
                    remember_telegram_user(
                        user.id,
                        update.message.chat.id,
                        username=user.username,
                        label=user_label,
                    )
                except Exception as e:
                    log.warning("contacts.remember_telegram_user failed: %s", e)

                # Round E (TG forward): remember this chat_id so the
                # WebUI's "compose-as-telegram" mode can deliver the
                # agent's reply back here. Last writer wins — the most
                # recent TG conversation is the one a WebUI compose
                # targets. Multi-user TG bots would need a fancier
                # routing layer; for a personal assistant this is
                # exactly the desired behaviour.
                self._last_chat_id = update.message.chat.id

                # Pull text from message OR caption (photos arrive with caption)
                text = (update.message.text or update.message.caption or "").strip()

                # Remember this in handle_message scope too. _gather_attachments()
                # also computes it internally, but that local variable is not
                # visible down in the TTS reply block. Without this, voice
                # replies fail with: NameError: user_sent_voice is not defined.
                user_sent_voice = bool(getattr(update.message, "voice", None))

                # Pick up any media (photos / voice / audio / docs)
                failed_media: list[str] = []
                attachment_shas = await _gather_attachments(update, failed=failed_media)

                # Media-group batching. Telegram delivers a photo album
                # as multiple Update objects, each with the same
                # `media_group_id`. Without batching, we ran the agent
                # once per photo and the user got N disjoint replies
                # for one logical message. Strategy:
                #   - first photo of the group: register a flush task
                #     after MEDIA_GROUP_DEBOUNCE_SEC of inactivity,
                #     remember this update as the one we'll reply to
                #   - subsequent photos: append their sha + extend
                #     the caption, then return without running the
                #     agent
                #   - flush task: pop the buffered shas + caption,
                #     overwrite `attachment_shas` / `text` with the
                #     merged values, fall through to the normal turn.
                # `_media_groups` is mutated from the bot's event-loop
                # thread only (this handler runs there), so no extra
                # lock needed.
                MEDIA_GROUP_DEBOUNCE_SEC = 1.2
                mg_id = getattr(update.message, "media_group_id", None)
                if mg_id:
                    entry = self._media_groups.get(mg_id)
                    if entry is None:
                        entry = {
                            "shas": list(attachment_shas),
                            "failed": list(failed_media),
                            "caption": text,
                            "first_update": update,
                            "speaker_id": f"telegram:{user.id}",
                            "username": username,
                            "user_sent_voice": user_sent_voice,
                            "flush_event": asyncio.Event(),
                        }
                        self._media_groups[mg_id] = entry

                        async def _flush_media_group(group_id: str) -> None:
                            try:
                                await asyncio.sleep(MEDIA_GROUP_DEBOUNCE_SEC)
                            except asyncio.CancelledError:
                                return
                            e = self._media_groups.pop(group_id, None)
                            if e is not None:
                                e["flush_event"].set()

                        asyncio.create_task(_flush_media_group(mg_id))
                        # First update of the group — wait for the
                        # debounce window to close, then proceed with
                        # the merged batch below.
                        await entry["flush_event"].wait()
                        attachment_shas = entry["shas"]
                        failed_media = entry["failed"]
                        text = entry["caption"].strip()
                    else:
                        # Subsequent update for the same group — append
                        # and bail. The first update's handler is still
                        # in its sleep window and will pick up our
                        # appended shas on flush.
                        for sha in attachment_shas:
                            if sha not in entry["shas"]:
                                entry["shas"].append(sha)
                        entry["failed"].extend(failed_media)
                        if text and text not in entry["caption"]:
                            entry["caption"] = (
                                f"{entry['caption']}\n{text}".strip()
                                if entry["caption"] else text
                            )
                        return

                # Typed Armenian → an English rendering for the turn, with the
                # original kept beside it, the same treatment voice gets. The
                # owner asked for it (2026-10-11): the models read Armenian
                # less well than Russian, the fallback model least of all.
                # Only typed text reaches here; a voice body is set below from
                # a transcript that has already been rendered.
                if text:
                    try:
                        from .meaning_translate import typed_turn_text
                        text = await typed_turn_text(text)
                    except Exception as e:
                        log.debug("typed text preparation failed: %s", e)

                # Voice without text → use the transcript as the message body
                if not text and attachment_shas:
                    from .attachments import ATTACHMENTS
                    for sha in attachment_shas:
                        meta = ATTACHMENTS.get_meta(sha)
                        if meta and meta.kind == "audio" and meta.transcript:
                            text = meta.transcript
                            break
                    if not text:
                        # An AUDIO attachment with no transcript is not the
                        # same thing as an image (2026-08-08, from the day's
                        # real Telegram log). Speech-to-text was disabled on
                        # the box — TRANSCRIBER.transcribe() returns None and
                        # sets no error — so five voice notes in one
                        # conversation reached the agent as "(see attached
                        # file)". Each time it replied "I didn't receive a
                        # transcript" and offered "send it again", the owner
                        # sent it again, and it failed again. Ten of that
                        # day's seventeen turns were spent on this loop.
                        #
                        # Tell the agent WHY, so it stops asking for a resend
                        # that cannot succeed.
                        _audio = [ATTACHMENTS.get_meta(s) for s in attachment_shas]
                        if any(m and m.kind == "audio" for m in _audio):
                            from .transcriber import TRANSCRIBER as _TX
                            _st = _TX.status() if hasattr(_TX, "status") else {}
                            _why = (_st.get("last_error")
                                    or ("speech-to-text is not configured on "
                                        "this machine"
                                        if _st.get("backend") in (None, "disabled")
                                        else "transcription returned nothing"))
                            text = (
                                "(voice message received, but it could NOT be "
                                f"transcribed: {_why}. Do not ask the sender "
                                "to resend it — the result will be the same. "
                                "Say plainly that voice input is unavailable "
                                "and ask for text, or offer to enable "
                                "speech-to-text.)"
                            )
                        else:
                            # Image-only message — give the agent something
                            # to chew on.
                            text = "(see attached file)"

                # What the message points at: a reply (with its media), a
                # quote, a forward. Added after the body is final so it is
                # never translated or mistaken for the voice transcript.
                try:
                    _ctx = reply_context(
                        update.message,
                        bot_user_id=getattr(getattr(context, "bot", None), "id", None))
                    _replied = getattr(update.message, "reply_to_message", None)
                    if _replied is not None and _media_kind(_replied):
                        for _sha in await _gather_attachments(
                                update, msg=_replied, echo_voice=False,
                                failed=failed_media):
                            if _sha not in attachment_shas:
                                attachment_shas.append(_sha)
                    if _ctx:
                        text = f"{_ctx}\n\n{text}" if text else _ctx
                except Exception as e:
                    log.debug("reply context skipped: %s", e)
                text = with_failed_downloads(text, failed_media)

                if not text and not attachment_shas:
                    return

                await update.message.chat.send_action("typing")

                # Telegram's typing indicator decays after ~5s. Long
                # agent turns (10-30s+) outlive it, so the user sees
                # "no activity" while we're still working. Spawn a
                # background task that refreshes the action every 4s
                # for the duration of agent.run, then cancel it.
                async def _keep_typing(chat) -> None:
                    try:
                        while True:
                            await asyncio.sleep(4.0)
                            try:
                                await chat.send_action("typing")
                            except Exception:
                                # Quiet on transient network errors —
                                # the next iteration retries; the
                                # missed beat is invisible to the user.
                                pass
                    except asyncio.CancelledError:
                        return

                # The user talking while a turn of theirs is already running.
                # Hand it to that turn instead of opening a second one: two
                # jobs racing on the same request is how a withdrawn
                # instruction kept executing while its correction ran beside
                # it. Nothing is classified here — correction, addition or new
                # request all go through, and the running turn decides.
                try:
                    from . import steering as _steer
                    _live = _steer.active_job_for(speaker_id)
                    if _live and _steer.enqueue(
                        _live, text, speaker_id=speaker_id,
                        channel="telegram",
                        attachments=attachment_shas or None,
                    ):
                        await update.message.reply_text(
                            "\U0001f4ac Passed to the task already running.")
                        return
                except Exception:
                    # Steering is an enhancement; if it fails, the message
                    # must still get a turn the normal way.
                    pass

                typing_task = asyncio.create_task(
                    _keep_typing(update.message.chat),
                )

                # `result` is declared here so the outer exception
                # handler can rescue the answer even if post-processing
                # (footer / stats / chunking) crashed AFTER the job
                # was marked completed. Without this, a bug in the
                # post-job stage caused the user to see "Error: ..."
                # and never receive the actual answer the agent had
                # already produced.
                result = None
                try:
                    from .agent import Agent

                    # Live progress placeholder — gets edited in-place as
                    # the agent thinks, runs tools, verifies. Replaced
                    # in-place with the final answer once the run
                    # completes (no separate "Done" + answer pair).
                    placeholder = await update.message.reply_text("🧠 Thinking…")
                    running_loop = asyncio.get_running_loop()
                    stream = _TgProgressStream(
                        bot=update.message.get_bot(),
                        chat_id=update.message.chat.id,
                        message_id=placeholder.message_id,
                        loop=running_loop,
                    )

                    def _progress_cb(event: str, message: str, tool_call=None) -> None:
                        # Called from the executor thread where agent.run runs.
                        # 3-arg form so tool_call payload reaches the streamer
                        # for the Hermes-style running tool-call list.
                        stream.push(event, message, tool_call=tool_call)

                    agent = Agent(progress=_progress_cb)
                    # Job tracking — every Telegram turn gets a
                    # durable record. reply_to carries the chat_id
                    # so if we ever want to cross-restart-notify
                    # ("sorry, I was interrupted, retry?") we have
                    # the routing info. Don't block the event loop —
                    # run the (sync) agent in a thread pool so the
                    # streamer can keep editing.
                    from .job_runner import run_tracked as _run_tracked
                    reply_to = {
                        "telegram_chat_id": update.message.chat.id,
                        "telegram_user_id": update.effective_user.id if update.effective_user else None,
                    }
                    # session_key isolates conversation threads by
                    # (bot, chat, user) — same user across different
                    # bots OR DM vs group on the same bot get distinct
                    # threads. Identity (speaker_id) stays per-user
                    # so roles / profile / facts remain unified.
                    session_key = (
                        f"telegram:{self.channel_id}:"
                        f"{update.message.chat.id}:{user.id}"
                    )
                    # Audit fix: bound concurrent agent.run calls. A
                    # spam burst (or a group with many active users)
                    # otherwise spawned one executor thread per
                    # message → N concurrent LLM streams. The
                    # semaphore queues excess requests; users still
                    # get responses, just serialised.
                    if self._run_semaphore is None:
                        self._run_semaphore = asyncio.Semaphore(
                            _MAX_CONCURRENT_AGENT_RUNS,
                        )
                    async with self._run_semaphore:
                        result, job_id = await running_loop.run_in_executor(
                            None,
                            lambda: _run_tracked(
                                agent,
                                text, project=None,
                                attachments=attachment_shas or None,
                                channel="telegram",
                                speaker_id=speaker_id,
                                session_key=session_key,
                                reply_to=reply_to,
                            ),
                        )
                    answer = result.answer or "(no answer)"

                    # A steer can land after the turn stopped reading — on its
                    # last iteration, or while it was composing the answer. It
                    # was acknowledged as "passed to the running task", so
                    # dropping it would be worse than never accepting it: the
                    # user is owed a turn for it.
                    try:
                        from . import steering as _steer
                        _missed = _steer.pop_orphans(speaker_id)
                        if _missed:
                            answer += (
                                "\n\n—\n⚠️ Your message"
                                + ("s " if len(_missed) > 1 else " ")
                                + "arrived as this task was finishing and "
                                  "did not reach it. Send "
                                + ("them " if len(_missed) > 1 else "it ")
                                + "again and I will start on "
                                + ("them " if len(_missed) > 1 else "it ")
                                + "now."
                            )
                    except Exception:
                        pass

                    # AskUserQuestion follow-up: if the agent called
                    # the `ask_user` tool, `result.question` is
                    # populated with the structured payload. Render
                    # it as an inline-keyboard card INSTEAD of the
                    # plain answer text — buttons are how the user
                    # picks. The `q:` callback handler (registered
                    # in `tools/ask_user.py`) catches the click and
                    # fires the resume turn.
                    if getattr(result, "question", None):
                        try:
                            await stream.freeze()
                        except Exception as e_freeze:
                            log.debug(
                                "TG placeholder freeze failed: %s", e_freeze,
                            )
                        try:
                            from . import tg_interactive as _tg
                            from .tg_format import escape_html as _esc
                            q = result.question
                            header = (q.get("header") or "Question").strip()
                            question_text = (q.get("question") or "").strip()
                            why = (q.get("why") or "").strip()
                            options = q.get("options") or []
                            default_id = q.get("default_option_id") or ""
                            qid = q.get("question_id") or ""
                            lines = [f"❓ <b>{_esc(header)}</b>", ""]
                            lines.append(_esc(question_text))
                            if why:
                                lines.extend(["", f"<i>{_esc(why)}</i>"])
                            text_msg = "\n".join(lines)
                            buttons = _tg.InlineButtonSet()
                            for opt in options:
                                opt_id = opt.get("id") or ""
                                label = opt.get("label") or opt_id
                                if (
                                    default_id and opt_id == default_id
                                    and "(Recommended)" not in label
                                    and "✓" not in label
                                ):
                                    label = f"⭐ {label}"
                                buttons.row(
                                    _tg.InlineButton(
                                        label[:64],
                                        callback_data=f"q:{qid}:{opt_id}",
                                    ),
                                )
                            await update.message.reply_text(
                                text_msg,
                                parse_mode="HTML",
                                disable_web_page_preview=True,
                                reply_markup=buttons.to_markup(),
                            )
                        except Exception as e_q:
                            log.warning(
                                "TG question card render failed: %s",
                                e_q,
                            )
                            # Fall through to plain-text answer so
                            # the user at least sees the question
                            # body even if the keyboard layer broke.
                        else:
                            # Question card was sent — skip the
                            # normal answer rendering below.
                            return

                    # Stats footer for the final answer. The trace
                    # footer (thinking + tools list) is NOT included
                    # here — the streaming block above (the now-frozen
                    # Hermes-style running list) already carries that
                    # information. Including it again here would be
                    # noisy duplication.
                    from .tg_format import (
                        format_stats_block as _fmt_stats,
                    )
                    stats_block = _fmt_stats(result.token_usage)
                    # Legacy variable kept for the chunk-assembly code
                    # below; trace info now lives in the streaming
                    # block, so this is intentionally empty.
                    trace_footer = ""

                    # MEDIA: convention — agent can attach files to its
                    # reply by writing a line of the form
                    #   MEDIA:/absolute/path/to/file
                    # anywhere in the answer. Each such path is sent
                    # as a Telegram attachment (video / photo / audio /
                    # document picked by extension) and the line is
                    # stripped from the textual reply so the user
                    # doesn't see the raw path. Mirrors the convention
                    # used by other gateways so a skill written for
                    # one bot ports directly to ours.
                    answer, _media_sent = await _strip_and_send_media(
                        answer or "", update,
                    )
                    if _media_sent:
                        agent.progress(
                            "media",
                            f"sent {_media_sent} attachment(s) from MEDIA: lines",
                        ) if hasattr(agent, "progress") else None

                    # Hermes-style assembly: markdown→Telegram HTML on
                    # the answer body, render under a clean divider
                    # with the trace + stats footer.
                    from .tg_format import (
                        markdown_to_telegram_html as _md_to_html,
                        render_answer_with_footer as _render_msg,
                        split_telegram_html as _split_tg_html,
                        telegram_html_to_plain as _tg_html_to_plain,
                    )
                    answer_html = _md_to_html(answer or "")
                    full_message = _render_msg(
                        answer_html=answer_html,
                        trace_footer=trace_footer,
                        stats_block=stats_block,
                    )

                    # Smart chunking — Telegram cap is 4096 chars
                    # including HTML tags. Keep the footer block whole
                    # in the last message so the user always sees the
                    # full thinking/stats summary at the bottom.
                    LIMIT = 4000
                    if len(full_message) <= LIMIT:
                        final_chunks = [full_message]
                    else:
                        # Separate body from footer for clean chunking.
                        tail_parts: list[str] = []
                        if trace_footer:
                            tail_parts.append(trace_footer)
                        if stats_block:
                            tail_parts.append(stats_block)
                        from .tg_format import _DIVIDER as _DIV
                        tail = (
                            f"<i>{_DIV}</i>\n\n" + "\n\n".join(tail_parts)
                            if tail_parts else ""
                        )
                        body_chunks: list[str] = _split_tg_html(answer_html, LIMIT)
                        if tail and body_chunks and (
                            len(body_chunks[-1]) + len(tail) + 2 <= LIMIT
                        ):
                            body_chunks[-1] = f"{body_chunks[-1]}\n\n{tail}"
                            final_chunks = body_chunks
                        elif tail:
                            final_chunks = body_chunks + [tail]
                        else:
                            final_chunks = body_chunks

                    # Hermes-style finalisation: the streaming
                    # placeholder STAYS in chat as the thinking trace
                    # (running list of tool calls). We just freeze
                    # it (one final edit to flush the latest state,
                    # then stop accepting updates). The actual answer
                    # is sent as a FRESH reply_text below — that's
                    # what triggers the user's push notification AND
                    # leaves the thinking trace visible above.
                    try:
                        await stream.freeze()
                    except Exception as e_freeze:
                        log.debug("TG placeholder freeze failed: %s", e_freeze)
                    for c in final_chunks:
                        try:
                            await update.message.reply_text(
                                c, parse_mode="HTML",
                                disable_web_page_preview=True,
                            )
                        except Exception as e_send:
                            # HTML parse error → retry as plain text.
                            log.warning(
                                "TG reply HTML failed (%s); "
                                "retrying as plain text", e_send,
                            )
                            await update.message.reply_text(
                                _tg_html_to_plain(c),
                                disable_web_page_preview=True,
                            )

                    # Round D + voice-fix: voice reply. When the user
                    # sent a voice message AND TTS is configured +
                    # enabled, also send the answer as audio. PTB
                    # needs the bytes wrapped in InputFile with an
                    # explicit filename for Telegram to accept WAV
                    # otherwise the upload silently 400s. We try
                    # reply_voice first (native TG voice bubble; PTB
                    # accepts WAV here in v20+), then fall back to
                    # reply_audio on PTB versions that are stricter.
                    try:
                        from .config import CONFIG as _C
                        from .tts import (
                            SYNTHESIZER as _TTS,
                            strip_markdown_for_speech,
                        )
                        tts_cfg = _C.tts
                        speak = (
                            tts_cfg.get("enabled_always", False)
                            or (
                                user_sent_voice
                                and tts_cfg.get("enabled_on_voice_input", True)
                            )
                        )
                        if speak and answer.strip():
                            cap = int(tts_cfg.get("max_chars", 1000) or 1000)
                            # Speak plain prose, not markdown: strip the
                            # emphasis/heading/code markers so the voice
                            # doesn't vocalize "asterisk underscore ...".
                            spoken = strip_markdown_for_speech(answer)
                            if len(spoken) > cap:
                                spoken = spoken[:cap]
                            audio_wav = await running_loop.run_in_executor(
                                None,
                                lambda: _TTS.synthesize(spoken),
                            )
                            if audio_wav:
                                self._voice_failure_told = False
                                # Telegram's native voice bubble needs OGG
                                # container + Opus codec, 48 kHz mono.
                                # WAV plays as a distorted bubble or a
                                # generic audio attachment depending on
                                # the client. Convert through ffmpeg
                                # when available; fall back to raw WAV
                                # so we ship SOMETHING on machines
                                # without ffmpeg installed.
                                from .tts import convert_wav_to_telegram_voice
                                audio, audio_fmt = await running_loop.run_in_executor(
                                    None,
                                    lambda: convert_wav_to_telegram_voice(audio_wav),
                                )
                                import io as _io
                                from telegram import InputFile
                                fname = "reply.ogg" if audio_fmt == "ogg" else "reply.wav"
                                voice_blob = _io.BytesIO(audio)
                                voice_blob.name = fname
                                # Try native voice bubble first.
                                sent = False
                                try:
                                    voice_blob.seek(0)
                                    await update.message.reply_voice(
                                        voice=InputFile(voice_blob, filename=fname),
                                    )
                                    sent = True
                                except Exception as e_voice:
                                    log.info(
                                        "TG reply_voice failed (%s) — "
                                        "falling back to reply_audio",
                                        e_voice,
                                    )
                                if not sent:
                                    voice_blob.seek(0)
                                    await update.message.reply_audio(
                                        audio=InputFile(voice_blob, filename=fname),
                                        title="agent voice reply",
                                    )
                            else:
                                # Synth produced no bytes — surface
                                # the reason so the user sees why
                                # the bot stayed silent on voice
                                # rather than puzzling over a missing
                                # bubble.
                                # Once per failure streak, in words a
                                # person can read. The raw exception,
                                # websocket URL included, used to follow
                                # every voice message for two weeks; the
                                # reason is in the log and in front of
                                # the agent (tts._report_failure).
                                _tts_err_msg = str(_TTS.status().get("last_error") or "")
                                log.warning("voice reply not sent: %s", _tts_err_msg)
                                _queue_tts_self_repair(speaker_id, _tts_err_msg, len(spoken))
                                if not self._voice_failure_told:
                                    self._voice_failure_told = True
                                    await update.message.reply_text(
                                        "⚠️ Voice reply is unavailable right "
                                        "now — answered in text."
                                    )
                    except Exception as _tts_err:
                        # Surface the error visibly — debugging silent
                        # TTS failures was painful. Cap the trace so
                        # we don't ship a 5KB stack into TG.
                        log.warning("TTS reply failed: %s", _tts_err, exc_info=True)
                        # Once per failure streak, like the no-audio case
                        # above: the trace is in the log, not for the chat.
                        if not self._voice_failure_told:
                            self._voice_failure_told = True
                            try:
                                await update.message.reply_text(
                                    "⚠️ Voice reply is unavailable right "
                                    "now — answered in text."
                                )
                            except Exception:
                                pass

                    # No session row here: run_unified persists every turn
                    # itself (both lanes). The copy this used to append was
                    # a second row per message under a different session —
                    # half the owner's history was duplicates, and readers
                    # of sessions.json counted every exchange twice.

                except Exception as e:
                    # log.exception (not log.error) so the FULL
                    # traceback lands in journalctl. We had a slice
                    # error reach chat as `Error: slice(None, 200,
                    # None)` and there was no traceback to debug from;
                    # use the exception logger so the next occurrence
                    # is diagnosable.
                    log.exception(
                        "Telegram bot error processing message", exc_info=e,
                    )
                    # Sanitize the user-visible message — `str(e)` can
                    # be empty (NetworkError), a slice repr (a
                    # different bug we're tracking), or a multi-line
                    # traceback. Force a short, single-line, human-
                    # readable error.
                    err_text = (str(e) or type(e).__name__).strip()
                    err_text = err_text.splitlines()[0] if err_text else type(e).__name__
                    if len(err_text) > 300:
                        err_text = err_text[:297] + "…"
                    # If the agent already produced an answer before
                    # the crash (i.e. post-processing failed, not the
                    # agent run itself), ship the answer FIRST so the
                    # user sees the actual reply, then a small error
                    # note. Pre-fix, a post-processing slice bug ate
                    # the entire turn and the user only saw
                    # "Error: ..." with no answer at all.
                    rescued_answer = ""
                    try:
                        if result is not None:
                            rescued_answer = (getattr(result, "answer", "") or "").strip()
                    except Exception:
                        rescued_answer = ""
                    if rescued_answer:
                        try:
                            await update.message.reply_text(rescued_answer[:4000])
                        except Exception:
                            pass
                    await update.message.reply_text(
                        f"⚠️ {type(e).__name__}: {err_text}"
                    )
                finally:
                    # Stop the typing-indicator refresher whether the
                    # turn completed cleanly, crashed, or was cancelled.
                    # Without this, every long message leaks a coroutine
                    # that keeps sending typing every 4s forever.
                    typing_task.cancel()
                    try:
                        await typing_task
                    except (asyncio.CancelledError, Exception):
                        pass

            app.add_handler(CommandHandler("start", handle_start))
            app.add_handler(CommandHandler("status", handle_status))
            app.add_handler(CommandHandler("sessions", handle_sessions))
            app.add_handler(CommandHandler("help", handle_help))
            app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
            # Media handlers route through the same handle_message so caption
            # text + attachment shas reach the agent in one turn.
            app.add_handler(MessageHandler(filters.PHOTO, handle_message))
            app.add_handler(MessageHandler(filters.VOICE, handle_message))
            app.add_handler(MessageHandler(filters.AUDIO, handle_message))
            app.add_handler(MessageHandler(filters.Document.ALL, handle_message))
            app.add_handler(MessageHandler(filters.VIDEO, handle_message))
            app.add_handler(MessageHandler(filters.VIDEO_NOTE, handle_message))
            # Inline-button callbacks (pairing approvals, future
            # self-mod approvals, etc.). The tg_interactive dispatcher
            # picks the right handler by callback_data prefix.
            app.add_handler(CallbackQueryHandler(handle_callback_query))

            # Eager-import the modules that register
            # tg_interactive callback handlers at module-load time
            # (`pair:`, `prop:`, `sched:`, `skill:`).
            # Without this, the first time the user pressed a button
            # on a pre-restart message we'd dispatch "no handler"
            # because the imports are otherwise lazy.
            try:
                from . import access as _access_eager  # noqa: F401
                from . import skills as _skills_eager  # noqa: F401
            except Exception as e:
                log.warning("callback module eager-import failed: %s", e)

            # Subscribe to self-mod proposal-created events so the
            # owner sees every new proposal as an inline-button DM.
            # Idempotent: a re-register on bot restart is a no-op.
            try:
                from . import self_modifier as _sm
                _sm.register_on_proposal_created(self._on_self_mod_proposal)
            except Exception as e:
                log.warning("self_modifier subscribe failed: %s", e)

            # Same for character revisions — the agent proposes, the owner
            # decides, in one tap from wherever they are.
            try:
                from . import soul_evolution as _se
                _se.register_on_revision_proposed(self._on_soul_revision)
            except Exception as e:
                log.warning("soul_evolution subscribe failed: %s", e)

            # Subscribe to scheduled-message events so the requester
            # gets a preview DM with a [❌ Cancel] button. Post-create
            # notification — the message is already scheduled; if the
            # owner spots a typo or a wrong time, one tap rescues it.
            try:
                from . import scheduled_messages as _sched
                _sched.register_on_message_scheduled(self._on_message_scheduled)
            except Exception as e:
                log.warning("scheduled_messages subscribe failed: %s", e)

            # Self-improvement loop: when the agent proposes a new
            # reusable skill, DM the owner with inline buttons —
            # [✅ Activate] [👀 Show] [❌ Delete]. The skill is
            # written disabled by default; only an owner press
            # toggles it live.
            try:
                from . import skills as _skills_mod
                _skills_mod.register_on_skill_proposed(self._on_skill_proposed)
            except Exception as e:
                log.warning("skills subscribe failed: %s", e)

            # Install gate removed 2026-05-21; installer.py module
            # purged 2026-05-23 (audit Important #8). The agent now
            # installs via terminal_exec directly.

            # T6 + supervisor follow-up: subscribe to background-job
            # completion. The supervisor takes over the user-facing
            # message — instead of the old passive DM ("job X done,
            # exit Y"), the agent re-engages, decides retry / deliver
            # / escalate, and the user only gets ONE final structured
            # DM at the chain's terminal. If the supervisor turn
            # itself crashes (degraded LLM / unexpected error), the
            # supervisor module sends a degraded DM via this same
            # channel so the user is never left in the dark.
            try:
                from .tools import background_jobs as _bg
                from . import job_supervisor as _jsup
                _bg.register_on_done(_jsup.on_job_completed)
                # Keep the legacy passive DM helper exposed via the
                # `CHANNELS` instance so `job_supervisor` can call
                # back into it for fallback / degraded paths.
                _jsup.set_fallback_dm(self._on_background_job_done)
            except Exception as e:
                log.warning("background-jobs subscribe failed: %s", e)

            loop.run_until_complete(app.initialize())
            # Surface the slash-command list to the Telegram UI so
            # the user gets autocomplete when typing /. Best-effort —
            # a transient API error here shouldn't keep the bot down.
            try:
                from telegram import BotCommand as _BC
                _commands = [
                    _BC("start",    "Connection check"),
                    _BC("status",   "Your role + bot health"),
                    _BC("sessions", "Your recent conversation threads"),
                    _BC("help",     "What I can do"),
                ]
                loop.run_until_complete(app.bot.set_my_commands(_commands))
            except Exception as e:
                log.warning("set_my_commands failed: %s", e)
            # Defensive: explicitly clear any webhook before polling.
            # If anything ever sets a webhook on this token (manual
            # curl, another deploy), getUpdates would 409 forever.
            # `drop_pending_updates=True` also flushes the queue so we
            # don't blast through old messages on restart.
            try:
                loop.run_until_complete(
                    app.bot.delete_webhook(drop_pending_updates=True)
                )
            except Exception as e:
                log.warning(
                    "Telegram bot %s: delete_webhook on start failed: %s",
                    self.channel_id, e,
                )
            loop.run_until_complete(app.start())
            loop.run_until_complete(app.updater.start_polling(drop_pending_updates=True))
            log.info("Telegram bot %s polling started successfully", self.channel_id)

            # Keep running until stopped
            while self._running:
                loop.run_until_complete(asyncio.sleep(1))

            loop.run_until_complete(app.updater.stop())
            loop.run_until_complete(app.stop())
            loop.run_until_complete(app.shutdown())

        except Exception as e:
            # Do NOT flip self._running here — the _run supervisor loop reads
            # it to decide between restart (transient crash) and exit (clean
            # stop). Keeping the thread alive also stops the external
            # watchdog from double-starting a second poller (Conflict storm).
            log.warning(
                "Telegram bot %s polling crashed (%s: %s) — supervisor will "
                "restart it", self.channel_id, type(e).__name__, e,
            )


# --------------- Channel Manager ---------------

class ChannelManager:
    """Manages all active channel connections."""

    def __init__(self):
        self._bots: dict[str, TelegramBot] = {}

    def start_channel(self, channel_id: str) -> dict:
        """Start a channel by its ID. Returns status."""
        ch = get_channel(channel_id)
        if not ch:
            return {"ok": False, "error": "Channel not found"}

        if not ch.get("enabled", False):
            return {"ok": False, "error": "Channel is disabled"}

        ch_type = ch.get("type", "")

        if ch_type == "telegram":
            token = ch.get("config", {}).get("bot_token", "")
            if not token:
                return {"ok": False, "error": "No bot token configured"}

            if channel_id in self._bots and self._bots[channel_id].is_running:
                return {"ok": True, "status": "already_running"}

            allowed = ch.get("config", {}).get("allowed_users", [])
            bot = TelegramBot(token=token, channel_id=channel_id, allowed_users=allowed)
            bot.start()
            self._bots[channel_id] = bot

            # Update status in storage
            ch["status"] = "running"
            ch["last_started"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_channel(ch)

            return {"ok": True, "status": "started"}
        else:
            return {"ok": False, "error": f"Unknown channel type: {ch_type}"}

    def stop_channel(self, channel_id: str) -> dict:
        """Stop a running channel."""
        if channel_id in self._bots:
            self._bots[channel_id].stop()
            del self._bots[channel_id]

        ch = get_channel(channel_id)
        if ch:
            ch["status"] = "stopped"
            save_channel(ch)

        return {"ok": True, "status": "stopped"}

    def channel_status(self, channel_id: str) -> str:
        if channel_id in self._bots and self._bots[channel_id].is_running:
            return "running"
        return "stopped"

    def status_all(self) -> dict[str, str]:
        return {cid: ("running" if bot.is_running else "stopped") for cid, bot in self._bots.items()}

    def auto_start(self) -> None:
        """Start all enabled channels that have auto_start=True."""
        for ch in _load_channels():
            if ch.get("enabled") and ch.get("auto_start"):
                try:
                    self.start_channel(ch["id"])
                except Exception as e:
                    log.error("Failed to auto-start channel %s: %s", ch["id"], e)

    def stop_all(self) -> None:
        for cid in list(self._bots.keys()):
            self.stop_channel(cid)

    def send_to_telegram_chat(self, chat_id: int, text: str) -> bool:
        """Send text to a SPECIFIC Telegram chat via whichever bot is
        running. Used by the boot-time interrupted-job notifier so a
        Telegram user who asked a question right before the server
        died sees a "sorry, I got interrupted" message instead of
        silence. Returns True on successful schedule, False when no
        bot is running."""
        for bot in self._bots.values():
            if bot.is_running:
                return bot.send_text(text, chat_id=chat_id)
        return False

    def deliver_dm(self, chat_id, text: str) -> bool:
        """Canonical one-off DM to a specific chat via a running bot.

        The single delivery path for internal senders that need to push
        an out-of-band message to a known chat: ask_user button-tap
        resume replies, the supervisor's final answer, and background-job
        heartbeats. Each of those used to hand-roll a loop over a
        `CHANNELS.channels` attribute that never existed — `ChannelManager`
        keeps its bots in `_bots` — so the loop ran over an empty dict and
        dropped every message silently. Routing them through one method
        kills that whole class of bug.

        Returns True once a running bot accepts the send. Logs a warning
        and returns False when nothing was delivered, so a silent drop is
        visible in the journal instead of vanishing. Uses `send_text`
        (plain, chunked at Telegram's length limit) — reliable for
        notification copy and immune to HTML-entity parse failures.
        """
        if chat_id is None:
            return False
        for bot in self._bots.values():
            if bot.is_running:
                if bot.send_text(text, chat_id=chat_id):
                    return True
        log.warning("deliver_dm: no running bot delivered to chat_id=%s",
                    chat_id)
        return False

    def send_to_first_telegram(self, text: str) -> bool:
        """Round E: forward arbitrary text to the first running
        Telegram bot's most-recent chat. Used by the WebUI's
        compose-as-telegram mode after agent.run completes — the
        answer renders in the WebUI AND lands in the user's TG so
        the conversation thread stays continuous.

        Returns True on successful schedule, False when no bot is
        running or it has never received a message (no chat_id to
        reply to). Multi-bot or multi-user routing would need a
        richer addressing scheme; for a personal assistant the
        first-running-bot heuristic is exactly right.
        """
        for bot in self._bots.values():
            if bot.is_running:
                return bot.send_text(text)
        return False


CHANNELS = ChannelManager()
