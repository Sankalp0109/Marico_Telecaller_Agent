"""
Minimal structured observability: every LLM call, speech call, and tool
call is recorded as one JSON-line event, correlated by session_id (the
"trace") with a per-call span id and duration. This is a deliberately
dependency-free stand-in for a real tracing backend (OpenTelemetry +
Jaeger/Datadog/Honeycomb) -- see docs/E_roadmap.md for that upgrade path.
What matters for this prototype is that every call is genuinely traceable
end-to-end right now (open logs/events.jsonl, or GET
/api/observability/trace/{session_id}), not the wire format it's stored in.
"""
import json
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import config

log = config.get_logger(__name__)

EVENTS_PATH = Path(__file__).resolve().parent.parent / "logs" / "events.jsonl"
EVENTS_PATH.parent.mkdir(exist_ok=True)

_lock = threading.Lock()


class Span:
    def __init__(self, event_type: str, session_id: str, tags: dict):
        self.event_type = event_type
        self.session_id = session_id
        self.tags = tags
        self.span_id = uuid.uuid4().hex[:12]
        self._start = time.monotonic()
        self._result: Any = None
        self._has_result = False

    def set_result(self, result: Any) -> None:
        self._result = result
        self._has_result = True

    def set_tag(self, key: str, value: Any) -> None:
        self.tags[key] = value


@contextmanager
def span(event_type: str, session_id: str, **tags):
    """Usage: `with observability.span("llm_call", session_id, provider=...) as sp: ...; sp.set_result(x)`.
    Emits exactly one JSON-line event on exit, success or failure."""
    sp = Span(event_type, session_id, tags)
    error = None
    try:
        yield sp
    except Exception as e:  # noqa: BLE001 -- re-raised below; this only records it
        error = str(e)
        raise
    finally:
        duration_ms = round((time.monotonic() - sp._start) * 1000, 1)
        record = {
            "ts": round(time.time(), 3),
            "session_id": session_id,
            "span_id": sp.span_id,
            "event_type": event_type,
            "duration_ms": duration_ms,
            "ok": error is None,
            "error": error,
            **_json_safe(sp.tags),
        }
        if sp._has_result:
            record["result_summary"] = _summarize(sp._result)
        _emit(record)


def _json_safe(tags: dict) -> dict:
    out = {}
    for k, v in tags.items():
        try:
            json.dumps(v, default=str)
            out[k] = v
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


def _summarize(result: Any) -> str:
    # Truncated so e.g. a full product-catalogue tool result doesn't bloat
    # the trace log -- the point of a trace is "what happened", not a data
    # dump best left to the tool's own data source.
    try:
        s = json.dumps(result, default=str)
    except (TypeError, ValueError):
        s = str(result)
    return s[:500]


def record(event_type: str, session_id: str, **fields) -> None:
    """One-shot event with no duration/timing, for things that happen
    rather than take time (a spoken turn being logged) -- unlike span(),
    which wraps an operation. Used so the conversation transcript survives
    this server restarting (agent.session.events, where the turns also
    live, is in-memory only and is lost on restart); see main.py's
    /api/call/{session_id}/transcript, which reads from here instead."""
    _emit({
        "ts": round(time.time(), 3),
        "session_id": session_id,
        "span_id": uuid.uuid4().hex[:12],
        "event_type": event_type,
        "duration_ms": 0.0,
        "ok": True,
        "error": None,
        **_json_safe(fields),
    })


def _emit(record: dict) -> None:
    line = json.dumps(record, default=str)
    with _lock:
        with open(EVENTS_PATH, "a") as f:
            f.write(line + "\n")


def read_trace(session_id: str) -> list[dict]:
    """All recorded events for one call, in order -- the full LLM/tool/
    speech timeline main.py's /api/observability/trace endpoint serves."""
    if not EVENTS_PATH.exists():
        return []
    events = []
    with open(EVENTS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("session_id") == session_id:
                events.append(rec)
    return events
