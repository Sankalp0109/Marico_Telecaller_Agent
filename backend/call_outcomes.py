"""
Call-outcome dashboard: classifies every session that has at least one
logged turn (eval_harness.py scenarios and real sessions run against this
server alike) by how it ended, and separately reports "call success rate" --
not a subjective judgement, but the fraction of calls that did NOT hit one
of this build's own known technical-failure paths (an LLM API error mid-call,
or the tool-call-budget safety valve in agent.py's _run_turn -- see
docs/E_roadmap.md / agent.py for the incident that path was built from).
Every other way a call can end (order confirmed, callback scheduled,
do-not-call recorded, escalated to a human sales rep by the retailer's own
request, no order because the retailer wasn't interested) is a legitimate
business outcome, not a failure -- conflating "escalated" with "failed"
would make the one real KPI stakeholders asked for (order conversion)
indistinguishable from a harness bug.

Run via the API: GET /api/outcomes/report (see main.py).
"""
from . import data, observability
from .cost_dashboard import EVAL_REPORT_PATH, _all_session_ids
import json

# The only two escalate_to_human reasons this build's own code generates for
# a harness-side failure rather than a retailer-driven business reason (see
# agent.py's _run_turn) -- every other reason string reaching this tool is
# the model describing something the retailer said or asked for.
TECHNICAL_FAILURE_REASONS = {"agent exceeded tool-call budget for a single turn"}
TECHNICAL_FAILURE_PREFIXES = ("LLM API error mid-call",)

OUTCOME_LABELS = {
    "order_confirmed": "Order confirmed",
    "technical_failure": "Technical failure (escalated)",
    "do_not_call": "Do-not-call recorded",
    "callback_scheduled": "Callback scheduled",
    "escalated_to_human": "Escalated to human (by request)",
    "complaint_logged": "Complaint logged",
    "no_order": "No order / not interested",
}


def _session_outcome(session_id: str) -> dict | None:
    turns = 0
    retailer_id = None
    confirmed_order = False
    order_lines = 0
    order_value_inr = 0
    callback = False
    do_not_call = False
    complaint = False
    escalation_reason = None
    technical_failure = False
    has_transcript = False
    started_at = None

    for e in observability.read_trace(session_id):
        if started_at is None and e.get("ts"):
            started_at = e["ts"]
        if e["event_type"] in ("user_text", "assistant_text"):
            has_transcript = True
            continue
        if e["event_type"] == "llm_call" and e.get("ok"):
            turns += 1
            continue
        if e["event_type"] != "tool_call" or not e.get("ok"):
            continue
        retailer_id = retailer_id or e.get("retailer_id")
        name = e.get("tool")
        tool_input = e.get("input") or {}
        if name == "add_order_item":
            order_lines += 1
        elif name == "confirm_order":
            try:
                result = json.loads(e.get("result_summary") or "{}")
            except json.JSONDecodeError:
                result = {}
            order_value_inr = result.get("order_value_inr", order_value_inr)
            confirmed_order = True
        elif name == "record_callback":
            callback = True
        elif name == "set_do_not_call":
            do_not_call = True
        elif name == "log_complaint":
            complaint = True
        elif name == "escalate_to_human":
            reason = tool_input.get("reason", "")
            escalation_reason = reason
            if reason in TECHNICAL_FAILURE_REASONS or reason.startswith(TECHNICAL_FAILURE_PREFIXES):
                technical_failure = True

    if turns == 0 or not has_transcript:
        # Chat transcripts are only persisted from the point observability.
        # record() was added (agent.py) -- a session from before that has
        # no user_text/assistant_text events, so "View chat" can never work
        # for it. Leaving it out entirely rather than showing a row that
        # always dead-ends.
        return None

    # A confirm_order call against an empty draft is a degenerate case the
    # prompt shouldn't produce, but order_lines == 0 means no SKU was ever
    # actually added -- don't count that as a real order.
    confirmed_order = confirmed_order and order_lines > 0

    if confirmed_order:
        outcome = "order_confirmed"
    elif technical_failure:
        outcome = "technical_failure"
    elif do_not_call:
        outcome = "do_not_call"
    elif callback:
        outcome = "callback_scheduled"
    elif escalation_reason:
        outcome = "escalated_to_human"
    elif complaint:
        outcome = "complaint_logged"
    else:
        outcome = "no_order"

    retailer = data.get_retailer(retailer_id) if retailer_id else None
    return {
        "session_id": session_id,
        "retailer_id": retailer_id,
        "retailer_name": retailer["Retailer_Name"] if retailer else None,
        "started_at": started_at,
        "turns": turns,
        "outcome": outcome,
        "outcome_label": OUTCOME_LABELS[outcome],
        "order_lines": order_lines,
        "order_value_inr": order_value_inr,
        "escalation_reason": escalation_reason,
    }


def _summarize(outcomes: list[dict]) -> dict:
    total = len(outcomes)
    technical_failures = sum(1 for o in outcomes if o["outcome"] == "technical_failure")
    confirmed = [o for o in outcomes if o["outcome"] == "order_confirmed"]
    by_outcome: dict[str, int] = {}
    for o in outcomes:
        by_outcome[o["outcome"]] = by_outcome.get(o["outcome"], 0) + 1

    return {
        "total_calls": total,
        "technical_failures": technical_failures,
        "success_rate": (1 - technical_failures / total) if total else None,
        "orders_confirmed": len(confirmed),
        "order_conversion_rate": (len(confirmed) / total) if total else None,
        "total_order_value_inr": sum(o["order_value_inr"] for o in confirmed),
        "by_outcome": [
            {"outcome": k, "label": OUTCOME_LABELS.get(k, k), "count": v, "pct": v / total if total else 0}
            for k, v in sorted(by_outcome.items(), key=lambda kv: -kv[1])
        ],
    }


def _by_retailer(outcomes: list[dict]) -> list[dict]:
    """One row per trader instead of one row per call -- a trader called
    five times was showing up as five near-identical rows. Pick a trader's
    retailer_id via report_data()'s filter to drill into their individual
    calls instead."""
    groups: dict[str, list[dict]] = {}
    for o in outcomes:
        groups.setdefault(o["retailer_id"] or "unknown", []).append(o)
    rows = []
    for rid, rows_for_retailer in groups.items():
        starts = [o["started_at"] for o in rows_for_retailer if o["started_at"]]
        confirmed = [o for o in rows_for_retailer if o["outcome"] == "order_confirmed"]
        rows.append({
            "retailer_id": rid,
            "retailer_name": rows_for_retailer[0]["retailer_name"],
            "call_count": len(rows_for_retailer),
            "orders_confirmed": len(confirmed),
            "total_order_value_inr": sum(o["order_value_inr"] for o in confirmed),
            "last_outcome_label": rows_for_retailer[0]["outcome_label"],  # rows_for_retailer is already most-recent-first
            "last_called_at": max(starts) if starts else None,
        })
    rows.sort(key=lambda r: r["last_called_at"] or 0, reverse=True)
    return rows


def report_data(retailer_id: str | None = None) -> dict:
    """Eval-scenario outcomes and live-session outcomes kept separate, same
    reasoning as cost_dashboard.py's eval/live split: mixing scripted test
    scenarios (deliberately covering edge cases like do-not-call and
    complaints at a much higher rate than real traffic would) with real
    usage would misrepresent both.

    With no retailer_id, "sessions" is the recent cross-trader feed (capped)
    plus "by_retailer" for a trader picker. With a retailer_id, "sessions"
    is that trader's full call history instead (uncapped)."""
    eval_session_ids = {s["session_id"] for s in json.loads(EVAL_REPORT_PATH.read_text())} if EVAL_REPORT_PATH.exists() else set()
    eval_outcomes = []
    live_outcomes = []
    for sid in _all_session_ids():
        o = _session_outcome(sid)
        if not o:
            continue
        if sid in eval_session_ids:
            eval_outcomes.append(o)
        elif not retailer_id or o["retailer_id"] == retailer_id:
            live_outcomes.append(o)

    live_outcomes.reverse()  # most-recent-first, same convention as cost_dashboard's live sessions table
    by_retailer = _by_retailer(live_outcomes) if not retailer_id else None
    shown_limit = 20 if not retailer_id else len(live_outcomes)
    return {
        "eval": _summarize(eval_outcomes),
        "live": {
            **_summarize(live_outcomes),
            "sessions": live_outcomes[:shown_limit],
            "shown_sessions": min(shown_limit, len(live_outcomes)),
            "by_retailer": by_retailer,
        },
    }
