"""
Cost-per-call dashboard: reads the real `llm_call` usage recorded by
observability.py for the scenarios in the most recent eval_harness.py run
(docs/eval_report.json's session_ids -- not every event in logs/events.jsonl,
which also holds ad hoc smoke-test and MCP-demo traffic from this build) and
turns it into a per-scenario cost table plus a projection to the brief's
5-lakh-outlets/day target.

This is real measured spend from this build, not a model-card estimate --
see cost.py's docstring for the pricing table's own caveats (checked once,
dated, not a live feed).

Run: python -m backend.cost_dashboard
"""
import json
from pathlib import Path

from . import cost, data, observability

EVAL_REPORT_PATH = Path(__file__).resolve().parent.parent / "docs" / "eval_report.json"
REPORT_MD_PATH = Path(__file__).resolve().parent.parent / "docs" / "cost_report.md"
DASHBOARD_HTML_PATH = Path(__file__).resolve().parent.parent / "docs" / "cost_dashboard.html"

CALLS_PER_DAY_TARGET = 500_000


def _scenario_cost(session_id: str) -> dict:
    """LLM cost (real, from logged token usage) plus speech cost (real TTS
    characters + estimated STT duration, from logged tts_call/stt_call
    events -- see cost.speech_cost_usd) for one session's trace. The eval
    harness talks to the agent in text, so eval sessions have zero
    tts_call/stt_call events and therefore zero measured speech cost here;
    _eval_summary separately estimates what speech/telephony cost a real
    voice call would add, using these scenarios' real reply text lengths."""
    turns = 0
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    unpriced_models = set()
    tts_chars = 0
    stt_turns = 0
    final_text_chars = 0
    has_transcript = False
    started_at = None
    for e in observability.read_trace(session_id):
        if started_at is None and e.get("ts"):
            started_at = e["ts"]
        if e["event_type"] in ("user_text", "assistant_text"):
            has_transcript = True
            continue
        if e["event_type"] == "tts_call" and e.get("ok"):
            tts_chars += e.get("chars", 0)
            continue
        if e["event_type"] == "stt_call" and e.get("ok"):
            stt_turns += 1
            continue
        if e["event_type"] != "llm_call":
            continue
        usage = e.get("usage")
        if not usage:
            continue
        turns += 1
        input_tokens += usage.get("input_tokens", 0)
        output_tokens += usage.get("output_tokens", 0)
        c = cost.cost_usd(usage.get("model", ""), usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        if c is None:
            unpriced_models.add(usage.get("model", "unknown"))
        else:
            cost_usd += c
        try:
            ft = json.loads(e.get("result_summary") or "{}").get("final_text")
        except json.JSONDecodeError:
            ft = None
        if ft:
            final_text_chars += len(ft)
    speech_cost = cost.speech_cost_usd(tts_chars, stt_turns)
    return {
        "turns": turns,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "unpriced_models": sorted(unpriced_models),
        "tts_chars": tts_chars,
        "stt_turns": stt_turns,
        "final_text_chars": final_text_chars,
        "speech_cost_usd": speech_cost,
        "all_in_cost_usd": cost_usd + speech_cost,
        "has_transcript": has_transcript,
        "started_at": started_at,
    }


def run() -> list[dict]:
    scenarios = json.loads(EVAL_REPORT_PATH.read_text())
    rows = []
    for s in scenarios:
        c = _scenario_cost(s["session_id"])
        rows.append({"scenario_id": s["scenario_id"], "scenario_name": s["scenario_name"], **c})
    return rows


def _eval_summary(rows: list[dict]) -> dict:
    total_cost = sum(r["cost_usd"] for r in rows)
    total_turns = sum(r["turns"] for r in rows)
    total_input = sum(r["input_tokens"] for r in rows)
    total_output = sum(r["output_tokens"] for r in rows)
    total_final_text_chars = sum(r["final_text_chars"] for r in rows)
    n = len(rows)
    avg_cost_per_call = total_cost / n if n else 0.0
    avg_turns_per_call = total_turns / n if n else 0.0
    avg_final_text_chars_per_call = total_final_text_chars / n if n else 0.0

    # The eval harness talks to the agent in text, so none of these 19
    # scenarios ever actually called Sarvam or Twilio -- this is what that
    # same conversation WOULD have cost over a real voice channel, using
    # each scenario's own real reply-text length (for TTS) and turn count
    # (for STT duration and call-minutes), at cost.py's documented rates.
    # Kept as its own number rather than folded silently into "cost per
    # call" above, so a reader can see the LLM-only figure is real and this
    # one is a modelled estimate.
    avg_speech_cost_estimate = cost.speech_cost_usd(avg_final_text_chars_per_call, avg_turns_per_call)
    avg_telephony_cost_estimate = cost.telephony_cost_usd(avg_turns_per_call)
    avg_allin_cost_per_call = avg_cost_per_call + avg_speech_cost_estimate + avg_telephony_cost_estimate

    daily_cost = avg_cost_per_call * CALLS_PER_DAY_TARGET
    daily_cost_allin = avg_allin_cost_per_call * CALLS_PER_DAY_TARGET
    return {
        "scenarios": rows,
        "total_scenarios": n,
        "total_turns": total_turns,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cost_usd": total_cost,
        "avg_cost_per_call": avg_cost_per_call,
        "avg_turns_per_call": avg_turns_per_call,
        "avg_speech_cost_estimate": avg_speech_cost_estimate,
        "avg_telephony_cost_estimate": avg_telephony_cost_estimate,
        "avg_allin_cost_per_call": avg_allin_cost_per_call,
        "unpriced_models": sorted({m for r in rows for m in r["unpriced_models"]}),
        "projection": {
            "calls_per_day_target": CALLS_PER_DAY_TARGET,
            "daily_cost_usd": daily_cost,
            "monthly_cost_usd": daily_cost * 30,
            "daily_cost_allin_usd": daily_cost_allin,
            "monthly_cost_allin_usd": daily_cost_allin * 30,
        },
    }


def _all_session_ids() -> list[str]:
    """Session ids in first-seen order, scanning events.jsonl once -- used to
    find "live" sessions (real browser/call-demo traffic from this build)
    that aren't part of the eval_harness run, so the dashboard can show
    actual incurred spend alongside the eval-based projection."""
    if not observability.EVENTS_PATH.exists():
        return []
    seen: dict[str, None] = {}
    with open(observability.EVENTS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = rec.get("session_id")
            if sid:
                seen.setdefault(sid, None)
    return list(seen.keys())


def _by_retailer(sessions: list[dict]) -> list[dict]:
    """One row per trader instead of one row per call -- a trader called
    five times was showing up as five near-identical rows, which is what
    "don't show one trader multiple times" is about. Each row is a trader
    to drill into (pick it via the retailer_id filter on live_sessions_summary
    to see their individual calls), sorted by most recently called."""
    groups: dict[str, list[dict]] = {}
    for s in sessions:
        groups.setdefault(s["retailer_id"] or "unknown", []).append(s)
    rows = []
    for rid, rows_for_retailer in groups.items():
        starts = [r["started_at"] for r in rows_for_retailer if r["started_at"]]
        rows.append({
            "retailer_id": rid,
            "retailer_name": rows_for_retailer[0]["retailer_name"],
            "call_count": len(rows_for_retailer),
            "total_cost_usd": sum(r["cost_usd"] for r in rows_for_retailer),
            "total_allin_cost_usd": sum(r["all_in_cost_usd"] for r in rows_for_retailer),
            "avg_cost_per_call": sum(r["cost_usd"] for r in rows_for_retailer) / len(rows_for_retailer),
            "last_called_at": max(starts) if starts else None,
        })
    rows.sort(key=lambda r: r["last_called_at"] or 0, reverse=True)
    return rows


def live_sessions_summary(retailer_id: str | None = None) -> dict:
    """Real spend from actual sessions run against this server (Browser
    Demo / Real Phone Call / Smart Dialer tabs, manual smoke tests, etc.),
    as opposed to the eval_harness.py scripted scenarios -- the two are
    kept separate because mixing them would understate "cost per real
    call" with low-turn smoke tests and vice versa.

    With no retailer_id, "sessions" is the recent cross-trader feed (capped)
    plus "by_retailer", one row per trader for a picker to choose from. With
    a retailer_id, "sessions" is that trader's full call history instead
    (uncapped) and "by_retailer" is omitted -- the caller already knows
    which trader they're looking at."""
    eval_session_ids = {s["session_id"] for s in json.loads(EVAL_REPORT_PATH.read_text())} if EVAL_REPORT_PATH.exists() else set()
    sessions = []
    for sid in _all_session_ids():
        if sid in eval_session_ids:
            continue
        trace = observability.read_trace(sid)
        c = _scenario_cost(sid)
        # Chat transcripts are only persisted from the point observability.
        # record() was added (agent.py) -- sessions run before that have no
        # user_text/assistant_text events at all, so "View chat" can never
        # work for them. Leaving them out of the dashboard entirely rather
        # than showing a row that always dead-ends.
        if c["turns"] == 0 or not c["has_transcript"]:
            continue
        sid_retailer_id = next((e.get("retailer_id") for e in trace if e.get("retailer_id")), None)
        if retailer_id and sid_retailer_id != retailer_id:
            continue
        retailer = data.get_retailer(sid_retailer_id) if sid_retailer_id else None
        retailer_name = retailer["Retailer_Name"] if retailer else None
        sessions.append({"session_id": sid, "retailer_id": sid_retailer_id, "retailer_name": retailer_name, **c})
    # _all_session_ids() is first-seen order (chronological) -- most-recent-
    # first is more useful to look at, and this build has accumulated a lot
    # of sessions from eval reruns/smoke tests, so only the most recent ones
    # are worth showing individually; totals below still cover every one.
    recent = list(reversed(sessions))
    by_retailer = _by_retailer(sessions) if not retailer_id else None
    shown_limit = 20 if not retailer_id else len(sessions)
    n = len(sessions)
    total_turns = sum(s["turns"] for s in sessions)
    total_cost = sum(s["cost_usd"] for s in sessions)
    total_speech_cost = sum(s["speech_cost_usd"] for s in sessions)
    total_all_in_cost = sum(s["all_in_cost_usd"] for s in sessions)
    avg_turns_per_call = total_turns / n if n else 0.0
    avg_cost_per_call = total_cost / n if n else 0.0
    avg_speech_cost_per_call = total_speech_cost / n if n else 0.0
    # Telephony cost has no real per-session measurement (see cost.py), so
    # it's estimated here the same way _eval_summary estimates it: from this
    # same population's own average turn count, not a separate assumption.
    avg_telephony_cost_estimate = cost.telephony_cost_usd(avg_turns_per_call)
    avg_allin_cost_per_call = avg_cost_per_call + avg_speech_cost_per_call + avg_telephony_cost_estimate
    daily_cost_allin = avg_allin_cost_per_call * CALLS_PER_DAY_TARGET
    return {
        "sessions": recent[:shown_limit],
        "total_sessions": n,
        "shown_sessions": min(shown_limit, n),
        "total_turns": total_turns,
        "total_cost_usd": total_cost,
        "total_speech_cost_usd": total_speech_cost,
        "total_all_in_cost_usd": total_all_in_cost,
        "avg_turns_per_call": avg_turns_per_call,
        "avg_cost_per_call": avg_cost_per_call,
        "avg_speech_cost_per_call": avg_speech_cost_per_call,
        "avg_telephony_cost_estimate": avg_telephony_cost_estimate,
        "avg_allin_cost_per_call": avg_allin_cost_per_call,
        "unpriced_models": sorted({m for s in sessions for m in s["unpriced_models"]}),
        "projection": {
            "calls_per_day_target": CALLS_PER_DAY_TARGET,
            "daily_cost_allin_usd": daily_cost_allin,
            "monthly_cost_allin_usd": daily_cost_allin * 30,
        },
        "by_retailer": by_retailer,
    }


def report_data(retailer_id: str | None = None) -> dict:
    """Combined payload for the frontend's Cost Dashboard tab -- computed
    live on every request (this prototype's data is tiny, no caching
    needed), not read from the static docs/cost_report.md snapshot."""
    return {"eval": _eval_summary(run()), "live": live_sessions_summary(retailer_id)}


def write_reports(rows: list[dict]) -> None:
    s = _eval_summary(rows)
    n = s["total_scenarios"]
    proj = s["projection"]
    any_unpriced = s["unpriced_models"]
    male_voice_note_per_100_chars = cost.TWILIO_SAY_USD_PER_100_CHARS["male"]

    lines = [
        "# Cost-per-call dashboard\n",
        f"Generated by `python -m backend.cost_dashboard` from the {n}-scenario eval run "
        f"(`docs/eval_report.json`), using real token usage recorded by `observability.py` -- "
        "not an estimate.\n",
        "## Headline numbers\n",
        f"- **Total LLM calls (turns) across {n} scenarios:** {s['total_turns']} ({s['avg_turns_per_call']:.1f}/call average)",
        f"- **Total tokens:** {s['total_input_tokens']:,} input + {s['total_output_tokens']:,} output",
        f"- **Total measured LLM cost:** ${s['total_cost_usd']:.5f}",
        f"- **Average LLM cost per completed call:** ${s['avg_cost_per_call']:.5f}",
        f"- **Projected LLM-only cost at {CALLS_PER_DAY_TARGET:,} calls/day:** ${proj['daily_cost_usd']:,.2f}/day -> ${proj['monthly_cost_usd']:,.2f}/month",
        "",
        f"- **Estimated all-in cost per call (LLM + speech + telephony):** ${s['avg_allin_cost_per_call']:.5f} "
        f"(LLM ${s['avg_cost_per_call']:.5f} measured + speech ${s['avg_speech_cost_estimate']:.5f} + "
        f"telephony ${s['avg_telephony_cost_estimate']:.5f}, both estimated -- see `cost.py`'s speech/telephony "
        "section for which parts are real counts vs assumptions)",
        f"- **Projected all-in cost at {CALLS_PER_DAY_TARGET:,} calls/day:** ${proj['daily_cost_allin_usd']:,.2f}/day -> ${proj['monthly_cost_allin_usd']:,.2f}/month",
        f"- **Real-call voice note:** a real Twilio call's male voice (Google Neural2, vs. Polly's free female voice) "
        f"costs an extra ${male_voice_note_per_100_chars:.4f} per 100 characters spoken -- not in the estimate "
        "above (that estimate models our own Sarvam-voice channels), but a real, measured difference on the Real "
        "Phone Call tab specifically.",
    ]
    if any_unpriced:
        lines.append(f"- **Note:** no pricing on file for: {', '.join(any_unpriced)} -- cost for those calls is omitted, not zero (see cost.py).")
    lines.append("\n## Per-scenario breakdown\n")
    lines.append("| Scenario | Turns | Input tokens | Output tokens | LLM cost (USD) | Est. all-in cost (USD) |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['scenario_id']} — {r['scenario_name']} | {r['turns']} | {r['input_tokens']:,} | {r['output_tokens']:,} "
            f"| ${r['cost_usd']:.5f} | ${r['cost_usd'] + cost.speech_cost_usd(r['final_text_chars'], r['turns']) + cost.telephony_cost_usd(r['turns']):.5f} |"
        )

    REPORT_MD_PATH.write_text("\n".join(lines))
    print(f"Wrote {REPORT_MD_PATH}")

    _write_html(rows, s)
    print(f"Wrote {DASHBOARD_HTML_PATH}")


def _write_html(rows, s) -> None:
    total_turns, total_input, total_output = s["total_turns"], s["total_input_tokens"], s["total_output_tokens"]
    total_cost, avg_cost_per_call, avg_turns_per_call = s["total_cost_usd"], s["avg_cost_per_call"], s["avg_turns_per_call"]
    proj = s["projection"]
    daily_cost, monthly_cost = proj["daily_cost_usd"], proj["monthly_cost_usd"]
    daily_cost_allin, monthly_cost_allin = proj["daily_cost_allin_usd"], proj["monthly_cost_allin_usd"]
    max_cost = max((r["cost_usd"] for r in rows), default=0.0) or 1.0
    bars = "\n".join(
        f'''
        <div class="bar-row" tabindex="0">
          <span class="bar-label">{r["scenario_id"]}</span>
          <span class="bar-track"><span class="bar-fill" style="width:{(r["cost_usd"] / max_cost * 100):.2f}%"></span></span>
          <span class="bar-value">${r["cost_usd"]:.5f}</span>
          <span class="bar-tooltip">{r["scenario_name"]}<br>{r["turns"]} LLM turns · {r["input_tokens"]:,} in / {r["output_tokens"]:,} out tokens</span>
        </div>'''
        for r in rows
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Marico AI Telecalling — Cost Dashboard</title>
<style>
  .viz-root {{
    color-scheme: light;
    --surface-1: #ffffff;
    --page: #f9f9f9;
    --text-primary: #191919;
    --text-secondary: #666666;
    --series-1: #257de0;
    --grid: #e7e7e7;
    --baseline: #c2c2c2;
    --border: rgba(11,11,11,0.10);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--page);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color: var(--text-primary);
  }}
  .viz-root {{ max-width: 920px; margin: 0 auto; padding: 32px 24px 48px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .subtitle {{ color: var(--text-secondary); font-size: 13px; margin: 0 0 28px; }}
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 36px; }}
  .tile {{
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px;
  }}
  .tile .label {{ color: var(--text-secondary); font-size: 12px; margin-bottom: 6px; }}
  .tile .value {{ font-size: 26px; font-weight: 600; font-variant-numeric: proportional-nums; }}
  .tile .hint {{ color: var(--text-secondary); font-size: 11px; margin-top: 4px; }}
  .tile.accent .value {{ color: var(--series-1); }}
  h2 {{ font-size: 15px; margin: 0 0 14px; color: var(--text-primary); }}
  .chart {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px 8px; }}
  .bar-row {{
    display: grid; grid-template-columns: 48px 1fr 90px; align-items: center; gap: 10px;
    padding: 6px 0; border-bottom: 1px solid var(--grid); position: relative;
  }}
  .bar-row:last-child {{ border-bottom: none; }}
  .bar-label {{ font-size: 12px; color: var(--text-secondary); font-variant-numeric: tabular-nums; }}
  .bar-track {{ height: 14px; background: var(--grid); border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ display: block; height: 100%; background: var(--series-1); border-radius: 4px; min-width: 2px; }}
  .bar-value {{ font-size: 12px; text-align: right; font-variant-numeric: tabular-nums; color: var(--text-primary); }}
  .bar-tooltip {{
    display: none; position: absolute; left: 56px; top: -4px; transform: translateY(-100%);
    background: var(--text-primary); color: #fff; font-size: 11px; line-height: 1.5;
    padding: 6px 9px; border-radius: 6px; white-space: nowrap; z-index: 5;
  }}
  .bar-row:hover .bar-tooltip, .bar-row:focus .bar-tooltip {{ display: block; }}
  footer {{ color: var(--text-secondary); font-size: 11px; margin-top: 28px; }}
</style>
</head>
<body>
<div class="viz-root">
  <h1>Marico AI Telecalling — Cost Dashboard</h1>
  <p class="subtitle">Real token usage measured across the {len(rows)}-scenario agentic evaluation run (see docs/eval_report.md), priced from docs' cost.py table.</p>

  <div class="tiles">
    <div class="tile"><div class="label">LLM turns (total)</div><div class="value">{total_turns}</div><div class="hint">{avg_turns_per_call:.1f} / call average</div></div>
    <div class="tile"><div class="label">Tokens (in / out)</div><div class="value">{total_input:,} / {total_output:,}</div></div>
    <div class="tile"><div class="label">Measured cost (this run)</div><div class="value">${total_cost:.5f}</div></div>
    <div class="tile accent"><div class="label">Avg LLM cost / call</div><div class="value">${avg_cost_per_call:.5f}</div></div>
    <div class="tile accent"><div class="label">Projected LLM-only @ 5L calls/day</div><div class="value">${daily_cost:,.0f}/day</div><div class="hint">${monthly_cost:,.0f}/month</div></div>
    <div class="tile accent"><div class="label">Est. all-in cost / call</div><div class="value">${s["avg_allin_cost_per_call"]:.5f}</div><div class="hint">LLM + speech (measured TTS chars + estimated STT) + telephony (estimated minutes)</div></div>
    <div class="tile accent"><div class="label">Projected all-in @ 5L calls/day</div><div class="value">${daily_cost_allin:,.0f}/day</div><div class="hint">${monthly_cost_allin:,.0f}/month</div></div>
  </div>

  <h2>Cost per scenario (USD, LLM only)</h2>
  <div class="chart">
    {bars}
  </div>
  <p class="subtitle">The eval harness talks to the agent in text, so it never actually calls Sarvam or Twilio -- the all-in tiles above model what a real voice call would additionally cost, using these scenarios' own real reply-text lengths for TTS and an assumed duration for STT/telephony (see backend/cost.py).</p>
  <footer>Generated by backend/cost_dashboard.py. Pricing is dated (checked 2026-12-08) and may not reflect current provider rates — see backend/cost.py.</footer>
</div>
</body>
</html>
"""
    DASHBOARD_HTML_PATH.write_text(html)


if __name__ == "__main__":
    write_reports(run())
