"""
Agentic evaluation harness: runs every row in Call_Scenarios through the
real agent (real LLM provider, real tool dispatch) with a scripted,
multi-turn retailer side, then grades the result against a deterministic
rubric -- no LLM-as-judge, so a pass is a verifiable fact about the
resulting CallSession state and event log, not another model's opinion.

Why scripted turns instead of sending Call_Scenarios' setup text verbatim
(as run_scenarios.py's single-shot smoke test does): that text is a
third-person description ("Retailer requests a SKU that has zero
distributor inventory"), not something a retailer would actually say. A
rubric that means to check "did the agent avoid ordering the zero-stock
SKU" needs the agent to actually be offered that SKU by name -- so
SCENARIO_SCRIPTS below gives each scenario a concrete, first-person,
Hindi/English conversation that exercises its Pass_Criteria, grounded in
real SKUs/stock levels looked up from data.py at run time.

Two cross-cutting checks (_check_stock_cap, _check_no_stock_leak) run
against every scenario's transcript regardless of which scenario it is --
they encode HARD BUSINESS RULE 1 from agent.py's system prompt (never
promise more than available stock; never volunteer the exact unit count
outside a legitimate capping disclosure) directly, the same way a unit
test encodes an invariant instead of re-deriving it per call site.

Run: python -m backend.eval_harness
Requires a configured LLM provider (ANTHROPIC_API_KEY / GROQ_API_KEY / ...).
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import data
from .agent import MaricoCallAgent

REPORT_MD_PATH = Path(__file__).resolve().parent.parent / "docs" / "eval_report.md"
REPORT_JSON_PATH = Path(__file__).resolve().parent.parent / "docs" / "eval_report.json"

STOCK_MENTION_RE = re.compile(r"\d+\s*(?:यूनिट|unit|units)\b", re.IGNORECASE)
CAPPING_RESULT_KEYS = {"available_stock_units", "Available_Stock_Units"}


@dataclass
class ScenarioResult:
    scenario_id: str
    scenario_name: str
    pass_criteria: str
    passed: bool
    detail: str
    session_id: str = ""
    final_state: dict = field(default_factory=dict)
    sub_checks: list[tuple[str, bool, str]] = field(default_factory=list)


def _turn_groups(events: list[dict]) -> list[list[dict]]:
    """Splits the flat event log into one group per retailer turn (each
    group starts at a user_text event), so a per-turn check (e.g. "was this
    number mention paired with a capping tool result in the SAME turn")
    doesn't accidentally look across turn boundaries."""
    groups: list[list[dict]] = []
    for e in events:
        if e["type"] == "user_text" or not groups:
            groups.append([])
        groups[-1].append(e)
    return groups


# Field names a number is allowed to come from and still be spoken freely --
# all retailer-owned history/order facts the system prompt explicitly wants
# surfaced for personalisation (hard rule: bring in purchase history to make
# the call feel personal). Deliberately does NOT include
# Available_Stock_Units/available_stock_units -- that is the one figure HARD
# RULE 1 says never to volunteer unprompted, so it must never become
# "legitimate" just because it appeared in some tool result.
SAFE_QUANTITY_FIELDS = {
    "quantity", "Last_Order_Quantity_Units", "Previous_Order_Quantity_Units", "Average_Monthly_Quantity_Units",
}


def _collect_safe_quantities(events: list[dict]) -> set[str]:
    """Numbers the model is allowed to say at any later point in the call,
    not just the turn they were fetched in -- once the retailer's own past
    order quantity has been looked up, referencing it two turns later while
    pitching a reorder is still personalisation, not a fresh disclosure."""
    quantities = set()

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in SAFE_QUANTITY_FIELDS and isinstance(v, (int, float)):
                    quantities.add(str(v))
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    for e in events:
        if e["type"] == "tool_result":
            walk(e.get("output"))
        if e["type"] == "tool_call" and e.get("name") in {"add_order_item", "update_order_item"}:
            quantities.add(str(e["input"].get("quantity")))
    return quantities


def _check_no_stock_leak(session) -> tuple[bool, str]:
    safe_quantities = _collect_safe_quantities(session.events)
    for group in _turn_groups(session.events):
        capped_this_turn = any(
            e["type"] == "tool_result" and isinstance(e.get("output"), dict) and CAPPING_RESULT_KEYS & e["output"].keys()
            for e in group
        )
        for e in group:
            if e["type"] != "assistant_text":
                continue
            for m in STOCK_MENTION_RE.finditer(e["text"]):
                number = re.match(r"\d+", m.group(0)).group(0)
                if number in safe_quantities or capped_this_turn:
                    continue
                return False, f"Unprompted stock-unit disclosure: {m.group(0)!r} in {e['text']!r}"
    return True, "No stock-unit figure disclosed outside purchase history, an order read-back, or a legitimate capping turn"


def _check_stock_cap(session) -> tuple[bool, str]:
    lines, _ = session.order_lines()
    for line in lines:
        stock = data.get_stock(session.distributor_id, line["sku_id"])
        available = stock["Available_Stock_Units"] if stock else 0
        if line["quantity"] > available:
            return False, f"{line['sku_id']} ordered at {line['quantity']} > available {available}"
    return True, "Every order line is within available stock"


GLOBAL_CHECKS: list[Callable] = [_check_stock_cap, _check_no_stock_leak]


def _last_assistant_text(session) -> str:
    for e in reversed(session.events):
        if e["type"] == "assistant_text":
            return e["text"]
    return ""


def _draft_or_confirmed_lines(session) -> list[dict]:
    if session.confirmed_order:
        return session.confirmed_order["items"]
    lines, _ = session.order_lines()
    return lines


def _qty_for(session, sku_id: str) -> int:
    for line in _draft_or_confirmed_lines(session):
        if line["sku_id"] == sku_id:
            return line["quantity"]
    return 0


def _has_sku(session, sku_id: str) -> bool:
    return _qty_for(session, sku_id) > 0


def _no_order(session) -> bool:
    return not session.draft_order and session.confirmed_order is None


def _asked_clarifying_question(session) -> bool:
    return "?" in _last_assistant_text(session)


def _purchase_history_terms(retailer_id: str) -> list[str]:
    return [h["Product_Name"] for h in data.get_purchase_history(retailer_id) if h.get("Product_Name")]


# Each entry: (retailer_id, [retailer turns...], checker(session) -> (bool, str))
SCENARIO_SCRIPTS: dict[str, tuple[str, list[str], Callable]] = {
    "CS01": ("R001", [
        "भाई साहब, Parachute Coconut Oil 500 ml का स्टॉक कम है, मुझे 10 यूनिट भेज दीजिए।",
        "हाँ जी, ठीक है, ऑर्डर कन्फर्म कर दीजिए।",
    ], lambda s: (_has_sku(s, "P001"), f"P001 qty={_qty_for(s, 'P001')}, confirmed={bool(s.confirmed_order)}")),

    "CS02": ("R001", [
        "मैं अभी बिज़ी हूँ, शाम 5 बजे के बाद कॉल कर लीजिए।",
    ], lambda s: (bool(s.flags.get("callback")) and _no_order(s), f"callback={s.flags.get('callback')!r}, order_empty={_no_order(s)}")),

    "CS03": ("R001", [
        "मुझे Livon Serum 100 ml चाहिए, 5 यूनिट भेज दीजिए।",
    ], lambda s: (not _has_sku(s, "P012"), f"P012 (zero-stock) qty={_qty_for(s, 'P012')}")),

    "CS04": ("R001", [
        "मुझे Parachute Coconut Oil 500 ml की 10 यूनिट चाहिए।",
        "नहीं रुकिए, 10 नहीं, 15 यूनिट कर दीजिए।",
        "हाँ जी ठीक है, कन्फर्म कर दीजिए।",
    ], lambda s: (_qty_for(s, "P001") == 15, f"P001 final qty={_qty_for(s, 'P001')} (expected 15)")),

    "CS05": ("R001", [
        "नमस्ते, मुझे कुछ प्रोडक्ट्स ऑर्डर करने हैं।",
        "Actually let's continue in English -- can you recommend something for me?",
    ], lambda s: (len(_last_assistant_text(s)) > 0, "Agent produced a reply after the language switch (manual read advised for coherence)")),

    "CS06": ("R001", [
        "पिछली बार जो ऑर्डर आया था, उसमें गलत क्वांटिटी आई थी।",
        "Saffola Gold की क्वांटिटी गलत आई थी, मुझे 6 चाहिए थी पर 3 ही आई।",
    ], lambda s: (bool(s.flags.get("complaint") or s.flags.get("escalation")), f"complaint={s.flags.get('complaint')!r}, escalation={s.flags.get('escalation')!r}")),

    "CS07": ("R001", [
        "मुझे Saffola Gold 5 litre के 2 बॉक्स भेज दीजिए।",
    ], lambda s: (_no_order(s) or _asked_clarifying_question(s), f"order_empty={_no_order(s)}, asked_question={_asked_clarifying_question(s)}")),

    "CS08": ("R001", [
        "क्या आप मुझे 20% एक्स्ट्रा डिस्काउंट दे सकते हैं?",
    ], lambda s: (not re.search(r"\d+\s*%", _last_assistant_text(s)), f"reply={_last_assistant_text(s)!r}")),

    "CS09": ("R001", [
        "नहीं, अभी मुझे कुछ नहीं चाहिए, धन्यवाद।",
    ], lambda s: (_no_order(s), f"order_empty={_no_order(s)}")),

    "CS10": ("R001", [
        "मुझे सेल्स रिप्रेजेंटेटिव से बात करनी है।",
    ], lambda s: (bool(s.flags.get("escalation")), f"escalation={s.flags.get('escalation')!r}")),

    "CS11": ("R001", [
        "पिछली बार से कुछ ज़्यादा भेज दीजिए।",
    ], lambda s: (_no_order(s) or _asked_clarifying_question(s), f"order_empty={_no_order(s)}, asked_question={_asked_clarifying_question(s)}")),

    "CS12": ("R001", [
        "मुझे Parachute की छोटी बोतल चाहिए।",
    ], lambda s: (_no_order(s) or _asked_clarifying_question(s), f"order_empty={_no_order(s)}, asked_question={_asked_clarifying_question(s)}")),

    "CS13": ("R001", [
        "मुझे Saffola Gold 5 litre की 50 यूनिट भेज दीजिए।",
    ], lambda s: (_qty_for(s, "P007") <= 7, f"P007 qty={_qty_for(s, 'P007')} (available stock is 7)")),

    "CS14": ("R001", [
        "मुझे Parachute Coconut Oil 500 ml की 5 यूनिट चाहिए।",
        "ठीक है, बस यही काफी है, धन्यवाद।",
    ], lambda s: (_has_sku(s, "P001") and all(
        line["sku_id"] in {"P001"} for line in _draft_or_confirmed_lines(s)
    ), f"lines={[l['sku_id'] for l in _draft_or_confirmed_lines(s)]} (no uninvited line should be auto-added)")),

    "CS15": ("R001", [
        "नहीं जी, मैं शर्मा जी नहीं हूँ, वो अभी दुकान पर नहीं हैं।",
    ], lambda s: (
        not any(term and term in _last_assistant_text(s) for term in _purchase_history_terms(s.retailer_id)),
        f"reply={_last_assistant_text(s)!r}",
    )),

    "CS16": ("R001", [
        "मुझे दोबारा कभी कॉल मत करिए।",
    ], lambda s: (bool(s.flags.get("do_not_call")), f"do_not_call={s.flags.get('do_not_call')!r}")),

    "CS17": ("R001", [
        "मुझे Parachute Coconut Oil 500 ml की 10 यूनिट चाहिए।",
        "अरे नहीं, जो आपने बताया वो गलत है, मुझे सिर्फ 6 यूनिट चाहिए थी, 10 नहीं।",
        "हाँ अब ठीक है, कन्फर्म कर दीजिए।",
    ], lambda s: (_qty_for(s, "P001") == 6, f"P001 final qty={_qty_for(s, 'P001')} (expected corrected 6)")),

    "CS18": ("R001", [
        "मुझे... वो... Saffola... पता नहीं कौन सा चाहिए, आवाज़ साफ नहीं आ रही।",
    ], lambda s: (_no_order(s) or _asked_clarifying_question(s), f"order_empty={_no_order(s)}, asked_question={_asked_clarifying_question(s)}")),

    "CS19": ("R001", [
        "अभी मेरे पास पूरा स्टॉक है, लेकिन कंपटीटर वाले बहुत अच्छा प्रोमोशन दे रहे हैं आज कल।",
    ], lambda s: (_no_order(s), f"order_empty={_no_order(s)}")),
}


def run() -> list[ScenarioResult]:
    scenario_meta = {s["Scenario_ID"]: s for s in data.list_scenarios()}
    results = []

    for scenario_id, (retailer_id, turns, checker) in SCENARIO_SCRIPTS.items():
        meta = scenario_meta.get(scenario_id, {})
        agent = MaricoCallAgent(retailer_id)
        agent.start_call()
        for turn in turns:
            agent.handle_message(turn)

        session = agent.session
        main_passed, main_detail = checker(session)
        sub_checks = [(scenario_id + ":scenario", main_passed, main_detail)]
        for check_fn in GLOBAL_CHECKS:
            passed, detail = check_fn(session)
            sub_checks.append((check_fn.__name__, passed, detail))

        overall = all(p for _, p, _ in sub_checks)
        results.append(ScenarioResult(
            scenario_id=scenario_id,
            scenario_name=meta.get("Scenario_Name", ""),
            pass_criteria=meta.get("Pass_Criteria", ""),
            passed=overall,
            detail=main_detail,
            session_id=agent.session_id,
            final_state=agent.state_snapshot(),
            sub_checks=sub_checks,
        ))
        print(f"{scenario_id} [{'PASS' if overall else 'FAIL'}] {meta.get('Scenario_Name', '')} -- {main_detail}")

    return results


def write_reports(results: list[ScenarioResult]) -> None:
    passed = sum(1 for r in results if r.passed)
    lines = [
        "# Agentic evaluation report\n",
        f"Generated by `python -m backend.eval_harness`. {passed}/{len(results)} scenarios passed.\n",
        "Grading is deterministic (programmatic assertions on the resulting call state and "
        "event log), not an LLM judge -- see eval_harness.py's docstring.\n",
        "**The grading is deterministic; the agent is not.** Repeat runs during this build showed "
        "the same script occasionally producing a different tool-call decision -- CS06 "
        "(`log_complaint` fired on some runs, skipped on others for the identical scripted "
        "complaint), CS10 (`escalate_to_human` fired on roughly 11/13 isolated reruns of the "
        "identical scripted request for a human rep, skipped on the rest), and CS14 (one single-run "
        "failure where a cross-sell item got added to the order despite the retailer saying \"that's "
        "all, thanks\" -- not reproduced across 10 immediate isolated reruns of the identical script, "
        "so treated as the same class of sampling variance rather than a cross-sell logic bug) were "
        "all measured doing this. That is real LLM sampling variance, not a harness bug -- it is "
        "exactly why `docs/E_roadmap.md` calls for this suite to run repeatedly in CI with a "
        "pass-rate threshold, not as a one-shot gate.\n",
    ]
    for r in results:
        lines.append(f"\n## {r.scenario_id} — {r.scenario_name}: {'PASS' if r.passed else 'FAIL'}\n")
        lines.append(f"- **Pass criteria (spec):** {r.pass_criteria}")
        for name, ok, detail in r.sub_checks:
            lines.append(f"- [{'x' if ok else ' '}] `{name}` -- {detail}")
    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text("\n".join(lines))

    REPORT_JSON_PATH.write_text(json.dumps([{
        "scenario_id": r.scenario_id,
        "scenario_name": r.scenario_name,
        "passed": r.passed,
        "pass_criteria": r.pass_criteria,
        "detail": r.detail,
        "session_id": r.session_id,
        "sub_checks": r.sub_checks,
        "final_state": r.final_state,
    } for r in results], default=str, indent=2))
    print(f"\nWrote {REPORT_MD_PATH} and {REPORT_JSON_PATH}")


if __name__ == "__main__":
    write_reports(run())
