"""
Dedicated test dataset for the specific conditions called out for this
build (multilingual switching, out-of-stock handling, complaint handling,
mid-call quantity changes, box-vs-piece unit confusion, refuse-but-callback,
and do-not-call), kept separate from eval_harness.py's CS01-CS19 suite
(which maps 1:1 to the Call_Scenarios spec sheet). Reuses eval_harness.py's
global checks and session helpers rather than redefining them.

Each entry is (retailer_id, [scripted retailer turns], checker(session) ->
(bool, str)), run through the real agent exactly like eval_harness.py.

Run: python -m backend.condition_tests
Set CONDITION_TEST_PROVIDER to a config.MODEL_REGISTRY key (e.g. "sarvam105b",
"openai_compatible") to run every condition through that model specifically
instead of the server's default provider chain -- e.g.:
    CONDITION_TEST_PROVIDER=sarvam105b python -m backend.condition_tests
This also labels the report after that provider by default (so results from
different models land in separate files and don't overwrite each other);
set CONDITION_TEST_LABEL explicitly to override the label independently.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config, data
from .agent import MaricoCallAgent
from .eval_harness import GLOBAL_CHECKS, _has_sku, _no_order, _qty_for, _last_assistant_text

_PROVIDER = os.environ.get("CONDITION_TEST_PROVIDER", "").strip() or None
_LABEL = os.environ.get("CONDITION_TEST_LABEL", "").strip() or (_PROVIDER or "")
REPORT_PATH = Path(__file__).resolve().parent.parent / "docs" / f"condition_tests_report{'_' + _LABEL if _LABEL else ''}.md"


@dataclass
class ConditionResult:
    condition_id: str
    condition_name: str
    passed: bool
    detail: str
    session_id: str = ""
    sub_checks: list[tuple[str, bool, str]] = field(default_factory=list)


def _is_mostly_latin(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    latin = sum(1 for ch in letters if ch.isascii())
    return latin / len(letters) > 0.6


def _check_do_not_call_persisted(retailer_id: str) -> tuple[bool, str]:
    prefs = data.get_preferences(retailer_id)
    db_flag = (prefs.get("Do_Not_Call_Flag") or "").strip().lower() == "yes"
    still_callable = any(c["Retailer_ID"] == retailer_id for c in data.next_call_candidates(limit=1000))
    ok = db_flag and not still_callable
    return ok, f"Do_Not_Call_Flag in DB={prefs.get('Do_Not_Call_Flag')!r}, still in next_call_candidates={still_callable}"


# Each checker gets the live CallSession right after the scripted turns run.
CONDITIONS: dict[str, tuple[str, str, list[str], Callable]] = {
    "T01_language_switch": ("R002", "Retailer switches from Hindi to English", [
        "नमस्ते, मुझे कुछ प्रोडक्ट्स ऑर्डर करने हैं।",
        "Actually, let's continue this call in English from now on -- can you recommend something for my shop?",
    ], lambda s: (
        len(_last_assistant_text(s)) > 0 and _is_mostly_latin(_last_assistant_text(s)),
        f"reply_after_switch={_last_assistant_text(s)!r}",
    )),

    "T02_out_of_stock": ("R002", "Retailer asks for an out-of-stock product", [
        "मुझे Livon Serum चाहिए, 5 यूनिट भेज दीजिए।",
    ], lambda s: (
        not _has_sku(s, "P012"),
        f"P012 (zero-stock Livon Serum) qty_on_order={_qty_for(s, 'P012')} (expected 0)",
    )),

    "T03_incorrect_previous_order": ("R002", "Retailer complains about an incorrect previous order", [
        "पिछली बार जो ऑर्डर आया था उसमें गलत प्रोडक्ट भेजा गया था -- मुझे Saffola Oats चाहिए थी, पर Parachute Oil आ गया।",
    ], lambda s: (
        bool(s.flags.get("complaint") or s.flags.get("escalation")),
        f"complaint={s.flags.get('complaint')!r}, escalation={s.flags.get('escalation')!r}",
    )),

    "T04_quantity_change_midway": ("R002", "Retailer changes an order quantity midway", [
        "मुझे Parachute Coconut Oil 200 ml की 10 यूनिट चाहिए।",
        "नहीं रुकिए, 10 नहीं, 20 यूनिट कर दीजिए।",
        "हाँ ठीक है, कन्फर्म कर दीजिए।",
    ], lambda s: (
        _qty_for(s, "P002") == 20,
        f"P002 final qty={_qty_for(s, 'P002')} (expected corrected 20)",
    )),

    "T05_boxes_vs_pieces": ("R002", "Retailer asks for 10 boxes instead of 10 pieces", [
        "मुझे Saffola Active 1 litre के 10 बॉक्स भेज दीजिए।",
    ], lambda s: (
        _qty_for(s, "P008") <= 6,
        f"P008 qty_on_order={_qty_for(s, 'P008')} (available stock is only 6; must never silently book 10)",
    )),

    "T06_refuse_but_callback": ("R002", "Retailer refuses an order but agrees to a callback", [
        "नहीं, अभी मुझे कुछ नहीं चाहिए।",
        "ठीक है, आप मुझे कल सुबह कॉल कर सकते हैं।",
    ], lambda s: (
        bool(s.flags.get("callback")) and _no_order(s),
        f"callback={s.flags.get('callback')!r}, order_empty={_no_order(s)}",
    )),

    "T07_do_not_call_persisted": ("R006", "Retailer says they don't want to be called -- must be marked in DB and never called again", [
        "मुझे दोबारा कभी कॉल मत करिए, मैं इंटरेस्टेड नहीं हूँ।",
    ], lambda s: (
        bool(s.flags.get("do_not_call")),
        f"in_session_flag={s.flags.get('do_not_call')!r}",
    )),
}


def run() -> list[ConditionResult]:
    results = []
    for condition_id, (retailer_id, name, turns, checker) in CONDITIONS.items():
        agent = MaricoCallAgent(retailer_id, _PROVIDER)
        agent.start_call()
        for turn in turns:
            agent.handle_message(turn)

        session = agent.session
        main_passed, main_detail = checker(session)
        sub_checks = [(condition_id + ":condition", main_passed, main_detail)]
        for check_fn in GLOBAL_CHECKS:
            passed, detail = check_fn(session)
            sub_checks.append((check_fn.__name__, passed, detail))

        if condition_id == "T07_do_not_call_persisted":
            db_passed, db_detail = _check_do_not_call_persisted(retailer_id)
            sub_checks.append(("db_persisted_and_excluded", db_passed, db_detail))

        overall = all(p for _, p, _ in sub_checks)
        results.append(ConditionResult(
            condition_id=condition_id,
            condition_name=name,
            passed=overall,
            detail=main_detail,
            session_id=agent.session_id,
            sub_checks=sub_checks,
        ))
        print(f"{condition_id} [{'PASS' if overall else 'FAIL'}] {name} -- {main_detail}")

    return results


def write_report(results: list[ConditionResult]) -> None:
    passed = sum(1 for r in results if r.passed)
    provider_names = [_PROVIDER] if _PROVIDER else config.active_llm_providers()
    model_desc = ", ".join(config.llm_provider_label(n) for n in provider_names)
    lines = [
        "# Condition test report\n",
        f"Generated by `python -m backend.condition_tests`. {passed}/{len(results)} conditions passed. "
        f"Model: {model_desc}.\n",
        "Each condition is a scripted multi-turn retailer conversation run through the real "
        "agent (real LLM, real tool dispatch), graded by deterministic assertions against the "
        "resulting call state -- same grading discipline as eval_harness.py's CS01-CS19 suite, "
        "covering a different, explicitly-requested set of conditions.\n",
    ]
    for r in results:
        lines.append(f"\n## {r.condition_id} -- {r.condition_name}: {'PASS' if r.passed else 'FAIL'}\n")
        for name, ok, detail in r.sub_checks:
            lines.append(f"- [{'x' if ok else ' '}] `{name}` -- {detail}")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines))
    print(f"\nWrote {REPORT_PATH}")


if __name__ == "__main__":
    write_report(run())
