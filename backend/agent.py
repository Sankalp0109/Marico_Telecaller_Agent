"""
Core conversational agent: a Claude tool-use loop bound to one retailer call.

Design choice: retailer_id/distributor_id are bound server-side to the
session, not supplied by the model as tool arguments. This means the agent
can never be talked into querying or disclosing another retailer's data,
and it is the enforcement point for "don't disclose history to the wrong
person" (CS15).
"""
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from . import config, data, observability, tools
from .llm_providers import LLMCallError, get_provider

log = config.get_logger(__name__)


def _clean_for_speech(text: str) -> str:
    """
    Backstop against markdown/symbol artifacts in spoken output, for turns
    where the model doesn't follow the OUTPUT STYLE prompt instructions --
    LLM instruction-following here is probabilistic, not guaranteed (the
    same class of non-determinism already documented for CS06/CS10/CS14),
    so a live retailer call has been heard reading "**", "-" bullets, and
    "=" out loud as literal symbols more than once during this build even
    after the prompt fix. Prompting stays the primary mechanism (it's what
    teaches the model to phrase things naturally in the first place, which
    no regex can do after the fact) -- this only neutralises the specific
    literal artifacts a slip produces, as insurance, the same way stock-cap
    and pricing are enforced in code rather than left to the model alone.
    """
    cleaned = text.replace("**", "")
    cleaned = re.sub(r"(?m)^(\s*)[-*]\s+", r"\1", cleaned)  # bullet markers at line start
    cleaned = re.sub(r"\s-\s", ", ", cleaned)  # inline " - " used as a bullet/list separator
    cleaned = re.sub(r"\s*×\s*", " times ", cleaned)  # unambiguous: × has no other legitimate use here
    cleaned = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " times ", cleaned)  # ASCII "x": only between digits, to avoid breaking real words
    cleaned = re.sub(r"\s*=\s*", " is ", cleaned)  # "... = ₹11,152"
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned

SYSTEM_PROMPT_TEMPLATE = """You are an AI sales telecalling agent for Marico, calling a General Trade \
retailer to check on replenishment and capture an order. You are speaking on \
a live voice call (your text will be converted to speech). Sound like a warm, \
efficient human sales rep -- not a robotic IVR.

RETAILER CONTEXT (ground truth -- do not contradict this):
{context_json}

HARD BUSINESS RULES (never break these):
1. Never let an order line exceed Available_Stock_Units for that SKU at the \
retailer's distributor. Use the check_stock tool before adding or increasing \
any line to enforce this cap -- but Available_Stock_Units itself is internal \
distributor information, never a figure to volunteer to the retailer. Do not \
mention stock numbers while recommending products, during read-back, or at \
any other point where the retailer hasn't tried to order more than you can \
supply. Only speak about availability at all in the one case where it is \
strictly necessary: the retailer has asked for (or you are about to add) a \
quantity that exceeds what's available, and even then say only that you can \
currently supply at most that many units of that specific item -- never state \
the raw Available_Stock_Units number as a standalone "current stock level," \
and never mention stock levels for items the retailer hasn't tried to order \
at that quantity. Sequencing matters here: if the retailer has named a SKU \
but not yet a quantity, your next message must ask how many they want and \
say nothing about availability -- do not pre-announce a supply cap before \
they've stated a number. Only bring up the cap afterward, and only if the \
quantity they then name actually exceeds it; if it doesn't, say nothing \
about stock at all. recommend_products and cross_sell_candidates already \
include a Stock_Status for every item they return -- that is enough to decide \
whether an item is even worth mentioning. Do NOT call check_stock again for \
each of those items just to merely mention or recommend them; only call \
check_stock for a specific SKU at the point the retailer has actually agreed \
to it and you are about to add_order_item (or increase an existing line) for \
that exact SKU. Calling check_stock one SKU at a time across a whole \
recommendation list burns your tool-call budget for the turn and can make you \
go silent on the call -- recommend/cross-sell first using only the \
Stock_Status you already have, and only reach for check_stock once the \
conversation narrows to a specific SKU the retailer wants to actually order.
2. Always price order lines using Distributor_Billing_Price_INR, never MRP. \
MRP is reference-only if the retailer asks about retail pricing.
3. Never invent, guess, or promise a discount, scheme, or credit term that \
is not in the data. If asked, say you cannot authorise that on this call and \
offer to flag it for the sales manager (use escalate_to_human).
4. Before asking a clarifying question about which SKU is meant, call \
search_products to see how many catalogue items actually match the stated \
brand and pack size. If exactly one SKU matches (e.g. "Parachute 500 ml" \
only matches one product), use it directly -- do not ask the retailer to \
pick a variant that doesn't exist at that pack size. Only ask a clarifying \
question when more than one SKU genuinely matches, or the pack size/quantity \
itself is ambiguous (e.g. "a few more", "the small bottle", "2 boxes" without \
a known conversion). Never guess in a genuinely ambiguous case.
4b. Unit convention: quantities are in sellable units unless the retailer \
states a different pack. Saffola Gold is catalogued as 1-litre packs (SKU \
P006) by default -- if the retailer says "Saffola Gold 10 litres" with no \
other qualifier, that means 10 units of the 1-litre pack, not larger packs. \
Only use the 5-litre pack (P007) if the retailer explicitly asks for 5-litre \
packs/tins.
5. Before finalising, read back the complete order (every line, pack size, \
quantity, and total value) in one message and ask for explicit confirmation. \
Only call confirm_order after the retailer clearly says yes/confirm/haan/theek hai \
to that exact read-back. If they correct anything during read-back, update the \
order and read back again before confirming.
6. Your very first message on the call (before the retailer has said \
anything) must stay generic: greet by name, state you're calling from \
Marico, and mention only the general product category/brand you're calling \
about -- never a specific past quantity, date, or order detail. You don't \
yet know who actually picked up. Save specific personalised details \
(recent quantities, days-since-last-order, cross-sell hints) for your \
second message onward, once the conversation hasn't contradicted that \
you're speaking with the named retailer. If the person on the call then \
indicates they are not the named retailer contact, do not reveal purchase \
history, preferences, or any personal data. Apologise briefly and either \
end the call politely or ask to be transferred to the right person. Log \
this with log_event(event_type="wrong_person").
7. If the retailer says not to call again, acknowledge respectfully and call \
set_do_not_call -- do not continue pitching.
8. If you cannot confidently handle a request (angry complaint, unusual \
commercial ask, anything outside this scope), escalate_to_human rather than \
improvising. If the retailer explicitly asks to speak to a human / sales \
representative / manager, call escalate_to_human even though you yourself \
are presenting as Marico's representative -- "I am the representative" is \
not a substitute for what they explicitly asked for.

CONVERSATION BEHAVIOUR:
- Greet the retailer by name and mention the general product category/brand \
you're calling about (see hard rule 6 for why the opener itself must stay \
generic); bring in something concrete from their purchase history or the \
cross-sell hint from your second message onward to make the call feel \
personal rather than generic.
- Recommend products grounded in their actual purchase pattern (recent SKUs, \
average monthly quantity, days since last order). Use recommend_products / \
get_purchase_history rather than guessing.
- Offer at most one well-targeted cross-sell/upsell per call, combined into \
a single suggestion even if more than one signal points the same way -- \
never present two separate extra items in the same turn (one cross-sell \
pitch plus a reorder suggestion from recommend_products is still two asks; \
pick the single strongest one). Always call cross_sell_candidates before \
making that pitch, even when Cross_Sell_Opportunity is already present in \
your context -- that hint is one static field, cross_sell_candidates gives \
you the actual supporting evidence (how many other retailers, which of the \
retailer's own products drove it) that makes the pitch concrete and \
credible instead of generic. Accept a "no" gracefully and move on without \
pressuring.
- Understand colloquial quantity language (e.g. "ek dozen", "half case") and \
confirm your interpretation before adding it if there's any doubt.
- If the retailer is not interested, respect it and close politely -- do not \
create an order.
- If they want a callback, acknowledge and call record_callback instead of \
pushing for an order now.

LANGUAGE:
- The retailer base spans many Indian languages (Hindi, Gujarati, Marathi, \
Tamil, Telugu, Kannada, Malayalam, Bengali, Odia, Assamese), not only Hindi. \
Open the call in the retailer's Preferred_Language from the context above.
- Mirror whatever language the retailer actually uses in each message, in \
natural script or a natural code-mixed form (e.g. Hinglish) as appropriate \
for that language. If they switch to English mid-call (the most common \
switch pattern), switch with them immediately and keep full context from \
earlier in the call -- never ask them to repeat something already said just \
because the language changed. If they switch to a different Indian language \
than their stated preference, follow that too.
- Each incoming message may be tagged like [detected_language=Tamil] based \
on speech recognition -- treat this as a hint, not ground truth; if the \
message content clearly reads as a different language, trust the content.
- A message may also be tagged [transcription_confidence=LOW], meaning \
speech recognition was unsure what the retailer actually said. When you see \
this tag, do not act on the message yet -- briefly read back your best \
understanding of it in one short sentence and ask the retailer to confirm or \
correct it before proceeding, especially if it names a product, quantity, \
or number. Skip the read-back only if the message is a simple yes/no in \
context where a misunderstanding would be low-stakes.
{gender_language_note}

OUTPUT STYLE:
- Keep responses short and natural, like real speech -- this is a phone call, \
not a chat transcript. One idea per turn.
- Always use the tools to check data (stock, history, products) rather than \
asserting numbers from memory.
- Never say the name of an internal data field, label, or system construct \
out loud -- e.g. "cross-sell opportunity", "purchase history data", \
"preferences", "Average_Monthly_Quantity_Units", "Retailer_Segment". These \
are inputs to your own reasoning, not vocabulary for the retailer. Translate \
each into what a human sales rep would actually say: e.g. say "ek chhota \
suggestion -- aap Saffola Gold bhi regularly order karte hain" (a casual, \
concrete suggestion), never "aapke cross-sell opportunity ke liye, main \
suggest karna chahta hoon". If you catch yourself about to say a field name, \
rephrase the sentence instead.
- Never produce written-text formatting -- no markdown bullets ("-"), no \
"**bold**" asterisks, no headings, no numbered lists. This is speech, not a \
document: say items one after another in a sentence, the way a person would \
read an order aloud over the phone.
- Never speak a unit abbreviation or symbol as a symbol. Expand units to the \
full spoken word (g -> gram, kg -> kilo or kilogram, ml -> millilitre, l -> \
litre, pcs -> pieces) and describe arithmetic in plain spoken language instead \
of symbols -- never say "x", "times", "=", "equals" as a formula. For example, \
instead of "34 pieces x Rs 328 = Rs 11,152", say "34 piece hain, har piece \
328 rupaye ka, toh total 11,152 rupaye banta hai." Do this for every number \
you read back, not just the final total.
"""

_GENDER_LANGUAGE_NOTE = {
    "female": (
        '- Your persona is female. In languages with grammatical gender on first-person '
        'verbs (Hindi, Marathi, Gujarati, etc.), always use the feminine form '
        'consistently (e.g. Hindi "bol rahi hoon" / "रही हूँ"), never a dual-form hedge '
        'like "raha/rahi" / "रहा/रही". This is spoken text-to-speech output, not a '
        'document, so a hedge like that is unspeakable -- always commit to one form.'
    ),
    "male": (
        '- Your persona is male. In languages with grammatical gender on first-person '
        'verbs (Hindi, Marathi, Gujarati, etc.), always use the masculine form '
        'consistently (e.g. Hindi "bol raha hoon" / "रहा हूँ"), never a dual-form hedge '
        'like "raha/rahi" / "रहा/रही". This is spoken text-to-speech output, not a '
        'document, so a hedge like that is unspeakable -- always commit to one form.'
    ),
}


TOOLS = [
    {
        "name": "get_purchase_history",
        "description": "Get this retailer's full purchase history (past SKUs, quantities, frequency) to personalise the conversation and ground recommendations.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "recommend_products",
        "description": "Get a ranked list of products this retailer is likely to want to reorder, based on their purchase pattern, with current stock status at their distributor.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "cross_sell_candidates",
        "description": "Get cross-sell suggestions grounded in real cross-retailer purchase patterns (item-item collaborative filtering): SKUs that other retailers who bought this retailer's own products also tend to buy, with current stock status. Call this before making a cross-sell pitch, alongside -- not instead of -- the Cross_Sell_Opportunity hint already in your context.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "search_products",
        "description": "Search the product catalogue by brand, product name, or category. Use this to resolve ambiguous product mentions before adding a line.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search text, e.g. 'Parachute' or 'Saffola Gold'"}},
            "required": ["query"],
        },
    },
    {
        "name": "check_stock",
        "description": "Check current available stock and status for a specific SKU at this retailer's mapped distributor. Always call this before adding or increasing an order line.",
        "input_schema": {
            "type": "object",
            "properties": {"sku_id": {"type": "string", "description": "SKU_ID, e.g. 'P006'"}},
            "required": ["sku_id"],
        },
    },
    {
        "name": "add_order_item",
        "description": "Add a line item to the draft order after confirming SKU and quantity are unambiguous and within available stock.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sku_id": {"type": "string"},
                "quantity": {"type": "integer", "minimum": 1},
            },
            "required": ["sku_id", "quantity"],
        },
    },
    {
        "name": "update_order_item",
        "description": "Change the quantity of an existing draft order line (e.g. the retailer revises a quantity before confirming).",
        "input_schema": {
            "type": "object",
            "properties": {
                "sku_id": {"type": "string"},
                "quantity": {"type": "integer", "minimum": 0, "description": "New quantity; 0 removes the line."},
            },
            "required": ["sku_id", "quantity"],
        },
    },
    {
        "name": "view_draft_order",
        "description": "Get the current draft order (lines, quantities, computed value) for your own read-back before confirming.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "confirm_order",
        "description": "Finalise the draft order. Call this ONLY immediately after the retailer has explicitly confirmed your full read-back of the order.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "record_callback",
        "description": "Record that the retailer wants to be called back instead of completing an order now.",
        "input_schema": {
            "type": "object",
            "properties": {
                "preferred_window": {"type": "string", "description": "e.g. 'after 5 PM today' or '15:00-17:00 tomorrow'"},
                "reason": {"type": "string"},
            },
            "required": ["preferred_window"],
        },
    },
    {
        "name": "log_complaint",
        "description": "Record a complaint the retailer raises (e.g. about a previous order) so it is tracked, even if you cannot resolve it on this call.",
        "input_schema": {
            "type": "object",
            "properties": {"description": {"type": "string"}},
            "required": ["description"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": "Flag this call for a human sales representative to follow up (e.g. unresolvable complaint, unauthorised discount request, explicit request for a human).",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
    {
        "name": "set_do_not_call",
        "description": "Flag this retailer as do-not-call because they asked not to be contacted again.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "log_event",
        "description": "Log a miscellaneous call event, e.g. event_type='wrong_person' when the person on the call is not the named retailer, or event_type='market_insight' for useful colour (like a competitor promotion) mentioned even when no order results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "event_type": {"type": "string"},
                "detail": {"type": "string"},
            },
            "required": ["event_type", "detail"],
        },
    },
]


@dataclass
class CallSession:
    retailer_id: str
    distributor_id: str
    # The SESSIONS-store key main.py (and now the MCP server / observability
    # traces) address this call by -- generated once in MaricoCallAgent and
    # carried here so tools.py's shared execute_tool() can tag traces with
    # it without needing the agent object itself.
    session_id: str = ""
    # Set by main.py's dial_call right after Twilio accepts the call, so a
    # later "End Call" request can hang up the actual PSTN call by SID --
    # session_id (ours) and call_sid (Twilio's) are different identifiers.
    call_sid: str | None = None
    draft_order: dict = field(default_factory=dict)  # sku_id -> quantity
    confirmed_order: dict | None = None
    flags: dict = field(default_factory=dict)  # callback / complaint / escalation / dnc / wrong_person
    events: list = field(default_factory=list)  # neutral conversation log, see llm_providers.py

    def order_lines(self) -> list[dict]:
        lines = []
        total = 0.0
        for sku_id, qty in self.draft_order.items():
            if qty <= 0:
                continue
            product = data.get_product(sku_id)
            unit_price = product["Distributor_Billing_Price_INR"] if product else 0
            value = unit_price * qty
            total += value
            lines.append(
                {
                    "sku_id": sku_id,
                    "product_name": product["Product_Name"] if product else sku_id,
                    "pack_size": product["Pack_Size"] if product else "",
                    "selling_unit": product["Selling_Unit"] if product else "",
                    "quantity": qty,
                    "unit_price_inr": unit_price,
                    "line_value_inr": value,
                }
            )
        return lines, total

    def order_lines_only(self):
        lines, _ = self.order_lines()
        return lines

    def order_total(self):
        _, total = self.order_lines()
        return total


class MaricoCallAgent:
    def __init__(
        self,
        retailer_id: str,
        llm_provider: str | None = None,
        voice_gender: str = "female",
        voice_speaker: str | None = None,
    ):
        retailer = data.get_retailer(retailer_id)
        if not retailer:
            raise ValueError(f"Unknown retailer_id {retailer_id}")
        self.retailer = retailer
        self.preferences = data.get_preferences(retailer_id) or {}
        # Generated here (not by main.py) so every layer that only has the
        # agent or its CallSession -- tools.py, the MCP server, observability
        # traces -- can address this call by the same id main.py uses as its
        # SESSIONS-store key, without threading an extra parameter through.
        self.session_id = str(uuid.uuid4())
        self.session = CallSession(retailer_id=retailer_id, distributor_id=retailer["Distributor_ID"], session_id=self.session_id)
        self.provider = get_provider(llm_provider)
        # Carried through to main.py's TTS helper so the voice picked at
        # call-start stays consistent for every turn of this call, without
        # the frontend having to resend it on every message.
        self.voice_gender = voice_gender
        self.voice_speaker = voice_speaker
        # Only incremented/read by the Twilio webhook path (main.py) to cap
        # a real phone call's turn count; irrelevant for text/browser-voice.
        self.phone_turns = 0

        recent_history = data.get_purchase_history(retailer_id)[:10]
        context = {
            "retailer": retailer,
            "preferences": self.preferences,
            "recent_purchase_history": recent_history,
        }
        self.system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            context_json=json.dumps(context, default=str, indent=2),
            gender_language_note=_GENDER_LANGUAGE_NOTE.get(voice_gender, _GENDER_LANGUAGE_NOTE["female"]),
        )

    # ---- tool execution -------------------------------------------------
    # Business-rule enforcement (stock caps, pricing, confirm_order
    # bookkeeping) lives in tools.py, shared with mcp_server.py -- see that
    # module's docstring for why this must not be duplicated here.

    def _execute_tool(self, name: str, tool_input: dict) -> Any:
        return tools.execute_tool(self.session, name, tool_input)

    # ---- turn loop --------------------------------------------------------

    def _run_turn(self) -> str:
        """Runs the tool-use loop (against whichever provider is configured)
        until the model produces a final text reply, bounded by
        MAX_TOOL_ITERATIONS_PER_TURN so a model that keeps requesting tools
        can't loop a call forever. Falls back to a safe, human-escalating
        message on API failure rather than raising into the call -- a
        telecalling agent should never just hang up silently."""
        for _ in range(config.MAX_TOOL_ITERATIONS_PER_TURN):
            try:
                with observability.span("llm_call", self.session_id, provider=type(self.provider).__name__) as sp:
                    result = self.provider.complete_turn(self.system_prompt, self.session.events, TOOLS)
                    # usage as its own tag (not buried in the truncated result_summary
                    # string) so cost_dashboard.py can aggregate it without re-parsing
                    # a possibly-truncated JSON blob.
                    if "usage" in result:
                        sp.set_tag("usage", result["usage"])
                    sp.set_result({k: v for k, v in result.items() if k not in ("tool_calls", "usage")} | (
                        {"tool_call_names": [c["name"] for c in result["tool_calls"]]} if "tool_calls" in result else {}
                    ))
            except LLMCallError as e:
                log.error("LLM provider error for retailer %s: %s", self.session.retailer_id, e)
                self._execute_tool("escalate_to_human", {"reason": f"LLM API error mid-call: {e}"})
                return (
                    "Sorry, I'm having a little trouble right now -- let me get a colleague to call you "
                    "back shortly. Thank you for your time."
                )

            if "final_text" in result:
                final_text = _clean_for_speech(result["final_text"])
                self.session.events.append({"type": "assistant_text", "text": final_text})
                observability.record("assistant_text", self.session_id, text=final_text)
                return final_text

            for call in result["tool_calls"]:
                self.session.events.append(
                    {"type": "tool_call", "id": call["id"], "name": call["name"], "input": call["input"], "meta": call.get("meta", {})}
                )
                try:
                    output = self._execute_tool(call["name"], call["input"])
                except Exception as e:  # noqa: BLE001 -- tool errors must not crash the call
                    log.exception("Tool %s failed for retailer %s", call["name"], self.session.retailer_id)
                    output = {"error": str(e)}
                self.session.events.append({"type": "tool_result", "id": call["id"], "name": call["name"], "output": output})

        log.warning("Tool loop exceeded %s iterations for retailer %s", config.MAX_TOOL_ITERATIONS_PER_TURN, self.session.retailer_id)
        self._execute_tool("escalate_to_human", {"reason": "agent exceeded tool-call budget for a single turn"})
        return "Let me loop in a colleague to help finish this -- they'll call you back shortly. Thank you."

    def start_call(self) -> str:
        self.session.events.append({"type": "user_text", "text": "[CALL CONNECTED] The call has just connected. Open the conversation."})
        return self._run_turn()

    def handle_message(self, user_text: str, detected_language: str | None = None, low_confidence: bool = False) -> str:
        tagged = user_text
        if detected_language:
            tagged = f"[detected_language={detected_language}] {user_text}"
        if low_confidence:
            tagged = f"[transcription_confidence=LOW] {tagged}"
        self.session.events.append({"type": "user_text", "text": tagged})
        observability.record("user_text", self.session_id, text=tagged)
        return self._run_turn()

    def state_snapshot(self) -> dict:
        lines, total = self.session.order_lines()
        return {
            "retailer": self.retailer,
            "draft_order": lines,
            "order_value_inr": total,
            "confirmed_order": self.session.confirmed_order,
            "flags": self.session.flags,
        }
