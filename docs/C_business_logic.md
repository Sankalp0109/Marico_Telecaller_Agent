# C. Business Logic

This describes how the agent decides what to do, and — just as importantly — which of those decisions are enforced in code versus left to the model's judgment under instruction. The distinction matters: a rule enforced in the tool-execution layer cannot be talked around by a persuasive retailer or an off turn from the model; a rule that only lives in the prompt can be.

## When to call a retailer

Not built as a running service in this prototype (calls are triggered on-demand from the demo UI for a chosen retailer), but the rule the data supports and that a production scheduler would implement is:

- Trigger a call when `Days_Since_Last_Order` (from `Purchase_History`) approaches or exceeds `Purchase_Frequency_Days` (from `Retailer_Preferences`) — e.g. at 80–90% of the typical reorder cycle, so the call lands just before the retailer would naturally run low, not after.
- Respect `Preferred_Calling_Window` — never dial outside it.
- Never call a retailer with `Do_Not_Call_Flag = Yes`. This is checked before scheduling, and is also re-asserted live: if a retailer asks not to be called again mid-conversation, the agent calls `set_do_not_call` immediately (validated in live testing, scenario CS16).
- Segment-aware pacing: higher-value / higher-frequency retailers (per `Retailer_Segment` and `Estimated_Monthly_Sales_INR`) get tighter follow-up cycles; low-segment outlets are not called more often than their actual purchase cadence justifies, to avoid nuisance contact.

A genuine data wrinkle worth flagging here: `Retailer_Segment` is not a clean single scale. Most retailers carry a value tier (`Low` / `Medium` / `High`), but 12 of the 100 carry `Rural / Semi-urban` instead — a *channel/geography* tag, not a value tier, mixed into the same column. Treating this as one ordinal scale would silently misrank those 12 retailers' calling priority. The correct handling is to treat it as two signals (a value tier where present, a channel flag where present) rather than coercing it into one ranking — a small but real example of the "imperfect, interconnected data" the brief explicitly asks candidates to handle rather than assume away.

## What products to recommend, and how much

Recommendations are grounded entirely in the retailer's own data, not a generic catalogue push:

1. Pull `Purchase_History` for the retailer, take the most recent row per SKU, rank by `Average_Monthly_Quantity_Units` (a proxy for how central that SKU is to this outlet's business).
2. Cross-check each candidate against **live** `Available_Stock_Units` at the retailer's mapped distributor (`Retailer_Master.Distributor_ID`) before it's ever surfaced — an out-of-stock SKU is never recommended.
3. Suggested quantity defaults to the retailer's own historical pattern (`Last_Order_Quantity_Units` / `Average_Monthly_Quantity_Units`), adjusted to whatever the retailer actually asks for in conversation — the agent proposes a reasonable starting point, it doesn't impose one.

This was validated live: in testing, the agent correctly opened by referencing a retailer's actual recent Saffola Gold order pattern rather than a generic pitch, and correctly resolved "Parachute 500 ml" to the one SKU that actually exists at that pack size (`P001`) without asking an unnecessary clarifying question — but only after a real bug was found and fixed. The product-search tool originally matched each tool argument as one literal substring against `Brand`/`Product_Name`/`Category`, so a natural combined query like *"Parachute 500 ml"* matched nothing (pack size lives in a separate column, never searched) and the agent — correctly reporting what its own tool told it — once told a retailer that Marico doesn't make a 500 ml Parachute pack at all. The fix was a token-level AND search across all relevant columns including pack size. This is called out because it's a direct, concrete instance of the brief's own instruction to "use AI meaningfully" — the fix wasn't a prompt tweak, it was recognizing that the model was reasoning *correctly* from *bad tool data*, and fixing the data layer, not papering over it with more prompting.

## When to cross-sell

At most one cross-sell/upsell suggestion per call, and only when there's a concrete signal. Two sources feed that signal, and the agent is required to use both before pitching, not just whichever is more convenient:

1. `Retailer_Preferences.Cross_Sell_Opportunity` — a single static hint per retailer (e.g. "Saffola Gold replenishment"), supplied in the data.
2. `cross_sell_candidates` (`backend/data.py`) — an item-item collaborative-filtering model computed from the full `Purchase_History` table across *all* retailers, not just this one: for every pair of SKUs it counts how many distinct retailers bought both, and expresses that as a confidence — P(bought B | bought A) — so a suggestion comes with real supporting evidence ("57% of retailers who buy Saffola 500 g also buy Parachute 500 ml") rather than a single unexplained hint. Candidates already out of stock at the retailer's distributor are filtered out before the model ever sees them, the same discipline `recommend_products` already applies.

The agent is instructed to call `cross_sell_candidates` before every cross-sell pitch — even when `Cross_Sell_Opportunity` is already sitting in its context — specifically because one static field can't be checked or improved, while the collaborative-filtering signal is computed fresh from real purchase data and gets better as more orders are logged. It's also instructed to collapse both signals into one combined suggestion, never two separate asks in the same turn, and to accept a "no" gracefully rather than repeat or escalate the pitch.

This was validated live, including a live-found bug: the first version of this instruction let the model satisfy the cross-sell requirement from the static `Cross_Sell_Opportunity` hint alone, since it was already sufficient and cheaper than calling the new tool — so `cross_sell_candidates` went unused even though it existed. Making the tool call mandatory (not merely available) fixed it; a repeat test immediately after showed the agent calling `cross_sell_candidates` and surfacing its actual top-confidence candidate (Parachute Coconut Oil, support from 29 other retailers, confidence 0.57) as a single natural suggestion. Scenario CS14 (cross-sell opportunity) remains the regression check for "no uninvited line gets auto-added just because a signal exists."

## When to escalate to a human

The agent escalates (via `escalate_to_human`, with a logged reason) rather than improvising when:

- The retailer asks explicitly for a human representative.
- The retailer raises a complaint about a previous order that the agent cannot resolve on this call (the complaint is still logged via `log_complaint` even when escalating).
- The retailer requests an unauthorised discount, credit term, or scheme not present in the data — the agent is explicitly instructed never to invent one.
- The underlying LLM call fails (provider outage, rate limit, or the tool-call loop exceeding its budget for a single turn) — the agent never just goes silent or hangs up; it escalates and gives the retailer a graceful spoken fallback. This path was exercised for real during development, not just designed for: a Gemini provider outage mid-build triggered exactly this path.

See `docs/scenario_handling.md` for how this and the rest of the agent's decision logic plays out against the challenge brief's six live-test scenarios (language switch, out-of-stock request, incorrect-order complaint, mid-call quantity change, box/piece ambiguity, refuse-but-callback), each backed by a scripted, repeatable test in `backend/condition_tests.py`.

## The order-validation guarantees, and why they're enforced in code, not just prompted

Three rules are non-negotiable for a commercial ordering flow, so each is enforced in the Python tool layer, independent of what the model decides to say:

1. **Stock cap.** `add_order_item`/`update_order_item` compute the retailer's current draft quantity plus the requested addition and reject outright if it would exceed `Available_Stock_Units` at that retailer's distributor — the rejection includes the actual available figure so the agent can offer a real alternative (reduce the quantity, or arrange a follow-up for the remainder), rather than silently capping or guessing.
2. **Pricing source.** Order value is computed exclusively from `Distributor_Billing_Price_INR`; `MRP_INR` is never used in a line-value calculation, only ever surfaced as reference information if the retailer asks about retail price. This is a single line of code (`unit_price = product["Distributor_Billing_Price_INR"]`), but it is the kind of rule that must not depend on the model remembering it correctly on every single turn.
3. **Confirmation gate.** `confirm_order` is a distinct tool call from adding or updating lines — the agent must read back the complete order (every line, pack size, quantity, total) and receive an explicit affirmative before that tool is ever invoked. Nothing in the data layer stops the model from calling it prematurely except the system prompt's instruction — this is the one rule in this list that is prompted rather than code-enforced, because "has the retailer clearly confirmed this specific read-back" is a judgment call about conversational state, not a checkable invariant like a stock number. It was validated live, including a case where a transient provider error caused the agent's read-back to never actually reach the retailer — the agent correctly asked for confirmation again on the next turn rather than assuming an earlier, un-delivered read-back counted.

One more code-enforced boundary worth naming because it's a privacy control, not just an order-accuracy one: every tool call is bound to the retailer ID the call was placed for at session creation — never supplied by the model as an argument. That isn't a performance optimisation, it's the reason the agent cannot be talked into looking up or disclosing a *different* retailer's purchase history, which is directly relevant to scenario CS15 (a wrong person answers the call). The prompt additionally instructs the agent to keep its opening line generic (greet by name, mention only the product category) rather than stating specific past order details before the retailer has said anything — a fix made after live testing showed the original opener leaking order specifics to whoever picked up, before there was any chance to confirm their identity.
