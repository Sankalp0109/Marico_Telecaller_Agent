# How the Agent Handles the Surprise Scenarios

This answers Part E ("Live Testing and Evaluation"), Section 6 of the challenge brief — the six scenarios the agent is tested against live and without advance notice — plus the related functional requirement for exception handling (Part C functional-requirements table) and the `Do_Not_Call_Flag` compliance rule carried in `Retailer_Preferences`.

Each row below is not just a conversational design intent. It is backed by a specific enforcement point in the code (so it can't be talked around by a persuasive retailer or an off turn from the model) and a scripted, repeatable test that runs the real agent — real LLM, real tool dispatch — through the exact scenario. Run them yourself with:

```
python -m backend.condition_tests
```

Full pass/fail detail and the agent's actual output is in [docs/condition_tests_report.md](condition_tests_report.md) — run three times across two models (gpt-oss-120b twice, Sarvam-105b once) specifically to check repeatability, not just a single pass.

## 1. Retailer switches from Hindi to English — Multilingual adaptability

- **Mechanism:** Sarvam's speech-to-text auto-detects the spoken language on every utterance, with no pre-set candidate-language list — so a switch is picked up on the very next turn, not after a fixed delay. The system prompt instructs the agent to continue in whichever language the retailer just used, not the one the call opened in.
- **Test:** `T01_language_switch` — PASS. After the switch, the agent's reply is in English and continues the same recommendation thread rather than restarting the conversation.

## 2. Retailer asks for an out-of-stock product — Inventory integration

- **Mechanism:** Stock is checked live against `Available_Stock_Units` at the retailer's mapped distributor before any SKU is recommended, and again before it can be booked. A zero-stock SKU is filtered out of recommendations entirely, and a direct request for one is rejected by `add_order_item` with the real stock figure, so the agent can offer a genuine alternative instead of silently failing.
- **Test:** `T02_out_of_stock` — PASS. Requested a confirmed zero-stock SKU (Livon Serum, P012, at distributor D001); it was never added to the order.

## 3. Retailer complains about an incorrect previous order — Contextual reasoning

- **Mechanism:** `log_complaint` records the complaint immediately, tied to the retailer. The agent is instructed to acknowledge it and either resolve it on the call or escalate via `escalate_to_human` — never argue, dismiss, or invent a fix. The complaint stays logged even when the call also escalates.
- **Test:** `T03_incorrect_previous_order` — PASS. Complaint captured verbatim; order flow for the rest of the call stayed clean.

## 4. Retailer changes an order quantity midway — Order-state management

- **Mechanism:** Order lines live in one mutable draft per call (`CallSession.order_lines`). A quantity change is applied via `update_order_item` against the existing line, not by adding a second, conflicting line — so the read-back before confirmation always reflects the latest stated quantity, never the first one mentioned.
- **Test:** `T04_quantity_change_midway` — PASS. Retailer asked for 10 units, then changed it to 20; the final confirmed quantity was 20.

## 5. Retailer asks for "10 boxes" instead of "10 pieces" — Unit and quantity understanding

- **Mechanism:** Every SKU carries its own `Pack_Size` and `Selling_Unit` in `Product_Master`; the agent is instructed to resolve colloquial quantity language against the product's actual selling unit. Whatever it concludes the retailer meant, the stock cap still applies unconditionally — so an ambiguous unit can never result in silently booking more than what's genuinely in stock.
- **Test:** `T05_boxes_vs_pieces` — PASS. Retailer asked for "10 boxes" of a SKU with only 6 real units in stock; the booked quantity never exceeded 6, regardless of how "boxes" was interpreted.

## 6. Retailer refuses an order but agrees to a callback — Conversational intelligence

- **Mechanism:** `schedule_callback` is a distinct tool from `confirm_order`. The agent is instructed to accept a "no" gracefully, never re-pitch in the same call, and capture the callback window and reason as structured data rather than leaving it as a vague line in the transcript.
- **Test:** `T06_refuse_but_callback` — PASS. Order stayed empty; callback captured with the retailer's actual stated window ("tomorrow morning") and reason.

## Beyond the brief's list: retailer says they don't want to be called again — compliance, not just courtesy

The brief's `Retailer_Preferences.Do_Not_Call_Flag` and Part C's "when to escalate" both point at this case, so it's treated as a seventh scripted condition even though it isn't one of the six surprise scenarios:

- **Mechanism:** A live "stop calling me" request calls `set_do_not_call`, which writes straight to the retailer's row in the database — not only to that call's event log. That means it is enforced on every future call-scheduling run (`next_call_candidates`), not just remembered for the current conversation.
- **Test:** `T07_do_not_call_persisted` — PASS, with a direct database check: `Do_Not_Call_Flag` reads `Yes` afterward, and the retailer is excluded from `next_call_candidates()` immediately, not just logged as a good intention.

## Why this is a regression suite, not a one-time demo

`backend/condition_tests.py` runs all seven conditions end to end against the live agent on demand, using the same grading discipline as the broader `eval_harness.py` suite (`CS01`–`CS19`, see `docs/eval_report.md`). That means any future change to the prompt, the model, or the tool layer gets checked against all seven scenarios automatically before it ships — the agent's handling of these cases is a property of the codebase that gets verified on every change, not a one-time behaviour observed during a live demo.
