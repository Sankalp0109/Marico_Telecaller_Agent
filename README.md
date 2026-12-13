# Marico AI-Powered General Trade Tele-calling — Prototype

**Live demo:** https://marico-telecaller-agent.onrender.com/

A working voice/text AI agent that calls a retailer, reorders against their purchase history, enforces stock/pricing rules in code (not just prompt), and exposes its own tools over MCP for human-in-the-loop governance.

## Folder structure

```
assignment/   The original challenge brief, as supplied.
backend/      FastAPI app: conversation agent, tool-dispatch/business rules,
              speech + LLM provider abstractions, MCP server, observability,
              eval harness, cost dashboard. Run with `uvicorn backend.main:app`.
frontend/     Static browser demo (mic capture, model/voice pickers) served
              by the same FastAPI process.
data/         Marico_Synthetic_Data.xlsx (supplied source data) and the
              marico.db SQLite database built from it by backend/db_init.py.
docs/         The deliverables: architecture, business logic, business impact,
              roadmap, plus the eval/cost/MCP-demo reports this build produced.
tests/        Direct tests of the tool-dispatch business logic (no API key needed).
logs/         Structured observability events (logs/events.jsonl), written at runtime.
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in at least one LLM provider's key
python -m backend.db_init          # builds data/marico.db from the supplied workbook (one-time)
uvicorn backend.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/` for the browser demo. `GROQ`-via-`OPENAI_API_KEY` / `GEMINI_API_KEY` / `SARVAM_API_KEY` (also unlocks the `sarvam-105b` model) — any one configured LLM provider is enough for text mode; voice mode additionally needs `SARVAM_API_KEY` for speech; real outbound calling additionally needs Twilio + a public URL (ngrok for local dev). See `.env.example` for every variable and why each default was chosen.

**Real Phone Call tab:** live in the public deploy, with the one real constraint stated directly in the panel. This build's Twilio account is a trial account, which can only dial phone numbers verified under Twilio's own Verified Caller IDs — it can't place a call to an arbitrary number. The tab (and `backend/telephony.py`'s real outbound-calling path) is fully working and has been proven live end-to-end against a Twilio-verified number; dialing any other number fails with Twilio's own trial-account error, surfaced directly in the UI.

## Tabs / UI walkthrough

**Browser Demo** — pick a retailer, LLM, voice gender/speaker, and start a simulated call. The conversation is hands-free once started: the agent's reply plays as audio, and the mic opens on its own right after — there's no push-to-talk button, just a status pill (`🎙️ Mic` / `👂 Listening for your reply...` / `🔴 Listening...` while you're mid-sentence / `⏳ Processing...` / `🤔 Thinking...` while the LLM reply is being generated) that reflects what's happening automatically. Turn-taking itself runs on Silero VAD (voice activity detection, client-side via `@ricky0123/vad-web`) rather than a fixed volume threshold, so it tells real speech from background noise instead of just measuring loudness. The example below also shows mid-call Hindi/English code-switching (retailer replies in English, agent follows and confirms the SKU — "Saffola Gold cooking oil").

![Browser Demo — live call with automatic turn-taking](docs/screenshots/browser-demo.png)

**Smart Dialer** — same call flow as Browser Demo, except the retailer is picked for you: cards are ranked by the "when to call" recommender (how overdue each retailer is against their typical reorder cycle, see [docs/C_business_logic.md](docs/C_business_logic.md)), most urgent first. The mic/turn-taking behavior is identical to Browser Demo (shared `createChatWidget` in `frontend/app.js`).

![Smart Dialer — recommender-ranked call queue](docs/screenshots/smart-dialer.png)

**Traders** — every retailer in the supplied dataset, with live call/order counts, plus a detail panel per retailer: purchase history, what the recommendation engine would suggest for this call (with the "why" — last-ordered date, monthly average), cross-sell opportunities (with the "why" — co-purchase rate across other retailers), and the real confirmed-order sales history.

![Traders — retailer detail with recommendations and cross-sell](docs/screenshots/traders.png)

**Cost Dashboard** — real measured per-call cost (LLM + speech + telephony, averaged from actual sessions, not estimated), total spend so far, and a cost projection at any calls/day figure you enter (defaults to the brief's 5,00,000/day target). Per-trader cost breakdown and a live-sessions table underneath.

![Cost Dashboard — measured cost per call and scale projection](docs/screenshots/cost-dashboard.png)

**Call Outcomes** — aggregate call success rate, order conversion rate, and a full outcome breakdown (no order/not interested, do-not-call recorded, callback scheduled, order confirmed, complaint logged, escalated to human), plus per-session drill-down with the actual chat transcript.

![Call Outcomes — aggregate outcomes and per-session transcripts](docs/screenshots/call-outcomes.png)

## Verifying it

```bash
python -m tests.test_logic       # business-rule unit tests, no API key required
python -m backend.eval_harness   # runs all 19 scenarios against the real agent, deterministic grading
python -m backend.cost_dashboard # real measured token cost from the eval run -> docs/cost_report.md
```

## The deliverables

| Ask | Where |
|---|---|
| (A) Working prototype | This repo — browser demo + real outbound calling (`backend/telephony.py`) + MCP server (`backend/mcp_server.py`) |
| (B) Architecture + scaling roadmap | [docs/B_architecture.md](docs/B_architecture.md) |
| (C) Business logic | [docs/C_business_logic.md](docs/C_business_logic.md) |
| (D) Business impact assessment | [docs/D_business_impact.md](docs/D_business_impact.md) |
| (E) Future roadmap | [docs/E_roadmap.md](docs/E_roadmap.md) |

Supporting evidence the above docs cite directly: [docs/eval_report.md](docs/eval_report.md) (agentic evaluation run), [docs/cost_report.md](docs/cost_report.md) / `docs/cost_dashboard.html` (measured cost per call), [docs/mcp_demo.md](docs/mcp_demo.md) (human-in-the-loop guardrail walkthrough), [docs/scenario_run_log.md](docs/scenario_run_log.md) (earlier single-turn scenario smoke test).

## Presentation decks

- [Scaling to 5 Lakh Retailers](https://claude.ai/artifact/6BUgoGN8NsZTD6hid2p4At) — the architecture/scaling story: elastic calling capacity, model tiering, unit economics, language coverage, and the regression-gate safety net.
- [Solution Presentation: Architecture, Business Logic & Impact](https://claude.ai/artifact/KWdpZKs91ZBMhF6VaiVTPS) — the full solution walkthrough: system architecture, business logic, tech stack, key integrations, and business impact / live-testing evaluation.
