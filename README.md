# Marico AI-Powered General Trade Tele-calling — Prototype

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

Open `http://127.0.0.1:8000/` for the browser demo. `ANTHROPIC_API_KEY` / `GROQ`-via-`OPENAI_API_KEY` / `GEMINI_API_KEY` — any one configured LLM provider is enough for text mode; voice mode additionally needs a speech provider key (Sarvam or Azure); real outbound calling additionally needs Twilio + a public URL (ngrok for local dev). See `.env.example` for every variable and why each default was chosen.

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
| (B) Architecture + scaling roadmap | `docs/B_architecture.md` |
| (C) Business logic | `docs/C_business_logic.md` |
| (D) Business impact assessment | `docs/D_business_impact.md` |
| (E) Future roadmap | `docs/E_roadmap.md` |

Supporting evidence the above docs cite directly: `docs/eval_report.md` (agentic evaluation run), `docs/cost_report.md` / `docs/cost_dashboard.html` (measured cost per call), `docs/mcp_demo.md` (human-in-the-loop guardrail walkthrough), `docs/scenario_run_log.md` (earlier single-turn scenario smoke test).
