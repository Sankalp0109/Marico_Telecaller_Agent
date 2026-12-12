"""
FastAPI backend for the Marico AI telecalling prototype.

Run with:  uvicorn backend.main:app --reload --port 8000
Requires env vars: ANTHROPIC_API_KEY (required for any call),
AZURE_SPEECH_KEY + AZURE_SPEECH_REGION (required only for voice mode --
text mode works without them).
"""
import base64
import os
import re
import tempfile
import uuid

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, data
from .agent import MaricoCallAgent
from .session_store import SESSIONS

log = config.get_logger(__name__)

app = FastAPI(title="Marico AI Telecalling Prototype")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared with mcp_server.py (see session_store.py) so a call started over
# REST can also be acted on through MCP tools, and vice versa.


class StartCallRequest(BaseModel):
    retailer_id: str
    llm_provider: str | None = None
    voice_gender: str = "female"
    voice_speaker: str | None = None


class MessageRequest(BaseModel):
    session_id: str
    text: str


class DialRequest(BaseModel):
    retailer_id: str
    phone_number: str  # E.164, e.g. +15551234567
    llm_provider: str | None = None
    voice_gender: str = "female"
    voice_speaker: str | None = None


def _agent_or_404(session_id: str) -> MaricoCallAgent:
    agent = SESSIONS.get(session_id)
    if not agent:
        raise HTTPException(404, f"No active call session {session_id}")
    return agent


# In-memory store for generated TTS audio so Twilio's <Play> (which needs a
# fetchable URL, not inline bytes) can retrieve it. Not evicted on read --
# Twilio occasionally re-fetches a <Play> URL on a transient network retry,
# so popping on first access would risk playing silence on retry. A real
# deployment should use short-TTL blob storage instead of growing this dict
# forever; fine for a demo's call volume.
AUDIO_STORE: dict[str, bytes] = {}


def _store_audio(audio_bytes: bytes) -> str:
    audio_id = uuid.uuid4().hex
    AUDIO_STORE[audio_id] = audio_bytes
    return f"{config.PUBLIC_BASE_URL}/twilio/audio/{audio_id}.wav"


def _synthesize_reply_audio_bytes(
    text: str, retailer: dict, voice_gender: str = "female", voice_speaker: str | None = None, session_id: str = ""
) -> bytes | None:
    """Best-effort TTS for an agent reply -- returns raw audio bytes, or
    None if the primary speech provider isn't configured or synthesis
    fails. Shared by both the base64-JSON path (browser) and the
    URL-backed path (Twilio <Play>)."""
    if config.primary_speech_provider_unconfigured():
        return None
    from . import observability, speech

    try:
        with observability.span("tts_call", session_id, voice_gender=voice_gender, voice_speaker=voice_speaker, chars=len(text)) as sp:
            reply_voice_lang = speech.detect_reply_language(text, retailer["Preferred_Language"])
            audio_bytes = speech.synthesize(text, reply_voice_lang, voice_speaker, voice_gender)
            sp.set_result({"language": reply_voice_lang, "bytes": len(audio_bytes)})
            return audio_bytes
    except speech.SpeechProviderError as e:
        log.error("TTS failed, returning text-only reply: %s", e)
        return None


def _synthesize_reply_audio(
    text: str, retailer: dict, voice_gender: str = "female", voice_speaker: str | None = None, session_id: str = ""
) -> str | None:
    """Same as _synthesize_reply_audio_bytes but base64-encoded, for the
    browser JSON responses -- the opening greeting and voice-turn replies
    so the agent is never silently text-only on just one of the two paths."""
    audio_bytes = _synthesize_reply_audio_bytes(text, retailer, voice_gender, voice_speaker, session_id)
    return base64.b64encode(audio_bytes).decode("ascii") if audio_bytes else None


@app.on_event("startup")
def check_config():
    missing = config.missing_llm_provider_keys()
    if missing:
        log.warning("LLM provider(s) %s missing required key(s) -- /api/call/start will fail until set.", missing)
    missing_speech = config.missing_speech_provider_keys()
    if missing_speech:
        log.warning("Speech provider(s) %s missing required key(s) -- voice mode will fail; text mode still works.", missing_speech)
    if not config.telephony_configured():
        log.warning("Telephony (Twilio/PUBLIC_BASE_URL) not fully configured -- /api/call/dial will fail; other modes still work.")


@app.get("/api/retailers")
def list_retailers():
    return data.list_retailers()


@app.get("/api/scenarios")
def list_scenarios():
    return data.list_scenarios()


@app.get("/api/retailers/next_call")
def next_call_candidates(limit: int = 10):
    """Who to call next, ranked by how overdue they are for their typical
    reorder cycle (see data.next_call_candidates) -- backs the "Smart
    Dialer" tab's recommender-picked retailer, as an actual implementation
    of the scheduling rule docs/C_business_logic.md describes rather than
    only prose."""
    return data.next_call_candidates(limit)


@app.get("/api/retailers/{retailer_id}/orders")
def retailer_orders(retailer_id: str):
    """Every confirmed order for one trader -- the "items sold" view behind
    the dashboards' trader picker. Reads the orders table directly (written
    once per confirm_order), not reconstructed from the trace."""
    return data.list_orders(retailer_id)


@app.get("/api/retailers/{retailer_id}/insights")
def retailer_insights(retailer_id: str):
    """Purchase history plus the recommendation/cross-sell engine's own
    output for one trader, each with a plain-language "why" -- backs the
    Smart Dialer tab's per-retailer detail panel, so picking a retailer to
    call shows not just *who* to call but *why* these particular items,
    before the call even starts."""
    retailer = data.get_retailer(retailer_id)
    if not retailer:
        raise HTTPException(404, f"Unknown retailer_id {retailer_id!r}")

    recommendations = []
    for r in data.recommend_products(retailer_id):
        why = (
            f"Bought before — last ordered {r['Days_Since_Last_Order']} days ago, "
            f"averages {r['Average_Monthly_Quantity_Units']} units/month."
        )
        recommendations.append({**r, "why": why})

    cross_sell = []
    for r in data.cross_sell_candidates(retailer_id):
        anchor = data.get_product(r["Anchor_SKU"])
        anchor_name = anchor["Product_Name"] if anchor else r["Anchor_SKU"]
        why = (
            f"{round(r['Confidence'] * 100)}% of retailers who buy {anchor_name} also buy this "
            f"— based on {r['Support_Retailers']} retailers' purchase data."
        )
        cross_sell.append({**r, "why": why})

    return {
        "retailer": retailer,
        "purchase_history": data.get_purchase_history(retailer_id),
        "recommendations": recommendations,
        "cross_sell": cross_sell,
    }


@app.get("/api/options")
def get_options():
    """Populates the frontend's model/voice/gender pickers from what's
    actually configured server-side. Only lists models that are actually
    usable right now -- this prototype is operated by non-technical GT
    sales/ops staff, not just engineers, so a disabled "Claude (not
    configured)" entry is pure technical noise to that audience, not
    useful transparency; the first (and, on this deployment, fastest --
    see docs/ cost/latency notes) entry becomes the picker's default,
    which is the one the day-to-day caller never needs to change."""
    from . import speech

    llm_models = [
        {"id": name, "label": config.llm_provider_label(name), "configured": True}
        for name in config.known_llm_providers()
        if config.llm_provider_configured(name)
    ]
    return {"llm_models": llm_models, "voices": speech.voice_catalog()}


def _validate_agent_options(llm_provider: str | None, voice_gender: str, voice_speaker: str | None):
    """Shared by /api/call/start and /api/call/dial -- both accept the same
    model/voice/gender override fields."""
    if config.primary_llm_provider_unconfigured():
        raise HTTPException(503, f"Primary LLM provider {config.active_llm_providers()[0]!r} not configured on the server")
    if llm_provider and not config.llm_provider_configured(llm_provider):
        raise HTTPException(400, f"LLM provider {llm_provider!r} is not configured on the server")
    if voice_gender not in ("male", "female"):
        raise HTTPException(400, f"voice_gender must be 'male' or 'female', got {voice_gender!r}")
    if voice_speaker:
        from . import speech

        valid_speakers = speech.voice_catalog().get(voice_gender, [])
        if voice_speaker not in valid_speakers:
            raise HTTPException(400, f"voice_speaker {voice_speaker!r} is not a valid {voice_gender} speaker")


@app.post("/api/call/start")
def start_call(req: StartCallRequest):
    retailer = data.get_retailer(req.retailer_id)
    if not retailer:
        raise HTTPException(404, f"Unknown retailer {req.retailer_id}")
    _validate_agent_options(req.llm_provider, req.voice_gender, req.voice_speaker)

    agent = MaricoCallAgent(req.retailer_id, req.llm_provider, req.voice_gender, req.voice_speaker)
    # agent.session_id (not a separately-minted id here) is the single id
    # used as the SESSIONS key, the client-facing session_id, and the
    # observability trace key -- so a trace lookup against the id this
    # endpoint returns always finds the events agent.py/tools.py recorded.
    session_id = agent.session_id
    # agent.start_call() never raises LLMCallError -- on provider failure it
    # escalates to a human and returns a graceful spoken fallback instead.
    greeting = agent.start_call()

    SESSIONS.put(session_id, agent)
    return {
        "session_id": session_id,
        "assistant_text": greeting,
        "assistant_audio_b64": _synthesize_reply_audio(greeting, retailer, agent.voice_gender, agent.voice_speaker, agent.session_id),
        "state": agent.state_snapshot(),
    }


@app.post("/api/call/message")
def send_message(req: MessageRequest):
    agent = _agent_or_404(req.session_id)
    reply = agent.handle_message(req.text)
    return {
        "assistant_text": reply,
        "assistant_audio_b64": _synthesize_reply_audio(reply, agent.retailer, agent.voice_gender, agent.voice_speaker, agent.session_id),
        "state": agent.state_snapshot(),
    }


@app.post("/api/call/voice")
async def send_voice(session_id: str, file: UploadFile = File(...)):
    """Accepts a WAV recording of the retailer's turn, transcribes it with
    the configured speech provider chain (Sarvam primary, Azure fallback --
    see speech.py), runs it through the agent, synthesises the reply, and
    returns both text and audio so the frontend can play it back."""
    from . import speech  # imported lazily so text-mode doesn't need a speech provider configured

    if config.primary_speech_provider_unconfigured():
        raise HTTPException(503, f"Primary speech provider {config.active_speech_providers()[0]!r} not configured on the server")

    agent = _agent_or_404(session_id)
    tmp_path = None
    try:
        audio_bytes = await file.read()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        log.info("Received voice turn: %d bytes, content_type=%s", len(audio_bytes), file.content_type)

        from . import observability

        try:
            with observability.span("stt_call", agent.session_id, bytes=len(audio_bytes)) as sp:
                transcription = speech.transcribe(tmp_path, agent.retailer["Preferred_Language"])
                sp.set_result({"text": transcription.text, "detected_language": transcription.detected_language})
        except speech.SpeechProviderError as e:
            raise HTTPException(502, f"Speech-to-text failed: {e}")
        if not transcription.text:
            raise HTTPException(422, f"Could not transcribe audio ({len(audio_bytes)} bytes received) -- please try again")

        reply_text = agent.handle_message(
            transcription.text,
            detected_language=transcription.detected_language,
            low_confidence=transcription.is_low_confidence,
        )

        return {
            "transcript": transcription.text,
            "detected_language": transcription.detected_language,
            "language_confidence": transcription.language_confidence,
            "assistant_text": reply_text,
            "assistant_audio_b64": _synthesize_reply_audio(reply_text, agent.retailer, agent.voice_gender, agent.voice_speaker, agent.session_id),
            "state": agent.state_snapshot(),
        }
    finally:
        if tmp_path:
            os.unlink(tmp_path)


@app.get("/api/call/{session_id}/state")
def get_state(session_id: str):
    agent = _agent_or_404(session_id)
    return agent.state_snapshot()


@app.get("/api/call/{session_id}/transcript")
def get_transcript(session_id: str):
    """Just the spoken turns (retailer/agent), cleaned of internal tagging,
    for the frontend to poll during a real Twilio call -- the browser has
    no other way to see what's happening on a call whose actual audio runs
    entirely between Twilio and the retailer's phone, never through the
    browser at all. Reads from the persisted observability trace, not the
    in-memory agent, so a session's chat is still viewable (e.g. from the
    Cost/Outcomes dashboards) after this server has restarted and evicted
    it from memory -- only `state` (the live draft order) is in-memory-only
    and therefore still None for an evicted session."""
    from . import observability

    agent = SESSIONS.get(session_id)
    turns = []
    for e in observability.read_trace(session_id):
        if e["event_type"] == "user_text" and not e.get("text", "").startswith("[CALL CONNECTED]"):
            text = re.sub(r"^(\[detected_language=[^\]]*\]\s*|\[transcription_confidence=[^\]]*\]\s*)+", "", e["text"])
            turns.append({"role": "retailer", "text": text})
        elif e["event_type"] == "assistant_text":
            turns.append({"role": "agent", "text": e["text"]})
    if not turns and agent is None:
        raise HTTPException(404, f"No transcript found for session {session_id}")
    return {"session_id": session_id, "turns": turns, "state": agent.state_snapshot() if agent else None}


@app.get("/api/cost/report")
def cost_report(retailer_id: str | None = None):
    """Cost dashboard data: real measured LLM spend from the eval_harness.py
    scenario run (with a projection to the brief's 5-lakh-calls/day target),
    plus actual spend from real sessions run against this server (Browser
    Demo / Real Phone Call / Smart Dialer tabs) -- see cost_dashboard.py.
    With retailer_id, "live" covers only that trader's own calls instead of
    the cross-trader feed."""
    from . import cost_dashboard

    return cost_dashboard.report_data(retailer_id)


@app.get("/api/outcomes/report")
def outcomes_report(retailer_id: str | None = None):
    """Call success rate (fraction of calls that didn't hit a known
    technical-failure path -- not a subjective judgement) and order
    conversion (how many calls ended in a confirmed order), for the eval
    run and for real sessions run against this server -- see
    call_outcomes.py for exactly which tool calls each classification is
    read from. With retailer_id, "live" covers only that trader's own calls."""
    from . import call_outcomes

    return call_outcomes.report_data(retailer_id)


@app.get("/api/observability/trace/{session_id}")
def get_trace(session_id: str):
    """Every LLM/tool/speech call made during this session, in order, with
    duration and outcome -- see observability.py. Works for any session
    that has made at least one such call, even after the call itself has
    ended (events.jsonl outlives the in-memory SESSIONS entry)."""
    from . import observability

    events = observability.read_trace(session_id)
    if not events:
        raise HTTPException(404, f"No trace events for session {session_id}")
    return {
        "session_id": session_id,
        "event_count": len(events),
        "total_duration_ms": round(sum(e["duration_ms"] for e in events), 1),
        "error_count": sum(1 for e in events if not e.get("ok", True)),
        "events": events,
    }


@app.post("/api/call/dial")
def dial_call(req: DialRequest):
    """Places a real outbound phone call via Twilio to req.phone_number,
    bridging it into the same agent/speech pipeline as the browser demo --
    see telephony.py for the scope/limitations of this path (notably:
    Twilio's own speech recognition handles the retailer's spoken turns,
    currently reliable only for Hindi/English)."""
    from . import telephony

    if not config.telephony_configured():
        raise HTTPException(503, "Telephony (Twilio) is not configured on the server")
    retailer = data.get_retailer(req.retailer_id)
    if not retailer:
        raise HTTPException(404, f"Unknown retailer {req.retailer_id}")
    _validate_agent_options(req.llm_provider, req.voice_gender, req.voice_speaker)
    if not (req.phone_number.startswith("+") and req.phone_number[1:].isdigit()):
        raise HTTPException(400, "phone_number must be E.164 format, e.g. +15551234567")

    agent = MaricoCallAgent(req.retailer_id, req.llm_provider, req.voice_gender, req.voice_speaker)
    session_id = agent.session_id
    SESSIONS.put(session_id, agent)

    try:
        call_sid = telephony.place_call(req.phone_number, session_id)
    except telephony.TelephonyError as e:
        raise HTTPException(502, f"Failed to place call: {e}")
    agent.session.call_sid = call_sid

    return {"session_id": session_id, "call_sid": call_sid}


@app.post("/api/call/{session_id}/hangup")
def hangup_call(session_id: str):
    """End Call button: for a real Twilio call this actually ends the PSTN
    call via the REST API (not just stopping the UI from watching it); for
    a browser/text/voice-mode session (no call_sid) there's no live call to
    end, so it's a no-op that still lets the frontend reset its own state."""
    agent = _agent_or_404(session_id)
    if agent.session.call_sid:
        from . import telephony

        try:
            telephony.hangup_call(agent.session.call_sid)
        except telephony.TelephonyError as e:
            raise HTTPException(502, f"Failed to end call: {e}")
    return {"ended": True}


# Phone calls run far fewer turns than a typed/browser session in practice,
# but this still bounds worst case (e.g. Twilio Gather looping on noise) so
# a single stuck call can't run indefinitely / rack up Twilio minutes.
MAX_PHONE_CALL_TURNS = 15


@app.post("/twilio/voice")
async def twilio_voice(request: Request, session_id: str):
    """Twilio calls this once the outbound call connects. Says the agent's
    opening greeting with Twilio's own built-in voice (<Say>, not our
    hosted Sarvam TTS -- see telephony.twiml_say_and_gather for why: it
    removes a GET /twilio/audio round trip per turn, which matters on a
    dev tunnel that's shown intermittent connection drops) and starts
    listening for the retailer's reply."""
    from . import telephony

    form = await request.form()
    sig = request.headers.get("X-Twilio-Signature", "")
    if not telephony.verify_webhook_request(telephony.voice_webhook_url(session_id), dict(form), sig):
        raise HTTPException(403, "Invalid Twilio signature")

    agent = SESSIONS.get(session_id)
    if not agent:
        return Response(content=telephony.twiml_say_and_hangup("", telephony.GATHER_DEFAULT_LANGUAGE), media_type="text/xml")

    greeting = agent.start_call()
    language = telephony.gather_language_for(agent.retailer["Preferred_Language"])
    return Response(content=telephony.twiml_say_and_gather(greeting, session_id, language, agent.voice_gender), media_type="text/xml")


@app.post("/twilio/gather")
async def twilio_gather(request: Request, session_id: str):
    """Twilio calls this with the retailer's transcribed speech after each
    <Gather>. Runs it through the same agent.handle_message as every other
    channel, then either keeps listening or hangs up."""
    from . import telephony, speech

    form = await request.form()
    if not telephony.verify_webhook_request(telephony.gather_webhook_url(session_id), dict(form), request.headers.get("X-Twilio-Signature", "")):
        raise HTTPException(403, "Invalid Twilio signature")

    agent = SESSIONS.get(session_id)
    if not agent:
        return Response(content=telephony.twiml_say_and_hangup("", telephony.GATHER_DEFAULT_LANGUAGE), media_type="text/xml")

    speech_result = (form.get("SpeechResult") or "").strip()
    language = telephony.gather_language_for(agent.retailer["Preferred_Language"])

    if not speech_result:
        reply_text = "Sorry, I couldn't hear that clearly. Could you please repeat?"
    else:
        agent.phone_turns += 1
        if agent.phone_turns > MAX_PHONE_CALL_TURNS:
            reply_text = "I'll follow up with you another time. Thank you, goodbye."
            return Response(content=telephony.twiml_say_and_hangup(reply_text, language, agent.voice_gender), media_type="text/xml")
        twilio_confidence = form.get("Confidence")
        low_confidence = bool(twilio_confidence) and float(twilio_confidence) < speech.LOW_CONFIDENCE_THRESHOLD
        reply_text = agent.handle_message(
            speech_result,
            detected_language=telephony.gather_language_label_for(agent.retailer["Preferred_Language"]),
            low_confidence=low_confidence,
        )

    should_hangup = bool(
        agent.session.confirmed_order or agent.session.flags.get("do_not_call") or agent.session.flags.get("escalation")
    )
    if should_hangup:
        return Response(content=telephony.twiml_say_and_hangup(reply_text, language, agent.voice_gender), media_type="text/xml")
    return Response(content=telephony.twiml_say_and_gather(reply_text, session_id, language, agent.voice_gender), media_type="text/xml")


@app.get("/twilio/audio/{audio_id}.wav")
def get_twilio_audio(audio_id: str):
    audio_bytes = AUDIO_STORE.get(audio_id)
    if audio_bytes is None:
        raise HTTPException(404, "audio not found")
    return Response(content=audio_bytes, media_type="audio/wav")


# MCP server (Streamable HTTP) -- exposes the same tools.py dispatch layer
# to external MCP clients, with observability + human-in-the-loop guardrails
# on sensitive tools. See mcp_server.py's docstring. Mounted before the
# static-files catch-all below so /mcp isn't swallowed by it, and its
# session manager's lifespan is installed on this app's router so the MCP
# session manager actually starts/stops with the server process.
from . import mcp_server as _mcp_server  # noqa: E402

_mcp_asgi_app, _mcp_lifespan = _mcp_server.build_asgi_app()
app.mount(_mcp_server.mount_path(), _mcp_asgi_app)
app.router.lifespan_context = _mcp_lifespan

# Serve the frontend as static files so the whole prototype runs from one process.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
