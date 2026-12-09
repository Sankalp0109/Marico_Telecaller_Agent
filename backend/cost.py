"""
LLM token-cost table and calculator, feeding cost_dashboard.py.

Prices are USD per 1M tokens, checked live (web search) on 2026-12-08 --
NOT from training-data memory, since provider pricing moves (Groq's
gpt-oss-120b price changed just one week before this check, 2026-12-01).
Re-verify before using these numbers for a real budgeting decision; this
table is dated, not a live price feed.
"""

# model id (as recorded in an llm_call span's usage.model tag) -> (input $/1M, output $/1M)
PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),   # Groq, checked 2026-12-08 (was $0.15/$0.60 before Dec 1 price change)
    "gemini-3.5-flash-lite": (0.30, 2.50),  # Google AI, checked 2026-12-08
    "claude-sonnet-5-5": (2.00, 10.00),     # Anthropic first-party, checked 2026-12-08
    # Sarvam's own pricing pages disagree with each other (seen anywhere from
    # ₹4/₹16 to ₹15/₹60 per 1M input/output tokens, some pages marked
    # "introductory") -- using the main pricing page's ₹15/₹60 figure
    # (/88 INR-per-USD, same rate this file already uses below) as the
    # higher, more conservative read. Re-check before trusting this for a
    # real budgeting decision.
    "sarvam-105b": (15 / 88.0, 60 / 88.0),  # Sarvam, checked 2026-12-09
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Returns None (not 0) for an unpriced model, so a caller can tell
    "free" apart from "we don't have a rate for this" rather than silently
    undercounting a real cost."""
    rates = PRICING_USD_PER_1M.get(model)
    if rates is None:
        return None
    input_rate, output_rate = rates
    return (input_tokens / 1_000_000) * input_rate + (output_tokens / 1_000_000) * output_rate


# ---- Telephony & speech cost model --------------------------------------
# The LLM pricing above is a straightforward per-token measurement. These
# figures are not all the same kind of number -- some are real rates applied
# to real measured usage (TTS characters, which speech.py logs exactly),
# some are real rates applied to an *assumed* usage figure (STT audio
# duration and call duration, neither of which this build logs -- only
# audio byte counts, which don't convert to seconds reliably across
# encodings). Each constant below says which it is; cost_dashboard.py keeps
# the two kinds visibly separate rather than blending them into one
# unlabelled "cost per call."

# Twilio's own India outbound pricing (twilio.com/en-us/voice/pricing/in),
# checked 2026-12-08: $0.0496/min to an Indian mobile number specifically
# (not the page's generic "India" row, which isn't labelled mobile vs
# landline) -- every real test call placed in this build dialled an Indian
# mobile number.
TWILIO_PER_MINUTE_USD = 0.0496

# Twilio's own <Say> TwiML pricing, same page, "Intelligent service
# pricing" section, checked 2026-12-08. telephony.py's SAY_VOICE table uses
# Polly (Twilio's free standard tier) for the female voice and Google
# Neural2 (Twilio's paid neural tier, $0.0032/100 chars) for the male voice
# -- so on a real phone call, voice gender choice has a real cost
# difference, not just a quality one. Not used in the blended per-call
# estimate below (that estimate is for our own Sarvam-voice channels); kept
# here as the source for the dashboard's standalone male-voice-surcharge note.
TWILIO_SAY_USD_PER_100_CHARS = {"female": 0.0, "male": 0.0032}

# Sarvam's own pricing page (docs.sarvam.ai/api/getting-started/pricing),
# checked 2026-12-08: bulbul:v3 (the model speech.py actually calls, see
# SarvamProvider.TTS_MODEL) at ₹30/10,000 characters; STT at ₹30/hour,
# stated to be the same rate across Sarvam's real-time/streaming/batch
# modes. Converted at an approximate, not live, USD/INR rate -- re-check
# both the native-currency rate and this FX rate before using for a real
# budgeting decision (same caveat as the LLM table above).
USD_INR_RATE = 88.0
SARVAM_TTS_USD_PER_CHAR = (30 / 10_000) / USD_INR_RATE
SARVAM_STT_USD_PER_SECOND = (30 / 3600) / USD_INR_RATE

# speech.py's tts_call trace events log the exact character count sent to
# Sarvam, so TTS cost below is a real measurement. stt_call events log only
# the audio's byte count, not its duration (encoding varies, so bytes don't
# convert to seconds reliably) -- so STT cost needs an assumed average
# utterance length instead. A short retailer phone reply ("haan theek hai",
# "nahi abhi nahi") runs a few seconds; this is a stated assumption, not a
# measurement, unlike the TTS side of the same function.
ASSUMED_STT_SECONDS_PER_TURN = 4.0

# Call duration for the telephony-minutes estimate is likewise an assumed
# average seconds per conversational turn (agent speaks + retailer replies +
# thinking/dialling gaps) -- used only for the scale projection, since the
# 19 eval scenarios are simulated text conversations that never place a
# real call, and most live sessions in this build were browser-simulated
# rather than real Twilio calls.
ASSUMED_SECONDS_PER_CALL_TURN = 14.0


def speech_cost_usd(tts_chars: int, stt_turns: int) -> float:
    """Real TTS cost (measured characters × Sarvam's rate) + estimated STT
    cost (an assumed utterance length × Sarvam's rate, since only audio
    bytes are logged, not duration)."""
    return tts_chars * SARVAM_TTS_USD_PER_CHAR + stt_turns * ASSUMED_STT_SECONDS_PER_TURN * SARVAM_STT_USD_PER_SECOND


def telephony_cost_usd(turns: int) -> float:
    """Estimated Twilio per-minute cost for `turns` conversational turns,
    had the call been placed over a real phone line -- entirely an
    assumption-based projection input, not a measurement of any actual
    session."""
    return (turns * ASSUMED_SECONDS_PER_CALL_TURN / 60) * TWILIO_PER_MINUTE_USD
