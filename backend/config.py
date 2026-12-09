"""
Centralized runtime configuration. All env var reads for the service go
through here so there is one place to check when moving from local dev to
a real deployment (e.g. swapping env vars for a secrets manager).
"""
import logging
import os

from dotenv import load_dotenv

load_dotenv()

# "anthropic" (default) or "openai_compatible" (gpt-oss-120b or any other
# model served behind an OpenAI-compatible chat-completions endpoint) or
# "gemini". This is the primary/sole provider when LLM_PROVIDER_CHAIN is unset.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic")

# Optional comma-separated priority order for automatic failover, e.g.
# "anthropic,gemini,openai_compatible". Each entry needs its own key(s)
# configured below. If unset, only LLM_PROVIDER is used (no fallback). A
# call that has already fallen over to a later provider sticks with it for
# the rest of that call rather than retrying the earlier one every turn.
LLM_PROVIDER_CHAIN = [p.strip() for p in os.environ.get("LLM_PROVIDER_CHAIN", "").split(",") if p.strip()]

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

# For LLM_PROVIDER=openai_compatible. OPENAI_BASE_URL must point at whichever
# provider is actually serving the model (OpenAI itself does not host
# gpt-oss-120b) -- e.g. Groq: https://api.groq.com/openai/v1,
# OpenRouter: https://openrouter.ai/api/v1, Together: https://api.together.xyz/v1,
# local Ollama: http://localhost:11434/v1. Verify the exact model id string
# your chosen provider expects (naming varies, e.g. "gpt-oss-120b" vs
# "openai/gpt-oss-120b" vs "gpt-oss:120b") -- this cannot be verified from
# this sandbox, which has no network access to any of these providers.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
# Defaults assume Groq serving gpt-oss-120b (this deployment's chosen primary
# provider). Override both if you point this at a different OpenAI-compatible
# provider -- verify the model id string against that provider's catalog.
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "openai/gpt-oss-120b")

# For LLM_PROVIDER=gemini or in LLM_PROVIDER_CHAIN. Model id string should be
# verified against Google's current model list for your API key -- this
# sandbox has no network access to confirm it, so the default below may be
# stale by the time you run this.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

AZURE_SPEECH_KEY = os.environ.get("AZURE_SPEECH_KEY")
AZURE_SPEECH_REGION = os.environ.get("AZURE_SPEECH_REGION")

# Sarvam (sarvam.ai) -- Saaras (STT) + Bulbul (TTS), purpose-built for Indian
# languages and Hindi/English code-mixing. Same key authenticates both.
SARVAM_API_KEY = os.environ.get("SARVAM_API_KEY")
# Sarvam also serves its own chat-completions LLM (flagship, 128K context,
# OpenAI-compatible) -- same account/key as the speech APIs above. The
# "-conversations" variant (32K context) is tuned for real-time voice-agent
# use instead; override here to try it without touching code.
SARVAM_LLM_MODEL = os.environ.get("SARVAM_LLM_MODEL", "sarvam-105b")

# "sarvam" (default) or "azure" as the sole/primary speech provider when
# SPEECH_PROVIDER_CHAIN is unset. Chain works the same way as LLM_PROVIDER_CHAIN
# (sticky failover, e.g. "sarvam,azure") -- useful because Sarvam currently
# gates Assamese behind a beta-access request, so Azure is kept as the
# fallback for that language plus general outage protection.
SPEECH_PROVIDER = os.environ.get("SPEECH_PROVIDER", "sarvam")
SPEECH_PROVIDER_CHAIN = [p.strip() for p in os.environ.get("SPEECH_PROVIDER_CHAIN", "").split(",") if p.strip()]

# Bounds the Claude tool-use loop for a single conversational turn. A real
# retailer turn resolves in a handful of tool calls (check stock, add item,
# view draft); this guards against the agent looping indefinitely if the
# model keeps requesting tools without producing a final reply. Raised from 8
# to 12 after a live call hit the old cap and escalated silently: the model
# called recommend_products then check_stock one SKU at a time across every
# recommended item, using its whole budget before replying -- fixed primarily
# via a prompt clarification in agent.py (don't re-check stock just to
# recommend), but the extra headroom here is cheap insurance against the same
# failure mode recurring on a model that doesn't follow that instruction.
MAX_TOOL_ITERATIONS_PER_TURN = int(os.environ.get("MAX_TOOL_ITERATIONS_PER_TURN", "12"))

TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.environ.get("TWILIO_PHONE_NUMBER")
# Public URL this server is reachable at (e.g. an ngrok tunnel in dev, a
# real domain in production) -- Twilio's webhooks need to call back into
# this process, so it can't just be 127.0.0.1. See telephony.py.
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")


def telephony_configured() -> bool:
    return bool(TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER and PUBLIC_BASE_URL)


LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# Routing table for the LiteLLM-backed provider (llm_providers.py) -- short
# key -> how to reach that model through litellm. litellm normalizes every
# backend (Anthropic, Groq, Gemini, Sarvam, any generic OpenAI-compatible
# endpoint, ...) to one request/response shape, so trying a new model is a
# new entry here, not a new hand-written provider class. "price_model" is
# the bare id cost.py's PRICING_USD_PER_1M is keyed on (no litellm
# provider/ prefix), kept separate from the litellm routing string so cost
# tracking isn't disturbed by how a model happens to be routed.
# `llm_provider` on /api/call/start and /api/call/dial picks a key here per
# call (e.g. from the frontend's model dropdown, built from
# known_llm_providers() below) -- that's the "switch model on the go" path,
# no env var change or restart needed to compare two already-configured
# models against each other.
MODEL_REGISTRY: dict[str, dict] = {
    "anthropic": {
        "model": f"anthropic/{ANTHROPIC_MODEL}",
        "price_model": ANTHROPIC_MODEL,
        "api_key": ANTHROPIC_API_KEY,
        "label": f"Claude ({ANTHROPIC_MODEL})",
    },
    "openai_compatible": {
        "model": f"openai/{OPENAI_MODEL}",
        "api_base": OPENAI_BASE_URL,
        "price_model": OPENAI_MODEL,
        "api_key": OPENAI_API_KEY,
        "label": f"Groq ({OPENAI_MODEL})",
    },
    "gemini": {
        "model": f"gemini/{GEMINI_MODEL}",
        "price_model": GEMINI_MODEL,
        "api_key": GEMINI_API_KEY,
        "label": f"Gemini ({GEMINI_MODEL})",
    },
    "sarvam105b": {
        "model": f"sarvam/{SARVAM_LLM_MODEL}",
        "price_model": SARVAM_LLM_MODEL,
        "api_key": SARVAM_API_KEY,
        "label": f"Sarvam ({SARVAM_LLM_MODEL})",
    },
}


def active_llm_providers() -> list[str]:
    return LLM_PROVIDER_CHAIN or [LLM_PROVIDER]


def missing_llm_provider_keys() -> list[str]:
    """Names of configured LLM providers that are missing required keys
    (primary and fallbacks alike) -- for logging/warnings, not for a hard
    block: a missing *fallback* key shouldn't stop the primary from working."""
    return [name for name in active_llm_providers() if not llm_provider_configured(name)]


def primary_llm_provider_unconfigured() -> bool:
    """True only if the first (primary) provider in the chain is missing
    its key -- the actual condition that should hard-block a call."""
    names = active_llm_providers()
    return bool(names) and not llm_provider_configured(names[0])


def llm_provider_configured(name: str) -> bool:
    """For validating a per-call model override (e.g. from the frontend)
    before it's used to build a provider -- a name that's valid but has no
    key configured should be rejected with a clear error up front, not
    crash provider construction."""
    entry = MODEL_REGISTRY.get(name)
    return bool(entry and entry.get("api_key"))


def known_llm_providers() -> list[str]:
    return list(MODEL_REGISTRY)


def llm_provider_label(name: str) -> str:
    entry = MODEL_REGISTRY.get(name)
    return entry["label"] if entry else name


_SPEECH_PROVIDER_KEY_CHECK = {
    "sarvam": lambda: bool(SARVAM_API_KEY),
    "azure": lambda: bool(AZURE_SPEECH_KEY and AZURE_SPEECH_REGION),
}


def active_speech_providers() -> list[str]:
    return SPEECH_PROVIDER_CHAIN or [SPEECH_PROVIDER]


def missing_speech_provider_keys() -> list[str]:
    """For logging/warnings -- see missing_llm_provider_keys for why this
    isn't the hard-block check."""
    return [name for name in active_speech_providers() if not _SPEECH_PROVIDER_KEY_CHECK.get(name, lambda: False)()]


def primary_speech_provider_unconfigured() -> bool:
    names = active_speech_providers()
    return bool(names) and not _SPEECH_PROVIDER_KEY_CHECK.get(names[0], lambda: False)()
