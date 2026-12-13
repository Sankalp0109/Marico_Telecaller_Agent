"""
Real outbound phone calling via Twilio, bridging an actual phone call into
the same MaricoCallAgent / speech pipeline the browser demo uses.

Scope decision -- Twilio's own speech recognition (TwiML <Gather
input="speech">) is used for the retailer's spoken turns, not our own
Sarvam STT. Twilio needs the transcript itself to detect when the retailer
has stopped talking (utterance-end detection via its speechTimeout); piping
raw call audio to Sarvam ourselves instead would need Twilio Media Streams
(a websocket of raw 8kHz mu-law audio) rather than this simpler
webhook-per-turn flow. Confirmed against Twilio's current (non-deprecated)
Gather 2.0 docs: only Hindi (hi-IN) and English-India (en-IN) are listed
under the current "experimental_conversations" speech model. The other
Indian languages this agent supports in the browser (Tamil, Bengali, Odia,
etc.) only appear in Twilio's deprecated Gather 1.0 language table, not
confirmed working on the current engine -- so real-phone-call mode is
scoped to Hindi/English retailer input for now. TTS output uses Twilio's
own built-in <Say> (see twiml_say_and_gather/twiml_say_and_hangup below),
not our hosted Sarvam voice via <Play> -- switched for dev-tunnel
reliability (one extra GET /twilio/audio round trip per turn was itself a
place a flaky free-tier tunnel could drop a call mid-conversation; see
twiml_say_and_gather's own docstring). The browser demo is unaffected and
still uses Sarvam TTS throughout. twiml_play_and_gather/twiml_play_and_hangup
below are this path's unused predecessor, kept only as a reference for
reverting once a more reliable public endpoint is in place. See
docs/E_roadmap.md for migrating this to Media Streams + Sarvam STT, for
full language parity with the browser demo.
"""
import xml.sax.saxutils as saxutils

from . import config

log = config.get_logger(__name__)

GATHER_LANGUAGE = {"Hindi": "hi-IN"}
GATHER_DEFAULT_LANGUAGE = "en-IN"


def gather_language_for(preferred_language: str) -> str:
    return GATHER_LANGUAGE.get(preferred_language, GATHER_DEFAULT_LANGUAGE)


def gather_language_label_for(preferred_language: str) -> str:
    """Human label matching gather_language_for's choice, for tagging the
    agent's event log the same way the browser voice path does (see
    agent.handle_message's detected_language param) -- not the BCP-47 tag
    itself, which Gather needs separately."""
    return "Hindi" if preferred_language in GATHER_LANGUAGE else "English"


class TelephonyError(Exception):
    """Raised for any Twilio API failure, normalized so callers don't need
    to know the SDK's exception type."""


def _client():
    from twilio.rest import Client

    return Client(config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN)


def place_call(to_number: str, session_id: str) -> str:
    """Dials `to_number` and points Twilio at our /twilio/voice webhook for
    this session once the call connects. Returns the Twilio Call SID."""
    if not config.telephony_configured():
        raise TelephonyError("Twilio/public URL not configured on the server")
    try:
        # Confirmed live against the actual Twilio API while building this:
        # trial accounts reject the call outright ("Invalid or disallowed
        # parameters... trial accounts have limited parameter access") if
        # `method` is passed explicitly here, even though POST is already
        # the default. Omit it rather than pass "POST" literally.
        call = _client().calls.create(
            to=to_number,
            from_=config.TWILIO_PHONE_NUMBER,
            url=voice_webhook_url(session_id),
        )
    except Exception as e:  # noqa: BLE001 -- twilio SDK's exception hierarchy isn't stable/documented
        raise TelephonyError(str(e)) from e
    return call.sid


def hangup_call(call_sid: str) -> None:
    """Ends a real in-progress call immediately, for the UI's End Call
    button -- distinct from the TwiML <Hangup/> paths (end of a normal
    conversation turn), which only take effect the next time Twilio fetches
    TwiML; this acts on the live call directly via the REST API.

    No-ops instead of raising when Twilio reports the call is already gone
    (error 20404, "resource not found") or already finished (20009, "not
    in-progress and cannot be updated") -- confirmed live with a trial
    account dialing an unverified number: Twilio rejects the call so fast
    that its Call resource is already terminal (or never queryable) by the
    time this runs, well before any normal call-duration could explain it.
    Either way there's nothing left to hang up, which isn't a failure from
    the end user's point of view."""
    from twilio.base.exceptions import TwilioRestException

    try:
        _client().calls(call_sid).update(status="completed")
    except TwilioRestException as e:
        if e.code in (20404, 20009):
            log.info("hangup_call: call %s already ended (Twilio code %s) -- treating as a no-op", call_sid, e.code)
            return
        raise TelephonyError(str(e)) from e
    except Exception as e:  # noqa: BLE001 -- twilio SDK's exception hierarchy isn't stable/documented
        raise TelephonyError(str(e)) from e


def voice_webhook_url(session_id: str) -> str:
    return f"{config.PUBLIC_BASE_URL}/twilio/voice?session_id={session_id}"


def gather_webhook_url(session_id: str) -> str:
    return f"{config.PUBLIC_BASE_URL}/twilio/gather?session_id={session_id}"


def twiml_play_and_gather(audio_url: str, session_id: str, language: str) -> str:
    """<Play> our own TTS audio, then <Gather> the retailer's spoken reply
    via Twilio's own speech recognition, pinned to the one model confirmed
    to support hi-IN/en-IN on the current Gather engine (see module
    docstring)."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f"<Play>{saxutils.escape(audio_url)}</Play>"
        f'<Gather input="speech" language="{saxutils.escape(language)}" '
        f'speechModel="experimental_conversations" speechTimeout="auto" '
        f'action="{saxutils.escape(gather_webhook_url(session_id))}" method="POST"></Gather>'
        "</Response>"
    )


def twiml_play_and_hangup(audio_url: str | None) -> str:
    play = f"<Play>{saxutils.escape(audio_url)}</Play>" if audio_url else ""
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{play}<Hangup/></Response>'


# Amazon Polly has no male voice for either hi-IN or en-IN (confirmed against
# Twilio's <Say> voice reference) -- so the male option has to come from
# Twilio's Google-voice integration instead. Picked Neural2 (Google's newer
# tier) over Standard/Wavenet for quality; "female" stays on Polly since
# that's what was already validated live earlier in this build.
SAY_VOICE = {
    "hi-IN": {"female": "Polly.Aditi", "male": "Google.hi-IN-Neural2-B"},
    "en-IN": {"female": "Polly.Raveena", "male": "Google.en-IN-Neural2-B"},
}


def _say_voice(language: str, voice_gender: str) -> str:
    by_gender = SAY_VOICE.get(language, SAY_VOICE[GATHER_DEFAULT_LANGUAGE])
    return by_gender.get(voice_gender, by_gender["female"])


def twiml_say_and_gather(text: str, session_id: str, language: str, voice_gender: str = "female") -> str:
    """<Say> the reply with Twilio's own built-in voice instead of <Play>ing
    our hosted TTS audio. Used on the real-phone-call path specifically to
    remove the extra GET /twilio/audio round trip per turn -- on a flaky dev
    tunnel, every extra request is another place a connection can drop
    mid-call (confirmed live: the Play audio fetch for a later turn in a
    call failed to even reach this server once, while the webhook POST
    itself always got through). The browser demo keeps using our own Sarvam
    TTS via <Play> is not involved there at all; this only affects the
    Twilio call path's own voice."""
    voice = _say_voice(language, voice_gender)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f'<Say language="{saxutils.escape(language)}" voice="{saxutils.escape(voice)}">{saxutils.escape(text)}</Say>'
        f'<Gather input="speech" language="{saxutils.escape(language)}" '
        f'speechModel="experimental_conversations" speechTimeout="auto" '
        f'action="{saxutils.escape(gather_webhook_url(session_id))}" method="POST"></Gather>'
        "</Response>"
    )


def twiml_say_and_hangup(text: str, language: str, voice_gender: str = "female") -> str:
    voice = _say_voice(language, voice_gender)
    say = f'<Say language="{saxutils.escape(language)}" voice="{saxutils.escape(voice)}">{saxutils.escape(text)}</Say>' if text else ""
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{say}<Hangup/></Response>'


def validate_signature(url: str, params: dict, signature: str) -> bool:
    from twilio.request_validator import RequestValidator

    return RequestValidator(config.TWILIO_AUTH_TOKEN).validate(url, params, signature)


def verify_webhook_request(url: str, params: dict, signature: str) -> bool:
    """Whether to trust an inbound /twilio/* webhook request.

    Confirmed empirically while building this (captured the raw HTTP bytes
    at the ngrok tunnel, before any app code ran): Twilio does NOT attach
    an X-Twilio-Signature header to the webhook it calls for the `url`
    parameter of a REST-API-created outbound call (calls.create(url=...)).
    Twilio's own docs state signing as a universal rule with no documented
    exception for this call pattern, so this looks like either an
    undocumented behaviour or a trial-account-specific gap -- but it is
    reproducible, not a one-off network issue.

    Given that, strict signature validation can't be the only gate here: if
    it were mandatory, every real call would be rejected. So: validate
    strictly whenever Twilio *does* send a signature (covers any webhook
    path where it turns out to be present, now or after upgrading past
    trial), and otherwise fall back to the session_id embedded in the
    webhook URL being a cryptographically random UUID4 (122 bits of
    entropy) as the sole authentication factor -- unguessable, and never
    logged or exposed anywhere outside this server and Twilio's own
    request. This is a standard fallback for webhook integrations that
    don't sign requests at all; it's weaker than signature validation but
    not equivalent to no authentication.
    """
    if signature:
        return validate_signature(url, params, signature)
    log.warning("No X-Twilio-Signature on webhook request -- relying on the session_id's own unguessability (see verify_webhook_request docstring)")
    return True
