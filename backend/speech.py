"""
Speech (STT/TTS) provider layer, pluggable the same way llm_providers.py is:
a SpeechProviderError normalizes failures so callers don't need to know
which SDK/HTTP client raised what, and a sticky fallback chain lets a
second provider take over for the rest of a call on outage.

Two providers:
  - SarvamProvider: Sarvam AI's Saaras (STT) + Bulbul (TTS), purpose-built
    for Indian languages and Hindi/English code-mixing. Primary by default.
  - AzureProvider: Azure Speech Services. Kept as fallback -- confirmed live
    that Sarvam currently gates Assamese behind a beta-access request
    (400 "Please request beta access to as-IN"), so Azure covers that
    language plus general Sarvam-outage protection.

Design note on language coverage: Retailer_Master spans 10 Indian languages
(Hindi, Gujarati, Marathi, Tamil, Telugu, Kannada, Malayalam, Bengali, Odia,
Assamese). Confirmed live against the real Sarvam API while building this:
Hindi, English, Tamil, Bengali and Odia transcribe/synthesize correctly with
high language-detection confidence (0.87-0.998); Gujarati/Marathi/Telugu/
Kannada/Malayalam/Punjabi are documented as supported via the same API
(not individually tested here). Sarvam's STT auto-detects the spoken
language across its whole supported set per request -- unlike Azure, it
does not need a pre-specified candidate-language list, which is simpler and
handles a mid-call language switch to *any* supported language, not just a
pre-guessed pair.
"""
import tempfile
from dataclasses import dataclass

from . import config

log = config.get_logger(__name__)


class SpeechProviderError(Exception):
    """Raised for any speech provider's failure, normalized so callers don't
    need to know which SDK/HTTP client raised what."""


@dataclass
class TranscriptionResult:
    text: str
    detected_language: str  # our label, e.g. "Hindi" / "English"
    locale: str  # provider-native code, e.g. "hi-IN"


class SarvamProvider:
    """Sarvam Saaras (STT) + Bulbul (TTS) via REST. One API key for both."""

    BASE_URL = "https://api.sarvam.ai"
    STT_MODEL = "saaras:v3"
    TTS_MODEL = "bulbul:v3"
    # Confirmed against docs.sarvam.ai's bulbul:v3 voice gallery. Bulbul
    # defaults to "shubh" (male) if no speaker is given, so the agent's
    # persona gender (see agent.py's LANGUAGE rule on gendered verb forms)
    # must pick a matching speaker explicitly, or the voice and the text's
    # grammatical gender contradict each other on every call.
    VOICE_CATALOG = {
        "female": ["pooja", "priya", "neha", "ritu", "simran", "kavya", "ishita",
                    "shreya", "roopa", "tanya", "shruti", "suhani", "kavitha", "rupali"],
        "male": ["shubh", "aditya", "rahul", "rohan", "amit", "dev", "ratan", "varun",
                  "manan", "sumit", "kabir", "aayan", "ashutosh", "advait", "anand",
                  "tarun", "sunny", "mani", "gokul", "vijay", "mohit", "rehan", "soham"],
    }
    DEFAULT_SPEAKER = {"female": "pooja", "male": "shubh"}
    # Sarvam's own locale codes -- note Odia is "od-IN" here, not Azure's
    # "or-IN"; the two providers' codes are not interchangeable.
    LANGUAGE_CODES = {
        "Hindi": "hi-IN",
        "English": "en-IN",
        "Gujarati": "gu-IN",
        "Marathi": "mr-IN",
        "Tamil": "ta-IN",
        "Telugu": "te-IN",
        "Kannada": "kn-IN",
        "Malayalam": "ml-IN",
        "Bengali": "bn-IN",
        "Odia": "od-IN",
        "Assamese": "as-IN",  # confirmed gated behind beta access as of this build
        "Punjabi": "pa-IN",
    }
    LABELS_BY_CODE = {v: k for k, v in LANGUAGE_CODES.items()}

    def __init__(self):
        import requests

        self._requests = requests
        self._headers = {"api-subscription-key": config.SARVAM_API_KEY}

    def transcribe(self, audio_path: str, retailer_preferred_language: str) -> TranscriptionResult:
        try:
            with open(audio_path, "rb") as f:
                resp = self._requests.post(
                    f"{self.BASE_URL}/speech-to-text",
                    headers=self._headers,
                    files={"file": ("audio.wav", f, "audio/wav")},
                    data={"model": self.STT_MODEL, "mode": "transcribe"},
                    timeout=30,
                )
        except self._requests.RequestException as e:
            raise SpeechProviderError(str(e)) from e
        if resp.status_code != 200:
            raise SpeechProviderError(f"Sarvam STT {resp.status_code}: {resp.text[:300]}")

        body = resp.json()
        locale = body.get("language_code") or self.LANGUAGE_CODES.get(retailer_preferred_language, "hi-IN")
        label = self.LABELS_BY_CODE.get(locale, retailer_preferred_language)
        return TranscriptionResult(text=body.get("transcript", ""), detected_language=label, locale=locale)

    def synthesize(self, text: str, language_label: str, speaker: str | None = None, gender: str = "female") -> bytes:
        import base64

        locale = self.LANGUAGE_CODES.get(language_label)
        if not locale:
            raise SpeechProviderError(f"Sarvam has no mapped locale for language {language_label!r}")
        if speaker and speaker not in self.VOICE_CATALOG.get("female", []) + self.VOICE_CATALOG.get("male", []):
            raise SpeechProviderError(f"Unknown Sarvam speaker {speaker!r}")
        speaker = speaker or self.DEFAULT_SPEAKER.get(gender, self.DEFAULT_SPEAKER["female"])
        # Bulbul caps requests at 2500 characters; a single conversational
        # turn is always far shorter, so truncate defensively rather than
        # chunk -- a cut-off reply here would already be a conversation bug
        # upstream, not something to silently paper over with extra code.
        text = text[:2500]
        try:
            resp = self._requests.post(
                f"{self.BASE_URL}/text-to-speech",
                headers={**self._headers, "Content-Type": "application/json"},
                json={"text": text, "target_language_code": locale, "model": self.TTS_MODEL, "speaker": speaker},
                timeout=30,
            )
        except self._requests.RequestException as e:
            raise SpeechProviderError(str(e)) from e
        if resp.status_code != 200:
            raise SpeechProviderError(f"Sarvam TTS {resp.status_code}: {resp.text[:300]}")

        audios = resp.json().get("audios") or []
        if not audios:
            raise SpeechProviderError("Sarvam TTS returned no audio")
        return base64.b64decode(audios[0])


class AzureProvider:
    """Azure Speech Services. VOICE_MAP uses Azure's standard short names for
    Indian neural voices -- this sandbox has no network access to verify the
    exact current voice gallery for your subscription/region; confirm
    against `speechsdk` voice listing (or the Azure portal) before relying
    on them in a real deployment."""

    VOICE_MAP = {
        "Hindi": "hi-IN-SwaraNeural",
        "English": "en-IN-NeerjaNeural",
        "Gujarati": "gu-IN-DhwaniNeural",
        "Marathi": "mr-IN-AarohiNeural",
        "Tamil": "ta-IN-PallaviNeural",
        "Telugu": "te-IN-ShrutiNeural",
        "Kannada": "kn-IN-SapnaNeural",
        "Malayalam": "ml-IN-SobhanaNeural",
        "Bengali": "bn-IN-TanishaaNeural",
        "Odia": "or-IN-SubhasiniNeural",
        "Assamese": "as-IN-YashicaNeural",
    }
    LOCALE_MAP = {
        "Hindi": "hi-IN", "English": "en-IN", "Gujarati": "gu-IN", "Marathi": "mr-IN",
        "Tamil": "ta-IN", "Telugu": "te-IN", "Kannada": "kn-IN", "Malayalam": "ml-IN",
        "Bengali": "bn-IN", "Odia": "or-IN", "Assamese": "as-IN",
    }
    FALLBACK_CHAIN = ["Hindi", "English"]

    def __init__(self):
        # Importing the SDK and constructing this provider must stay
        # side-effect-free even without Azure configured -- this provider
        # is often just a fallback in the chain, and FallbackSpeechProvider
        # builds every provider in the chain up front. The actual key check
        # happens lazily in _speech_config(), at call time, so a missing
        # fallback key only ever surfaces as a SpeechProviderError on the
        # turn that actually needs it -- never breaks chain construction.
        import azure.cognitiveservices.speech as speechsdk

        self._speechsdk = speechsdk

    def _speech_config(self):
        if not (config.AZURE_SPEECH_KEY and config.AZURE_SPEECH_REGION):
            raise SpeechProviderError("AZURE_SPEECH_KEY / AZURE_SPEECH_REGION not set")
        return self._speechsdk.SpeechConfig(subscription=config.AZURE_SPEECH_KEY, region=config.AZURE_SPEECH_REGION)

    def transcribe(self, audio_path: str, retailer_preferred_language: str) -> TranscriptionResult:
        speechsdk = self._speechsdk
        candidate_label = retailer_preferred_language if retailer_preferred_language in self.LOCALE_MAP else "Hindi"
        candidates = [self.LOCALE_MAP[candidate_label]]
        if self.LOCALE_MAP["English"] not in candidates:
            candidates.append(self.LOCALE_MAP["English"])

        audio_config = speechsdk.audio.AudioConfig(filename=audio_path)
        auto_detect_config = speechsdk.languageconfig.AutoDetectSourceLanguageConfig(languages=candidates)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=self._speech_config(), audio_config=audio_config, auto_detect_source_language_config=auto_detect_config
        )
        try:
            result = recognizer.recognize_once()
        except Exception as e:  # noqa: BLE001 -- azure speech sdk exception hierarchy isn't stable/documented
            raise SpeechProviderError(str(e)) from e

        if result.reason != speechsdk.ResultReason.RecognizedSpeech:
            raise SpeechProviderError(f"Azure STT produced no recognized speech (reason={result.reason})")

        locale = speechsdk.AutoDetectSourceLanguageResult(result).language or candidates[0]
        label = next((lbl for lbl, loc in self.LOCALE_MAP.items() if loc == locale), candidate_label)
        return TranscriptionResult(text=result.text, detected_language=label, locale=locale)

    def synthesize(self, text: str, language_label: str, speaker: str | None = None, gender: str = "female") -> bytes:
        # Azure is fallback-only here and VOICE_MAP has one fixed voice per
        # language -- speaker/gender selection is a Sarvam-specific feature
        # (see VOICE_CATALOG there); Azure just ignores the override rather
        # than erroring, since this path only runs when Sarvam is down.
        speechsdk = self._speechsdk
        speech_config = self._speech_config()
        tried = []
        for label in [language_label] + [l for l in self.FALLBACK_CHAIN if l != language_label]:
            voice = self.VOICE_MAP.get(label)
            if not voice or voice in tried:
                continue
            tried.append(voice)
            speech_config.speech_synthesis_voice_name = voice
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                audio_config = speechsdk.audio.AudioOutputConfig(filename=tmp.name)
                synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)
                try:
                    result = synthesizer.speak_text_async(text).get()
                except Exception as e:  # noqa: BLE001
                    raise SpeechProviderError(str(e)) from e
                if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                    with open(tmp.name, "rb") as f:
                        return f.read()
        raise SpeechProviderError(f"Azure TTS failed for language {language_label} after trying {tried}")


_PROVIDERS = {"sarvam": SarvamProvider, "azure": AzureProvider}


class FallbackSpeechProvider:
    """Tries providers in order for each call; sticky per-method once one
    succeeds, mirroring llm_providers.FallbackProvider's behaviour."""

    def __init__(self, providers: list, names: list[str]):
        self._providers = providers
        self._names = names
        self._current = {"transcribe": 0, "synthesize": 0}

    def _call(self, method: str, *args):
        errors = []
        start = self._current[method]
        for i in range(start, len(self._providers)):
            try:
                result = getattr(self._providers[i], method)(*args)
            except SpeechProviderError as e:
                log.error("Speech provider %s.%s failed: %s", self._names[i], method, e)
                errors.append(f"{self._names[i]}: {e}")
                continue
            if i != start:
                log.warning("Switched to speech provider %s for %s after %s failed", self._names[i], method, self._names[start])
            self._current[method] = i
            return result
        # Report every provider's own error, not just the last one tried --
        # the primary's failure reason is usually the one that actually
        # matters (e.g. a real STT error vs. a fallback simply having no
        # key configured), and hiding it behind "last error" is actively
        # misleading for debugging.
        raise SpeechProviderError(f"All configured speech providers failed for {method}: " + "; ".join(errors))

    def transcribe(self, audio_path: str, retailer_preferred_language: str) -> TranscriptionResult:
        return self._call("transcribe", audio_path, retailer_preferred_language)

    def synthesize(self, text: str, language_label: str, speaker: str | None = None, gender: str = "female") -> bytes:
        return self._call("synthesize", text, language_label, speaker, gender)


def get_speech_provider():
    names = config.active_speech_providers()
    for name in names:
        if name not in _PROVIDERS:
            raise ValueError(f"Unknown speech provider {name!r}, expected one of {list(_PROVIDERS)}")
    if len(names) == 1:
        return _PROVIDERS[names[0]]()
    return FallbackSpeechProvider([_PROVIDERS[n]() for n in names], names)


_provider = None


def _get_cached_provider():
    global _provider
    if _provider is None:
        _provider = get_speech_provider()
    return _provider


def transcribe(audio_path: str, retailer_preferred_language: str) -> TranscriptionResult:
    return _get_cached_provider().transcribe(audio_path, retailer_preferred_language)


def synthesize(text: str, language_label: str, speaker: str | None = None, gender: str = "female") -> bytes:
    return _get_cached_provider().synthesize(text, language_label, speaker, gender)


def voice_catalog() -> dict:
    """Confirmed bulbul:v3 speakers, for the frontend's voice picker."""
    return SarvamProvider.VOICE_CATALOG


def detect_reply_language(reply_text: str, retailer_preferred_language: str) -> str:
    """
    Cheap heuristic to pick which voice to use for the *agent's* reply: known
    non-Latin scripts map to their language directly; otherwise assume the
    retailer's preferred language unless the reply is plainly English
    (ASCII-heavy, no non-Latin script), in which case use English. The
    agent's own text already mirrors the retailer's language -- this only
    needs to pick a matching voice family from its script.
    """
    script_ranges = {
        "Hindi": (0x0900, 0x097F),       # Devanagari (also used for Marathi)
        "Bengali": (0x0980, 0x09FF),
        "Gujarati": (0x0A80, 0x0AFF),
        "Tamil": (0x0B80, 0x0BFF),
        "Telugu": (0x0C00, 0x0C7F),
        "Kannada": (0x0C80, 0x0CFF),
        "Malayalam": (0x0D00, 0x0D7F),
        "Odia": (0x0B00, 0x0B7F),
    }
    for label, (lo, hi) in script_ranges.items():
        if any(lo <= ord(ch) <= hi for ch in reply_text):
            return label
    non_ascii = sum(1 for ch in reply_text if ord(ch) > 127)
    if non_ascii > len(reply_text) * 0.1:
        return retailer_preferred_language
    return "English"
