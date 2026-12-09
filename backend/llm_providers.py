"""
Provider-agnostic LLM calling layer, backed by LiteLLM.

LiteLLM normalizes every backend it supports (Anthropic, Groq, Gemini,
Sarvam, any generic OpenAI-compatible endpoint, ...) to one OpenAI-shaped
request/response, so this file needs only one provider class instead of a
hand-written one per vendor SDK -- see config.MODEL_REGISTRY for the list
of models this can route to, and get_provider() below for picking one
(including per-call, e.g. a model chosen from the frontend's dropdown)
without restarting the server or touching env vars.

The agent's conversation log is kept in a neutral event format (see
agent.CallSession.events) so swapping which model is "the brain" doesn't
touch agent.py's business logic.

Neutral event shapes:
  {"type": "user_text", "text": str}
  {"type": "assistant_text", "text": str}
  {"type": "tool_call", "id": str, "name": str, "input": dict}
  {"type": "tool_result", "id": str, "name": str, "output": Any}

A provider's `complete_turn` takes (system_prompt, events, tool_specs) and
returns either {"final_text": str} when the model is done, or
{"tool_calls": [{"id", "name", "input"}, ...]} when it wants to call tools.
"""
import json
from typing import Any

import litellm

from . import config

log = config.get_logger(__name__)

# LiteLLM prints its own retry/fallback chatter at INFO; this app already
# logs the outcome (see FallbackProvider below), so keep it quiet.
litellm.suppress_debug_info = True


def to_openai_tool_specs(anthropic_tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in anthropic_tools
    ]


def _to_openai_messages(system_prompt: str, events: list[dict]) -> list[dict]:
    """One neutral-event-log -> OpenAI-chat-messages translation for every
    model, since litellm accepts (and normalizes onward to whichever
    backend) only this one shape -- no more per-vendor message builder."""
    messages = [{"role": "system", "content": system_prompt}]
    pending_tool_calls = []

    def flush_tool_calls():
        nonlocal pending_tool_calls
        if pending_tool_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": pending_tool_calls})
            pending_tool_calls = []

    for e in events:
        if e["type"] == "user_text":
            flush_tool_calls()
            messages.append({"role": "user", "content": e["text"]})
        elif e["type"] == "assistant_text":
            flush_tool_calls()
            messages.append({"role": "assistant", "content": e["text"]})
        elif e["type"] == "tool_call":
            pending_tool_calls.append(
                {
                    "id": e["id"],
                    "type": "function",
                    "function": {"name": e["name"], "arguments": json.dumps(e["input"], default=str)},
                }
            )
        elif e["type"] == "tool_result":
            flush_tool_calls()
            messages.append({"role": "tool", "tool_call_id": e["id"], "content": json.dumps(e["output"], default=str)})
    flush_tool_calls()
    return messages


class LLMCallError(Exception):
    """Raised for any provider's API failure, normalized so agent.py doesn't
    need to know which backend (or which backend's SDK exception type) is
    actually behind the call."""


class LiteLLMProvider:
    """Routes a conversational turn through litellm to whichever model
    `registry_key` names in config.MODEL_REGISTRY."""

    def __init__(self, registry_key: str):
        entry = config.MODEL_REGISTRY.get(registry_key)
        if entry is None:
            raise ValueError(f"Unknown LLM provider {registry_key!r}, expected one of {list(config.MODEL_REGISTRY)}")
        self.registry_key = registry_key
        self.model = entry["model"]
        self.price_model = entry["price_model"]
        self.api_key = entry.get("api_key")
        self.api_base = entry.get("api_base")

    def complete_turn(self, system_prompt: str, events: list[dict], tool_specs: list[dict]) -> dict:
        try:
            response = litellm.completion(
                model=self.model,
                messages=_to_openai_messages(system_prompt, events),
                tools=to_openai_tool_specs(tool_specs),
                tool_choice="auto",
                # 4096, not the old Anthropic-only default of 1024: a reasoning
                # model (e.g. sarvam-105b) can spend most of its budget on
                # hidden reasoning tokens before emitting any visible content --
                # measured live, this caused intermittent EMPTY final replies
                # with the smaller budget (reasoning alone sometimes ran
                # 1000+ tokens). Still required explicitly for Anthropic
                # (no default); every other backend just gets more headroom.
                max_tokens=4096,
                api_key=self.api_key,
                api_base=self.api_base,
            )
        except Exception as e:  # noqa: BLE001 -- litellm normalizes provider errors but keeps raising per-backend subclasses
            raise LLMCallError(str(e)) from e

        usage = {
            "model": self.price_model,
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,
            "output_tokens": response.usage.completion_tokens if response.usage else 0,
        }
        message = response.choices[0].message
        if message.tool_calls:
            return {
                "tool_calls": [
                    {"id": tc.id, "name": tc.function.name, "input": json.loads(tc.function.arguments or "{}")}
                    for tc in message.tool_calls
                ],
                "usage": usage,
            }
        return {"final_text": message.content or "", "usage": usage}


class FallbackProvider:
    """Tries providers in order; once one succeeds, sticks with it for the
    rest of the call instead of re-attempting earlier (failed) providers on
    every turn. A real deployment would add health checks / a time-boxed
    circuit breaker to retry the primary later -- see docs/ roadmap."""

    def __init__(self, providers: list, names: list[str]):
        self._providers = providers
        self._names = names
        self._current = 0

    def complete_turn(self, system_prompt: str, events: list[dict], tool_specs: list[dict]) -> dict:
        errors = []
        start = self._current
        for i in range(start, len(self._providers)):
            try:
                result = self._providers[i].complete_turn(system_prompt, events, tool_specs)
            except LLMCallError as e:
                log.error("LLM provider %s failed: %s", self._names[i], e)
                errors.append(f"{self._names[i]}: {e}")
                continue
            if i != start:
                log.warning("Switched to LLM provider %s after %s failed", self._names[i], self._names[start])
            self._current = i
            return result
        # Report every provider's own error, not just the last one tried --
        # the primary's failure reason is usually the one that actually
        # matters for debugging, and hiding it behind "last error" (e.g. a
        # fallback simply having no key configured) is actively misleading.
        raise LLMCallError(f"All configured LLM providers failed: " + "; ".join(errors))


def get_provider(preferred: str | None = None):
    """Build the configured provider chain, optionally reordered so
    `preferred` (e.g. a per-call model choice from the frontend) runs first
    -- the rest of the configured chain still applies as fallback behind it,
    same sticky-failover behaviour as the default chain."""
    names = config.LLM_PROVIDER_CHAIN or [config.LLM_PROVIDER]
    for name in names:
        if name not in config.MODEL_REGISTRY:
            raise ValueError(f"Unknown LLM provider {name!r}, expected one of {list(config.MODEL_REGISTRY)}")
    if preferred:
        if preferred not in config.MODEL_REGISTRY:
            raise ValueError(f"Unknown LLM provider {preferred!r}, expected one of {list(config.MODEL_REGISTRY)}")
        names = [preferred] + [n for n in names if n != preferred]
    if len(names) == 1:
        return LiteLLMProvider(names[0])
    return FallbackProvider([LiteLLMProvider(n) for n in names], names)
