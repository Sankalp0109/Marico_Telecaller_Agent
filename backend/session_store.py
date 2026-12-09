"""
Pluggable store for in-flight call sessions.

The API process must stay stateless to scale horizontally (see the scaling
roadmap in docs/) -- that means session state can't live in a plain
in-process dict once there's more than one API instance behind a load
balancer, since a retailer's next turn could land on a different instance.
InMemorySessionStore is correct for a single-process prototype; swapping in
a Redis-backed implementation (same interface) is the only change needed to
run multiple API instances. MaricoCallAgent itself holds the Anthropic
client and in-progress tool-call history, which is why this prototype pins
each call to one instance for its duration rather than serializing the
agent -- see docs/B_architecture.md for the production design (serializing
CallSession, not the agent object, into a session store).
"""
from typing import Protocol

from .agent import MaricoCallAgent


class SessionStore(Protocol):
    def get(self, session_id: str) -> MaricoCallAgent | None: ...
    def put(self, session_id: str, agent: MaricoCallAgent) -> None: ...
    def delete(self, session_id: str) -> None: ...


class InMemorySessionStore:
    def __init__(self):
        self._sessions: dict[str, MaricoCallAgent] = {}

    def get(self, session_id: str) -> MaricoCallAgent | None:
        return self._sessions.get(session_id)

    def put(self, session_id: str, agent: MaricoCallAgent) -> None:
        self._sessions[session_id] = agent

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


# Process-wide singleton: main.py's REST endpoints and mcp_server.py's MCP
# tools both need to resolve the same in-flight call by session_id, so they
# share this instance rather than each constructing their own store (which
# would silently 404 every MCP tool call against a call started over REST).
SESSIONS = InMemorySessionStore()
