"""
MCP server exposing the same tool-dispatch layer (tools.py) that the LLM
agent drives internally, over the Streamable HTTP transport -- so any MCP
client (Claude Desktop, the MCP Inspector, a human supervisor's own agent)
can inspect or act on an in-flight call alongside the agent itself, against
the identical business rules (tools.py is the single place those rules are
enforced; see its docstring).

Guardrails, concretely:
  - Every tool call is recorded as an observability span ("mcp_tool_call"),
    tagged by the caller ("mcp") so a trace shows whether a given action on
    a call came from the autonomous agent or an external MCP client.
  - Every tool in tools.SENSITIVE_TOOLS (confirm_order, escalate_to_human,
    set_do_not_call -- effects that are either hard to reverse or alter the
    retailer relationship) is gated behind a real MCP elicitation: the
    _GuardrailMiddleware below pauses the call and asks the connected
    client's human operator to approve/decline before tools.execute_tool
    ever runs. A client that can't answer the elicitation (no human in the
    loop attached) fails CLOSED -- the action is blocked, not silently
    allowed -- see _request_human_approval.

Mounted into the same FastAPI process as the REST API (see main.py) and
sharing session_store.SESSIONS, so an MCP client addresses the exact same
in-flight CallSession the browser demo or a live Twilio call is using, by
the session_id each surfaces.
"""
import json
from typing import Any

from pydantic import BaseModel, Field

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext, ServerMiddleware
from mcp.server.elicitation import AcceptedElicitation, elicit_with_validation
from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, TextContent

from . import config, observability, tools
from .session_store import SESSIONS

log = config.get_logger(__name__)


class ApprovalDecision(BaseModel):
    approve: bool = Field(description="True to allow this tool call to execute, False to block it")
    note: str = Field(default="", description="Optional reason, recorded on the call's audit trail")


async def _request_human_approval(ctx: ServerRequestContext[Any, Any], tool_name: str, args: dict) -> tuple[bool, str]:
    """Blocks on a real MCP elicitation round-trip to the connected client.
    Fails CLOSED: any outcome other than an explicit accept-with-approve=True
    is treated as declined, including a client that cannot elicit at all."""
    try:
        result = await elicit_with_validation(
            session=ctx.session,
            message=(
                f"Human approval required to run '{tool_name}' with arguments "
                f"{json.dumps({k: v for k, v in args.items() if k != 'session_id'})}. Approve?"
            ),
            schema=ApprovalDecision,
            related_request_id=ctx.request_id,
        )
    except Exception as e:
        log.warning("Elicitation failed for %s -- blocking (fail closed): %s", tool_name, e)
        return False, f"elicitation_unavailable: {e}"
    if isinstance(result, AcceptedElicitation):
        return bool(result.data.approve), result.data.note
    return False, f"human_{type(result).__name__}"


class GuardrailMiddleware(ServerMiddleware[Any]):
    """Observability + human-in-the-loop gate, applied uniformly to every
    tool call regardless of which of the tools registered below it is."""

    async def __call__(self, ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> HandlerResult:
        if ctx.method != "tools/call" or not ctx.params:
            return await call_next(ctx)

        name = ctx.params.get("name")
        args = dict(ctx.params.get("arguments") or {})
        session_id = args.get("session_id", "unknown-session")

        with observability.span("mcp_tool_call", session_id, caller="mcp", tool=name, input=args) as sp:
            if name in tools.SENSITIVE_TOOLS:
                approved, note = await _request_human_approval(ctx, name, args)
                sp.set_tag("human_approval", approved)
                sp.set_tag("human_note", note)
                if not approved:
                    sp.set_result({"blocked": True, "reason": note})
                    return CallToolResult(
                        content=[TextContent(
                            type="text",
                            text=json.dumps({"error": "blocked_by_human_reviewer", "tool": name, "reason": note}),
                        )],
                        is_error=True,
                    )
            result = await call_next(ctx)
            sp.set_result(_result_summary(result))
            return result


def _result_summary(result: Any) -> Any:
    if isinstance(result, CallToolResult):
        return {"is_error": result.is_error, "content": [getattr(c, "text", str(c)) for c in result.content]}
    return result


def _session_or_error(session_id: str):
    # SESSIONS stores the MaricoCallAgent (keyed by session_id); tools.py's
    # execute_tool operates on its CallSession (agent.session), same as
    # agent.py's own _execute_tool delegation does.
    agent = SESSIONS.get(session_id)
    if agent is None:
        return None, {"error": f"no active call session {session_id!r}"}
    return agent.session, None


mcp = MCPServer(
    name="marico-telecalling",
    title="Marico AI Telecalling Tools",
    instructions=(
        "Tools for acting on an in-flight Marico retailer call. Every tool takes the "
        "session_id returned by the call's /api/call/start (or /api/call/dial) response. "
        "confirm_order, escalate_to_human and set_do_not_call require human approval."
    ),
    middleware=[GuardrailMiddleware()],
)


@mcp.tool()
def get_purchase_history(session_id: str) -> Any:
    """Get this retailer's full purchase history (past SKUs, quantities, frequency)."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "get_purchase_history", {})


@mcp.tool()
def recommend_products(session_id: str) -> Any:
    """Ranked products this retailer is likely to want to reorder, with coarse stock status (no exact unit counts -- see check_stock)."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "recommend_products", {})


@mcp.tool()
def search_products(session_id: str, query: str) -> Any:
    """Search the product catalogue by brand, product name, or category, e.g. 'Parachute' or 'Saffola Gold'."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "search_products", {"query": query})


@mcp.tool()
def check_stock(session_id: str, sku_id: str) -> Any:
    """Exact available stock and status for one SKU at this retailer's mapped distributor, e.g. sku_id='P006'."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "check_stock", {"sku_id": sku_id})


@mcp.tool()
def add_order_item(session_id: str, sku_id: str, quantity: int) -> Any:
    """Add a line item to the draft order; rejected if quantity exceeds available stock."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "add_order_item", {"sku_id": sku_id, "quantity": quantity})


@mcp.tool()
def update_order_item(session_id: str, sku_id: str, quantity: int) -> Any:
    """Change the quantity of an existing draft order line; quantity=0 removes it."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "update_order_item", {"sku_id": sku_id, "quantity": quantity})


@mcp.tool()
def view_draft_order(session_id: str) -> Any:
    """The current draft order: lines, quantities, computed value."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "view_draft_order", {})


@mcp.tool()
def confirm_order(session_id: str) -> Any:
    """Finalise the draft order. SENSITIVE -- requires human approval via MCP elicitation."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "confirm_order", {})


@mcp.tool()
def record_callback(session_id: str, preferred_window: str, reason: str = "") -> Any:
    """Record that the retailer wants to be called back instead of completing an order now."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "record_callback", {"preferred_window": preferred_window, "reason": reason})


@mcp.tool()
def log_complaint(session_id: str, description: str) -> Any:
    """Record a complaint the retailer raises so it is tracked."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "log_complaint", {"description": description})


@mcp.tool()
def escalate_to_human(session_id: str, reason: str) -> Any:
    """Flag this call for a human sales rep to follow up. SENSITIVE -- requires human approval via MCP elicitation."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "escalate_to_human", {"reason": reason})


@mcp.tool()
def set_do_not_call(session_id: str) -> Any:
    """Flag this retailer as do-not-call. SENSITIVE -- requires human approval via MCP elicitation."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "set_do_not_call", {})


@mcp.tool()
def log_event(session_id: str, event_type: str, detail: str) -> Any:
    """Log a miscellaneous call event, e.g. event_type='wrong_person' or 'market_insight'."""
    session, err = _session_or_error(session_id)
    return err or tools.execute_tool(session, "log_event", {"event_type": event_type, "detail": detail})


@mcp.tool()
def get_trace(session_id: str) -> Any:
    """Read the full observability trace (every llm_call/tool_call/tts_call/stt_call event) recorded for this call so far."""
    return observability.read_trace(session_id)


def mount_path() -> str:
    return "/mcp"


def build_asgi_app():
    """Returns the Starlette sub-app to mount at mount_path(), plus its
    lifespan_context -- the caller (main.py) must install the latter on its
    own app.router.lifespan_context, or the MCP session manager never
    starts and every request 500s."""
    asgi_app = mcp.streamable_http_app(streamable_http_path="/")
    return asgi_app, asgi_app.router.lifespan_context
