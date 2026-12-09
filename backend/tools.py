"""
Shared tool-dispatch layer: the single place business-rule guardrails
(stock cap enforcement, billing-price-not-MRP pricing, order-confirmation
bookkeeping) are enforced. Both the LLM agent (agent.py, via its own
tool-use loop) and the MCP server (mcp_server.py, exposing the same tools
to an external client/human supervisor) call execute_tool() -- so a
guardrail enforced here holds regardless of which caller is driving the
tool, instead of being duplicated (and able to drift out of sync) in two
places.

Kept as plain functions over a CallSession rather than a class: there is
no per-call state here beyond the CallSession itself, which the caller
already owns.
"""
import json
from typing import Any

from . import config, data, observability

log = config.get_logger(__name__)

# Tools whose effects are either hard to reverse (confirm_order writes an
# order record) or end/alter the relationship with the retailer
# (escalate_to_human, set_do_not_call) -- see mcp_server.py's guardrail
# middleware, which requires human sign-off specifically on these when
# called through MCP. Kept here (not duplicated in mcp_server.py) so the
# two stay in sync with whatever actually mutates state below.
SENSITIVE_TOOLS = frozenset({"confirm_order", "escalate_to_human", "set_do_not_call"})


def execute_tool(session, name: str, tool_input: dict) -> Any:
    """Runs one tool call against `session` (a CallSession from agent.py).
    Raises nothing on business-rule rejection -- those are reported back to
    the caller as a normal {"accepted": False, ...} result so an LLM caller
    can react in-conversation; only truly unexpected errors propagate."""
    s = session
    with observability.span("tool_call", s.session_id, retailer_id=s.retailer_id, tool=name, input=tool_input) as sp:
        output = _dispatch(s, name, tool_input)
        sp.set_result(output)
        return output


def _dispatch(s, name: str, tool_input: dict) -> Any:
    if name == "get_purchase_history":
        return data.get_purchase_history(s.retailer_id)
    if name == "recommend_products":
        # Exact Available_Stock_Units is internal distributor data (see
        # agent.py hard rule 1) -- drop it here so the model physically
        # cannot narrate a precise figure while pitching; it still gets the
        # coarse Stock_Status category, and check_stock/add_order_item
        # below are the actual enforcement + narration points for a
        # genuine over-the-limit case.
        return [{k: v for k, v in r.items() if k != "Available_Stock_Units"} for r in data.recommend_products(s.retailer_id)]
    if name == "cross_sell_candidates":
        # Same discipline as recommend_products above (hard rule 1): strip
        # the raw stock figure before it ever reaches the model, leaving
        # only the coarse Stock_Status.
        return [{k: v for k, v in r.items() if k != "Available_Stock_Units"} for r in data.cross_sell_candidates(s.retailer_id)]
    if name == "search_products":
        return data.search_products(tool_input["query"])
    if name == "check_stock":
        stock = data.get_stock(s.distributor_id, tool_input["sku_id"])
        return stock or {"error": "no inventory record for this SKU at this distributor"}
    if name == "add_order_item":
        sku_id, qty = tool_input["sku_id"], int(tool_input["quantity"])
        stock = data.get_stock(s.distributor_id, sku_id)
        available = stock["Available_Stock_Units"] if stock else 0
        existing = s.draft_order.get(sku_id, 0)
        if existing + qty > available:
            return {
                "accepted": False,
                "reason": "exceeds_available_stock",
                "available_stock_units": available,
                "requested_total": existing + qty,
            }
        s.draft_order[sku_id] = existing + qty
        lines, total = s.order_lines()
        return {"accepted": True, "draft_order": lines, "order_value_inr": total}
    if name == "update_order_item":
        sku_id, qty = tool_input["sku_id"], int(tool_input["quantity"])
        if qty <= 0:
            s.draft_order.pop(sku_id, None)
        else:
            stock = data.get_stock(s.distributor_id, sku_id)
            available = stock["Available_Stock_Units"] if stock else 0
            if qty > available:
                return {"accepted": False, "reason": "exceeds_available_stock", "available_stock_units": available}
            s.draft_order[sku_id] = qty
        lines, total = s.order_lines()
        return {"accepted": True, "draft_order": lines, "order_value_inr": total}
    if name == "view_draft_order":
        lines, total = s.order_lines()
        return {"draft_order": lines, "order_value_inr": total}
    if name == "confirm_order":
        lines, total = s.order_lines()
        order = data.log_order(s.retailer_id, s.distributor_id, lines, total, "CONFIRMED")
        s.confirmed_order = order
        return order
    if name == "record_callback":
        s.flags["callback"] = tool_input
        return data.log_event(s.retailer_id, "callback", json.dumps(tool_input))
    if name == "log_complaint":
        s.flags["complaint"] = tool_input["description"]
        return data.log_event(s.retailer_id, "complaint", tool_input["description"])
    if name == "escalate_to_human":
        s.flags["escalation"] = tool_input["reason"]
        return data.log_event(s.retailer_id, "escalation", tool_input["reason"])
    if name == "set_do_not_call":
        s.flags["do_not_call"] = True
        data.set_do_not_call(s.retailer_id)
        return data.log_event(s.retailer_id, "do_not_call", "retailer requested no further calls")
    if name == "log_event":
        s.flags.setdefault("events", []).append(tool_input)
        return data.log_event(s.retailer_id, tool_input["event_type"], tool_input["detail"])
    return {"error": f"unknown tool {name}"}
