"""
Direct tests of the tool-dispatch business logic in agent.py, bypassing the
actual Claude API call (MaricoCallAgent.__init__ only constructs an
anthropic.Anthropic client, it doesn't call the network, so this exercises
real code paths without needing ANTHROPIC_API_KEY).

Run (from the repo root): python -m tests.test_logic
"""
from backend import data
from backend.agent import MaricoCallAgent


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def test_stock_cap_enforced():
    print("test_stock_cap_enforced")
    retailers = data.list_retailers()
    # find a retailer/SKU pair with low stock to make the cap meaningful
    target_sku = None
    for r in retailers:
        full = data.get_retailer(r["Retailer_ID"])
        stock = data.get_stock(full["Distributor_ID"], "P006")
        if stock and stock["Available_Stock_Units"] < 50:
            target_sku = ("P006", full, stock)
            break
    assert target_sku, "no low-stock fixture found"
    sku, retailer, stock = target_sku
    agent = MaricoCallAgent(retailer["Retailer_ID"])

    over = agent._execute_tool("add_order_item", {"sku_id": sku, "quantity": stock["Available_Stock_Units"] + 10})
    check("over-stock request rejected", over["accepted"] is False)
    check("rejection reports available stock", over["available_stock_units"] == stock["Available_Stock_Units"])

    within = agent._execute_tool("add_order_item", {"sku_id": sku, "quantity": stock["Available_Stock_Units"]})
    check("exact-available-stock request accepted", within["accepted"] is True)

    cumulative_over = agent._execute_tool("add_order_item", {"sku_id": sku, "quantity": 1})
    check("adding further on top of a full line is rejected", cumulative_over["accepted"] is False)


def test_pricing_uses_billing_price_not_mrp():
    print("test_pricing_uses_billing_price_not_mrp")
    product = data.get_product("P001")
    retailer = data.get_retailer("R001")
    agent = MaricoCallAgent("R001")
    result = agent._execute_tool("add_order_item", {"sku_id": "P001", "quantity": 2})
    expected_value = product["Distributor_Billing_Price_INR"] * 2
    check("order value uses billing price, not MRP", result["order_value_inr"] == expected_value)
    check("MRP is strictly higher than billing price in fixture", product["MRP_INR"] > product["Distributor_Billing_Price_INR"])


def test_confirm_order_writes_record():
    print("test_confirm_order_writes_record")
    agent = MaricoCallAgent("R002")
    # pick any in-stock SKU for this retailer's distributor rather than assuming one
    sku_id = next(
        p["SKU_ID"] for p in [data.get_product(f"P{i:03d}") for i in range(1, 21)]
        if (stock := data.get_stock(agent.session.distributor_id, p["SKU_ID"])) and stock["Available_Stock_Units"] >= 1
    )
    agent._execute_tool("add_order_item", {"sku_id": sku_id, "quantity": 1})
    order = agent._execute_tool("confirm_order", {})
    check("confirmed order has an id", bool(order["order_id"]))
    check("confirmed order carries the retailer", order["retailer_id"] == "R002")
    check("confirmed order status is CONFIRMED", order["confirmation_status"] == "CONFIRMED")
    persisted = data.get_product(sku_id)
    check("order value matches line price", order["order_value_inr"] == persisted["Distributor_Billing_Price_INR"])


def test_update_and_remove_order_item():
    print("test_update_and_remove_order_item")
    agent = MaricoCallAgent("R003")
    agent._execute_tool("add_order_item", {"sku_id": "P002", "quantity": 5})
    updated = agent._execute_tool("update_order_item", {"sku_id": "P002", "quantity": 8})
    check("quantity updates in place", updated["draft_order"][0]["quantity"] == 8)
    removed = agent._execute_tool("update_order_item", {"sku_id": "P002", "quantity": 0})
    check("qty=0 removes the line", len(removed["draft_order"]) == 0)


def test_flags_and_events():
    print("test_flags_and_events")
    agent = MaricoCallAgent("R004")
    agent._execute_tool("record_callback", {"preferred_window": "after 5 PM", "reason": "busy"})
    check("callback flag set", "callback" in agent.session.flags)
    agent._execute_tool("set_do_not_call", {})
    check("do_not_call flag set", agent.session.flags.get("do_not_call") is True)
    agent._execute_tool("log_complaint", {"description": "wrong qty last time"})
    check("complaint flag set", "complaint" in agent.session.flags)
    agent._execute_tool("escalate_to_human", {"reason": "angry retailer"})
    check("escalation flag set", "escalation" in agent.session.flags)


def test_cross_sell_candidates_are_collaborative_not_own_history():
    print("test_cross_sell_candidates_are_collaborative_not_own_history")
    own_skus = {h["SKU_ID"] for h in data.get_purchase_history("R001")}
    candidates = data.cross_sell_candidates("R001")
    check("candidates is non-empty for a retailer with purchase history", len(candidates) > 0)
    check("no candidate is a SKU the retailer already buys", all(c["SKU_ID"] not in own_skus for c in candidates))
    check("no candidate is out of stock", all(c["Available_Stock_Units"] > 0 for c in candidates))
    check("candidates are sorted by confidence, descending", candidates == sorted(candidates, key=lambda c: c["Confidence"], reverse=True))
    check("each candidate names the anchor SKU (one of the retailer's own) that drove it", all(c["Anchor_SKU"] in own_skus for c in candidates))


def test_recommend_products_grounded_in_history():
    print("test_recommend_products_grounded_in_history")
    recs = data.recommend_products("R001")
    history_skus = {h["SKU_ID"] for h in data.get_purchase_history("R001")}
    check("recommendations are a subset of actual purchase history", all(r["SKU_ID"] in history_skus for r in recs))
    check("recommendations include live stock status", all("Available_Stock_Units" in r for r in recs))


if __name__ == "__main__":
    test_stock_cap_enforced()
    test_pricing_uses_billing_price_not_mrp()
    test_confirm_order_writes_record()
    test_update_and_remove_order_item()
    test_flags_and_events()
    test_recommend_products_grounded_in_history()
    test_cross_sell_candidates_are_collaborative_not_own_history()
    print("\nAll logic tests passed.")
