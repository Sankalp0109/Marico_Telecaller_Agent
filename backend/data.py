"""
Data access layer over data/marico.db.
Every function here is a thin, auditable query — the agent tools call these,
never raw SQL, so the business rules (stock cap, billing price, etc.) live in
one place.
"""
import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "marico.db"


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_dict(row) -> Optional[dict]:
    return dict(row) if row else None


def get_retailer(retailer_id: str) -> Optional[dict]:
    with _conn() as c:
        row = c.execute("SELECT * FROM retailers WHERE Retailer_ID = ?", (retailer_id,)).fetchone()
        return _row_to_dict(row)


def find_retailer_by_name(name_fragment: str) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM retailers WHERE Retailer_Name LIKE ?", (f"%{name_fragment}%",)
        ).fetchall()
        return [dict(r) for r in rows]


def set_do_not_call(retailer_id: str) -> None:
    """Persists a retailer's do-not-call request to the preferences row
    itself, not just the call_events log -- next_call_candidates() reads
    Do_Not_Call_Flag from this table to decide who gets called next, so
    without this write the exclusion there never actually takes effect and
    the retailer would get called again."""
    with _conn() as c:
        c.execute("UPDATE preferences SET Do_Not_Call_Flag = 'Yes' WHERE Retailer_ID = ?", (retailer_id,))
        c.commit()


def get_preferences(retailer_id: str) -> Optional[dict]:
    with _conn() as c:
        row = c.execute("SELECT * FROM preferences WHERE Retailer_ID = ?", (retailer_id,)).fetchone()
        return _row_to_dict(row)


def get_purchase_history(retailer_id: str) -> list[dict]:
    """Purchase history for a retailer, newest first, joined with product info."""
    with _conn() as c:
        rows = c.execute(
            """
            SELECT ph.*, p.Brand, p.Product_Name, p.Pack_Size, p.Selling_Unit
            FROM purchase_history ph
            JOIN products p ON p.SKU_ID = ph.SKU_ID
            WHERE ph.Retailer_ID = ?
            ORDER BY ph.Order_Date DESC
            """,
            (retailer_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_product(sku_id: str) -> Optional[dict]:
    with _conn() as c:
        row = c.execute("SELECT * FROM products WHERE SKU_ID = ?", (sku_id,)).fetchone()
        return _row_to_dict(row)


def search_products(query: str) -> list[dict]:
    """Token-AND search across brand, product name, pack size and category,
    so a compound query like "Parachute 500 ml" (brand + pack size in one
    string -- a completely natural way for the agent to ask) still matches.
    A naive single-string LIKE against just Brand/Product_Name/Category
    would miss this (pack size lives in its own column), returning a false
    empty result that can make the agent wrongly claim the product doesn't
    exist -- caught via live testing against scenario CS01."""
    tokens = [t for t in query.split() if t]
    if not tokens:
        return []
    with _conn() as c:
        clause = " AND ".join(
            "(LOWER(Brand) LIKE ? OR LOWER(Product_Name) LIKE ? OR LOWER(Pack_Size) LIKE ? OR LOWER(Category) LIKE ?)"
            for _ in tokens
        )
        params = [p for t in tokens for p in (f"%{t.lower()}%",) * 4]
        rows = c.execute(f"SELECT * FROM products WHERE {clause}", params).fetchall()
        return [dict(r) for r in rows]


def get_stock(distributor_id: str, sku_id: str) -> Optional[dict]:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM inventory WHERE Distributor_ID = ? AND SKU_ID = ?",
            (distributor_id, sku_id),
        ).fetchone()
        return _row_to_dict(row)


def recommend_products(retailer_id: str, limit: int = 5) -> list[dict]:
    """
    Simple, explainable recommendation: SKUs the retailer has bought before,
    ranked by average monthly quantity and recency, enriched with current
    stock at their mapped distributor. Cross-sell hint from preferences is
    surfaced separately by the agent, not guessed here.
    """
    retailer = get_retailer(retailer_id)
    if not retailer:
        return []
    distributor_id = retailer["Distributor_ID"]
    history = get_purchase_history(retailer_id)
    seen = {}
    for h in history:
        sku = h["SKU_ID"]
        if sku not in seen or h["Order_Date"] > seen[sku]["Order_Date"]:
            seen[sku] = h
    ranked = sorted(seen.values(), key=lambda h: h["Average_Monthly_Quantity_Units"], reverse=True)
    out = []
    for h in ranked[:limit]:
        stock = get_stock(distributor_id, h["SKU_ID"])
        out.append(
            {
                "SKU_ID": h["SKU_ID"],
                "Brand": h["Brand"],
                "Product_Name": h["Product_Name"],
                "Pack_Size": h["Pack_Size"],
                "Last_Order_Quantity_Units": h["Last_Order_Quantity_Units"],
                "Average_Monthly_Quantity_Units": h["Average_Monthly_Quantity_Units"],
                "Days_Since_Last_Order": h["Days_Since_Last_Order"],
                "Available_Stock_Units": stock["Available_Stock_Units"] if stock else 0,
                "Stock_Status": stock["Stock_Status"] if stock else "Unknown",
            }
        )
    return out


def cross_sell_candidates(retailer_id: str, limit: int = 3) -> list[dict]:
    """
    Item-item collaborative filtering: for each SKU pair, count how many
    distinct retailers bought both (co-occurrence), and express that as a
    confidence -- P(bought B | bought A) = count(A and B) / count(A) -- so a
    cross-sell suggestion is backed by real cross-retailer purchase
    evidence ("N retailers who buy A also buy B"), not only the one static
    hint in Retailer_Preferences.Cross_Sell_Opportunity. Deliberately
    recomputed from the full purchase_history table on every call rather
    than cached: at this data's scale (100 retailers, 20 SKUs) the full
    pairwise pass is a handful of milliseconds, and recomputing keeps it
    correct immediately as purchase data changes, with no cache
    invalidation logic to get wrong.
    """
    retailer = get_retailer(retailer_id)
    if not retailer:
        return []
    distributor_id = retailer["Distributor_ID"]

    with _conn() as c:
        rows = c.execute("SELECT DISTINCT Retailer_ID, SKU_ID FROM purchase_history").fetchall()
    baskets: dict[str, set[str]] = {}
    for r in rows:
        baskets.setdefault(r["Retailer_ID"], set()).add(r["SKU_ID"])

    own_skus = baskets.get(retailer_id, set())
    if not own_skus:
        return []

    support: dict[str, int] = {}  # SKU -> number of retailers who bought it at all
    co: dict[tuple[str, str], int] = {}  # (A, B) -> number of retailers who bought both, A != B
    for basket in baskets.values():
        for sku in basket:
            support[sku] = support.get(sku, 0) + 1
        for a in basket:
            for b in basket:
                if a != b:
                    co[(a, b)] = co.get((a, b), 0) + 1

    # For each candidate SKU the retailer hasn't bought, keep its best
    # (highest-confidence) anchor among the retailer's own purchased SKUs.
    best: dict[str, dict] = {}
    for (a, b), count in co.items():
        if a not in own_skus or b in own_skus:
            continue
        confidence = count / support[a]
        if b not in best or confidence > best[b]["confidence"]:
            best[b] = {"anchor_sku": a, "support_retailers": count, "confidence": confidence}

    candidates = []
    for sku, info in best.items():
        stock = get_stock(distributor_id, sku)
        if not stock or stock["Available_Stock_Units"] <= 0:
            continue
        product = get_product(sku)
        candidates.append(
            {
                "SKU_ID": sku,
                "Brand": product["Brand"],
                "Product_Name": product["Product_Name"],
                "Pack_Size": product["Pack_Size"],
                "Anchor_SKU": info["anchor_sku"],
                "Support_Retailers": info["support_retailers"],
                "Confidence": round(info["confidence"], 2),
                "Available_Stock_Units": stock["Available_Stock_Units"],
                "Stock_Status": stock["Stock_Status"],
            }
        )
    candidates.sort(key=lambda x: x["Confidence"], reverse=True)
    return candidates[:limit]


def next_call_candidates(limit: int = 10) -> list[dict]:
    """
    Who to call next, implementing the scheduling rule described in
    docs/C_business_logic.md's "When to call a retailer" section as actual
    code rather than only prose: rank retailers by how close they are to
    (or past) their typical reorder cycle -- Days_Since_Last_Order /
    Purchase_Frequency_Days, so a ratio >= ~0.8 means the call is landing
    right before the retailer would naturally run low. Retailers with
    Do_Not_Call_Flag = Yes, or with no purchase history / frequency to
    judge a cycle against, are excluded outright rather than ranked low --
    "don't call" is a hard exclusion, not a point deduction. Still not a
    running scheduler (see roadmap) -- this is the ranking one would use,
    exposed so the demo can show the agent choosing who to call instead of
    an operator always picking manually.
    """
    with _conn() as c:
        rows = c.execute(
            """
            SELECT r.Retailer_ID, r.Retailer_Name, r.City, r.Retailer_Segment,
                   r.Preferred_Language AS Preferred_Language,
                   p.Purchase_Frequency_Days, p.Do_Not_Call_Flag
            FROM retailers r
            JOIN preferences p ON p.Retailer_ID = r.Retailer_ID
            """
        ).fetchall()

    candidates = []
    for row in rows:
        row = dict(row)
        if (row.get("Do_Not_Call_Flag") or "").strip().lower() == "yes":
            continue
        freq = row["Purchase_Frequency_Days"]
        if not freq:
            continue
        history = get_purchase_history(row["Retailer_ID"])
        if not history:
            continue
        days_since = history[0]["Days_Since_Last_Order"]  # newest-first, see get_purchase_history
        candidates.append(
            {
                "Retailer_ID": row["Retailer_ID"],
                "Retailer_Name": row["Retailer_Name"],
                "City": row["City"],
                "Retailer_Segment": row["Retailer_Segment"],
                "Preferred_Language": row["Preferred_Language"],
                "Days_Since_Last_Order": days_since,
                "Purchase_Frequency_Days": freq,
                "Urgency_Ratio": round(days_since / freq, 2),
                "Reason": f"{days_since} days since last order, typical reorder cycle is {freq} days",
            }
        )
    candidates.sort(key=lambda c: c["Urgency_Ratio"], reverse=True)
    return candidates[:limit]


def log_order(retailer_id: str, distributor_id: str, items: list[dict], order_value: float, status: str) -> dict:
    order_id = f"O-{uuid.uuid4().hex[:8].upper()}"
    with _conn() as c:
        c.execute(
            "INSERT INTO orders (order_id, retailer_id, distributor_id, items_json, order_value_inr, confirmation_status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (order_id, retailer_id, distributor_id, json.dumps(items), order_value, status, datetime.utcnow().isoformat()),
        )
        c.commit()
    return {
        "order_id": order_id,
        "retailer_id": retailer_id,
        "distributor_id": distributor_id,
        "items": items,
        "order_value_inr": order_value,
        "confirmation_status": status,
        "created_at": datetime.utcnow().isoformat(),
    }


def list_orders(retailer_id: Optional[str] = None) -> list[dict]:
    """Confirmed orders (newest first), optionally for one retailer --
    items_json already carries product_name/pack_size/quantity/line value
    per line (see CallSession.order_lines in agent.py), so this is the
    "what did they actually buy" view with no extra joins needed."""
    with _conn() as c:
        if retailer_id:
            rows = c.execute(
                "SELECT * FROM orders WHERE retailer_id = ? ORDER BY created_at DESC", (retailer_id,)
            ).fetchall()
        else:
            rows = c.execute("SELECT * FROM orders ORDER BY created_at DESC").fetchall()
    orders = []
    for r in rows:
        d = dict(r)
        d["items"] = json.loads(d.pop("items_json") or "[]")
        orders.append(d)
    return orders


def log_event(retailer_id: str, event_type: str, detail: str) -> dict:
    event_id = f"E-{uuid.uuid4().hex[:8].upper()}"
    with _conn() as c:
        c.execute(
            "INSERT INTO call_events (event_id, retailer_id, event_type, detail, created_at) VALUES (?, ?, ?, ?, ?)",
            (event_id, retailer_id, event_type, detail, datetime.utcnow().isoformat()),
        )
        c.commit()
    return {"event_id": event_id, "retailer_id": retailer_id, "event_type": event_type, "detail": detail}


def list_retailers() -> list[dict]:
    with _conn() as c:
        rows = c.execute("SELECT Retailer_ID, Retailer_Name, City, State, Preferred_Language FROM retailers ORDER BY Retailer_ID").fetchall()
        return [dict(r) for r in rows]


def list_scenarios() -> list[dict]:
    with _conn() as c:
        rows = c.execute("SELECT * FROM scenarios").fetchall()
        return [dict(r) for r in rows]
