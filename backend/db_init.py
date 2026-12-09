"""
Builds data/marico.db (SQLite) from the data/Marico_Synthetic_Data.xlsx workbook.
Re-run any time the source workbook changes: python -m backend.db_init
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
XLSX_PATH = ROOT / "data" / "Marico_Synthetic_Data.xlsx"
DB_PATH = ROOT / "data" / "marico.db"

SHEET_TO_TABLE = {
    "Retailer_Master": "retailers",
    "Product_Master": "products",
    "Purchase_History": "purchase_history",
    "Distributor_Inventory": "inventory",
    "Retailer_Preferences": "preferences",
    "Call_Scenarios": "scenarios",
}


def build():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        for sheet, table in SHEET_TO_TABLE.items():
            df = pd.read_excel(XLSX_PATH, sheet_name=sheet)
            df.to_sql(table, conn, if_exists="replace", index=False)
            print(f"  loaded {sheet} -> {table} ({len(df)} rows)")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_purchase_retailer ON purchase_history(Retailer_ID)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_purchase_sku ON purchase_history(SKU_ID)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_inventory_dist_sku ON inventory(Distributor_ID, SKU_ID)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                retailer_id TEXT,
                distributor_id TEXT,
                items_json TEXT,
                order_value_inr REAL,
                confirmation_status TEXT,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS call_events (
                event_id TEXT PRIMARY KEY,
                retailer_id TEXT,
                event_type TEXT,
                detail TEXT,
                created_at TEXT
            )
        """)
        conn.commit()
    finally:
        conn.close()
    print(f"Built {DB_PATH}")


if __name__ == "__main__":
    build()
