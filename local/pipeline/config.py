"""Paths and the DuckDB connection shared by every step."""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "olist.duckdb"
EXPORT_DIR = ROOT / "data" / "exports"

# Same names as the Databricks project, so the SQL and notebooks are identical: workspace.olist.<table>
CATALOG, SCHEMA = "workspace", "olist"

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def connect(db_path=DB_PATH):
    """Open the project database. Tables live in workspace.olist, just like Unity Catalog on Databricks."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"ATTACH '{Path(db_path).as_posix()}' AS {CATALOG}")
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
    con.execute(f"USE {CATALOG}.{SCHEMA}")
    # DuckDB has no initcap(); this macro matches Spark's behaviour ("sao paulo" -> "Sao Paulo")
    con.execute("""CREATE OR REPLACE TEMP MACRO initcap(s) AS
        array_to_string(list_transform(string_split(lower(trim(s)), ' '), lambda w: upper(w[1:1]) || w[2:]), ' ')""")
    return con


def count(con, table):
    return con.execute(f"SELECT count(*) FROM {table}").fetchall()[0][0]
