"""End-to-end checks. Results from the DuckDB pipeline are compared with an independent pandas calculation
made straight from the raw CSV files.

    pytest -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
sys.path.insert(0, str(ROOT / "tools"))

import make_sample_data                                  # noqa: E402
from pipeline import bronze, silver, gold, config        # noqa: E402

N = 3000


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    make_sample_data.main(raw, N, seed=7)
    con = config.connect(tmp_path_factory.mktemp("db") / "test.duckdb")
    bronze.run(con, raw)
    silver.run(con)
    gold.run(con)
    return con, raw


def raw_orders(raw):
    o = pd.read_csv(raw / "olist_orders_dataset.csv").drop_duplicates("order_id")
    for c in ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]:
        o[c] = pd.to_datetime(o[c], errors="coerce")
    return o


def q(con, sql):
    return con.execute(sql).fetchall()[0][0]


def test_bronze_keeps_every_raw_row(env):
    con, raw = env
    assert q(con, "select count(*) from bronze_orders") == len(pd.read_csv(raw / "olist_orders_dataset.csv"))


def test_silver_removes_duplicates_and_bad_values(env):
    con, raw = env
    o = raw_orders(raw)
    assert q(con, "select count(*) from silver_orders") == len(o)
    assert q(con, "select count(distinct order_id) from silver_orders") == len(o)
    # the planted corrupt purchase date becomes NULL and is caught by a data-quality check
    assert q(con, "select rows_failed from silver_dq_results where check_name = 'purchase_ts is not null'") == 1
    # the planted out-of-Brazil geolocation point is dropped
    assert q(con, "select count(*) from silver_geolocation where zip_prefix = '99999'") == 0


def test_text_is_standardised(env):
    con, _ = env
    assert q(con, "select count(*) from silver_customers where state <> upper(state)") == 0
    assert q(con, "select count(*) from silver_customers where city <> 'Sao Paulo'") == 0
    assert q(con, "select category from silver_products where category_pt = 'pc_gamer' limit 1") == "pc_gamer"


def test_fact_tables_do_not_duplicate_rows(env):
    con, _ = env
    assert q(con, "select count(*) from gold_fact_orders") == q(con, "select count(*) from silver_orders")
    assert q(con, "select count(*) from gold_fact_order_items") == q(con, "select count(*) from silver_order_items")
    assert q(con, "select count(*) - count(distinct order_id) from gold_fact_orders") == 0


def test_revenue_matches_independent_pandas(env):
    con, raw = env
    o = raw_orders(raw)
    items = pd.read_csv(raw / "olist_order_items_dataset.csv").drop_duplicates(["order_id", "order_item_id"])
    df = items.merge(o, on="order_id")
    df = df[~df.order_status.isin(["canceled", "unavailable"])]
    expected_all = round(df.price.sum(), 2)
    # monthly revenue needs a purchase date, so the order with the corrupt date is the only one left out
    expected_dated = round(df[df.order_purchase_timestamp.notna()].price.sum(), 2)
    assert float(q(con, "select sum(revenue) from gold_agg_monthly_revenue")) == pytest.approx(expected_dated, abs=0.01)
    assert float(q(con, "select sum(revenue) from gold_agg_state_revenue")) == pytest.approx(expected_all, abs=0.01)
    assert float(q(con, "select sum(revenue) from gold_agg_category_revenue")) == pytest.approx(expected_all, abs=0.01)


def test_late_rate_matches_independent_pandas(env):
    con, raw = env
    o = raw_orders(raw)
    d = o[~o.order_status.isin(["canceled", "unavailable"]) & o.order_delivered_customer_date.notna()]
    late = (d.order_delivered_customer_date.dt.normalize() > d.order_estimated_delivery_date.dt.normalize()).sum()
    got_n = q(con, "select sum(delivered_orders) from gold_agg_delivery_by_state")
    got_late = q(con, "select sum(late_orders) from gold_agg_delivery_by_state")
    assert (got_n, got_late) == (len(d), late)


def test_repeat_customers_match_independent_pandas(env):
    con, raw = env
    o = raw_orders(raw)
    c = pd.read_csv(raw / "olist_customers_dataset.csv")
    v = o[~o.order_status.isin(["canceled", "unavailable"])].merge(c, on="customer_id")
    per = v.groupby("customer_unique_id").size()
    assert q(con, "select customers from gold_agg_repeat_customers") == len(per)
    assert q(con, "select repeat_customers from gold_agg_repeat_customers") == (per > 1).sum()


def test_review_buckets_cover_every_scored_delivery(env):
    con, _ = env
    expected = q(con, """select count(*) from gold_fact_orders
                         where order_status not in ('canceled','unavailable')
                           and is_late is not null and review_score is not null""")
    assert q(con, "select sum(orders) from gold_agg_review_by_delivery") == expected


def test_seller_concentration_ends_at_100_percent(env):
    con, _ = env
    assert float(q(con, "select max(cum_share_pct) from gold_agg_seller_concentration")) == pytest.approx(100.0, abs=0.1)
