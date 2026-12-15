"""Gold: star schema (4 dimensions, 2 facts) and one summary table per business question.

Revenue = sum of item price for orders whose status is not canceled/unavailable.
Delivered orders without a delivery date stay in revenue but are left out of delivery measures.
"""
from .config import count

VALID = "order_status NOT IN ('canceled', 'unavailable')"


def build(con):
    # ---- dimensions -------------------------------------------------------------------------
    con.execute("""CREATE OR REPLACE TABLE gold_dim_customer AS
        SELECT c.customer_id, c.customer_unique_id, c.city, c.state, c.zip_prefix, g.lat, g.lng
        FROM silver_customers c LEFT JOIN silver_geolocation g USING (zip_prefix)""")
    con.execute("""CREATE OR REPLACE TABLE gold_dim_seller AS
        SELECT s.seller_id, s.city, s.state, s.zip_prefix, g.lat, g.lng
        FROM silver_sellers s LEFT JOIN silver_geolocation g USING (zip_prefix)""")
    con.execute("""CREATE OR REPLACE TABLE gold_dim_product AS
        SELECT product_id, category, category_pt, photos_qty, weight_g, length_cm, height_cm, width_cm
        FROM silver_products""")
    con.execute("""CREATE OR REPLACE TABLE gold_dim_date AS
        WITH b AS (SELECT CAST(min(purchase_ts) AS DATE) AS d0, CAST(max(estimated_ts) AS DATE) AS d1 FROM silver_orders)
        SELECT CAST(strftime(d, '%Y%m%d') AS INTEGER) AS date_key, d AS date,
               year(d) AS year, quarter(d) AS quarter, month(d) AS month,
               strftime(d, '%Y-%m') AS year_month, strftime(d, '%B') AS month_name,
               day(d) AS day, strftime(d, '%A') AS day_name, dayofweek(d) IN (0, 6) AS is_weekend
        FROM b, (SELECT CAST(unnest(generate_series((SELECT d0 FROM b), (SELECT d1 FROM b), INTERVAL 1 DAY)) AS DATE) AS d)""")

    # ---- facts ------------------------------------------------------------------------------
    # Items, payments and reviews are reduced to ONE row per order before joining, so nothing is counted twice.
    con.execute("""CREATE OR REPLACE TABLE gold_fact_order_items AS
        WITH lr AS (SELECT order_id, review_score FROM silver_order_reviews
                    QUALIFY row_number() OVER (PARTITION BY order_id
                                               ORDER BY review_created_ts DESC NULLS LAST, review_id) = 1)
        SELECT i.order_id, i.order_item_id, i.product_id, i.seller_id, o.customer_id,
               CAST(strftime(o.purchase_ts, '%Y%m%d') AS INTEGER) AS purchase_date_key,
               o.order_status, i.price, i.freight_value, i.price + i.freight_value AS item_total,
               o.delivery_days, o.delay_days, o.is_late, lr.review_score
        FROM silver_order_items i
        JOIN silver_orders o USING (order_id)
        LEFT JOIN lr USING (order_id)""")

    con.execute("""CREATE OR REPLACE TABLE gold_fact_orders AS
        WITH lr AS (SELECT order_id, review_score FROM silver_order_reviews
                    QUALIFY row_number() OVER (PARTITION BY order_id
                                               ORDER BY review_created_ts DESC NULLS LAST, review_id) = 1),
        ia AS (SELECT order_id, count(*) AS items_count, sum(price) AS items_value, sum(freight_value) AS freight_value
               FROM silver_order_items GROUP BY order_id),
        mt AS (SELECT order_id, payment_type AS main_payment_type FROM silver_order_payments
               QUALIFY row_number() OVER (PARTITION BY order_id
                                          ORDER BY payment_value DESC, payment_sequential) = 1),
        pa AS (SELECT order_id, sum(payment_value) AS payment_value, max(payment_installments) AS max_installments,
                      count(*) AS payment_count FROM silver_order_payments GROUP BY order_id)
        SELECT o.order_id, o.customer_id,
               CAST(strftime(o.purchase_ts, '%Y%m%d') AS INTEGER) AS purchase_date_key,
               o.order_status, ia.items_count, ia.items_value, ia.freight_value,
               pa.payment_value, mt.main_payment_type, pa.max_installments,
               o.delivery_days, o.delay_days, o.is_late, lr.review_score
        FROM silver_orders o
        LEFT JOIN ia USING (order_id) LEFT JOIN pa USING (order_id)
        LEFT JOIN mt USING (order_id) LEFT JOIN lr USING (order_id)""")

    # ---- Q1 monthly revenue and growth ------------------------------------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_monthly_revenue AS
        WITH m AS (SELECT d.year_month, sum(fi.price) AS revenue, sum(fi.freight_value) AS freight,
                          count(DISTINCT fi.order_id) AS orders
                   FROM gold_fact_order_items fi JOIN gold_dim_date d ON d.date_key = fi.purchase_date_key
                   WHERE {VALID} GROUP BY d.year_month)
        SELECT year_month, revenue, freight, orders,
               round(100.0 * (revenue - lag(revenue) OVER (ORDER BY year_month))
                     / lag(revenue) OVER (ORDER BY year_month), 1) AS revenue_growth_pct
        FROM m ORDER BY year_month""")

    # ---- Q2 revenue by category -------------------------------------------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_category_revenue AS
        SELECT p.category, sum(fi.price) AS revenue, count(*) AS items_sold,
               count(DISTINCT fi.order_id) AS orders, round(avg(fi.price), 2) AS avg_price
        FROM gold_fact_order_items fi JOIN gold_dim_product p USING (product_id)
        WHERE {VALID} GROUP BY p.category ORDER BY revenue DESC""")

    # ---- Q3 on-time delivery by customer state ----------------------------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_delivery_by_state AS
        WITH d AS (SELECT fo.*, c.state FROM gold_fact_orders fo JOIN gold_dim_customer c USING (customer_id)
                   WHERE fo.{VALID} AND fo.is_late IS NOT NULL)
        SELECT state, count(*) AS delivered_orders, sum(CASE WHEN is_late THEN 1 ELSE 0 END) AS late_orders,
               round(avg(delivery_days), 1) AS avg_delivery_days,
               round(avg(CASE WHEN is_late THEN delay_days END), 1) AS avg_days_late_when_late,
               round(100.0 * (1 - sum(CASE WHEN is_late THEN 1 ELSE 0 END)::DOUBLE / count(*)), 1) AS on_time_pct
        FROM d GROUP BY state ORDER BY delivered_orders DESC""")

    # ---- Q4 review score by delivery lateness -----------------------------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_review_by_delivery AS
        SELECT CASE WHEN delay_days <= 0 THEN '1 On time or early'
                    WHEN delay_days <= 3 THEN '2 Late 1-3 days'
                    WHEN delay_days <= 7 THEN '3 Late 4-7 days'
                    ELSE '4 Late more than 7 days' END AS delivery_bucket,
               count(*) AS orders, round(avg(review_score), 2) AS avg_review_score,
               round(100.0 * avg(CAST(review_score <= 2 AS INTEGER)), 1) AS pct_low_scores_1_2
        FROM gold_fact_orders
        WHERE {VALID} AND is_late IS NOT NULL AND review_score IS NOT NULL
        GROUP BY 1 ORDER BY 1""")

    # ---- Q5 payment mix ---------------------------------------------------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_payment_mix AS
        WITH pm AS (SELECT p.* FROM silver_order_payments p
                    JOIN (SELECT order_id FROM gold_fact_orders WHERE {VALID}) v USING (order_id))
        SELECT payment_type, count(*) AS payments, sum(payment_value) AS value,
               round(avg(payment_installments), 2) AS avg_installments,
               round(100.0 * sum(payment_value) / (SELECT sum(payment_value) FROM pm), 1) AS value_share_pct
        FROM pm GROUP BY payment_type ORDER BY value DESC""")

    # ---- Q6 repeat customers (customer_unique_id is the real person) ------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_repeat_customers AS
        WITH per AS (SELECT c.customer_unique_id, count(*) AS orders
                     FROM gold_fact_orders fo JOIN gold_dim_customer c USING (customer_id)
                     WHERE fo.{VALID} GROUP BY 1)
        SELECT count(*) AS customers, sum(CASE WHEN orders > 1 THEN 1 ELSE 0 END) AS repeat_customers,
               round(100.0 * sum(CASE WHEN orders > 1 THEN 1 ELSE 0 END) / count(*), 1) AS repeat_rate_pct
        FROM per""")

    # ---- Q7 seller concentration (Pareto) ---------------------------------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_seller_concentration AS
        WITH sr AS (SELECT seller_id, sum(price) AS revenue, count(DISTINCT order_id) AS orders
                    FROM gold_fact_order_items WHERE {VALID} GROUP BY seller_id),
        r AS (SELECT *, row_number() OVER (ORDER BY revenue DESC, seller_id) AS rank,
                     sum(revenue) OVER (ORDER BY revenue DESC, seller_id
                                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_revenue
              FROM sr)
        SELECT seller_id, revenue, orders, rank, cum_revenue,
               round(100.0 * cum_revenue / (SELECT sum(revenue) FROM sr), 1) AS cum_share_pct,
               round(100.0 * rank / (SELECT count(*) FROM sr), 1) AS seller_pct_rank
        FROM r""")

    # ---- Q8 revenue and freight burden by state ---------------------------------------------
    con.execute(f"""CREATE OR REPLACE TABLE gold_agg_state_revenue AS
        SELECT c.state, sum(fi.price) AS revenue, sum(fi.freight_value) AS freight,
               count(DISTINCT fi.order_id) AS orders,
               round(100.0 * sum(fi.freight_value) / sum(fi.price), 1) AS freight_pct_of_price
        FROM gold_fact_order_items fi JOIN gold_dim_customer c USING (customer_id)
        WHERE fi.{VALID} GROUP BY c.state ORDER BY revenue DESC""")

    for t in ["dim_customer", "dim_seller", "dim_product", "dim_date", "fact_order_items", "fact_orders",
              "agg_monthly_revenue", "agg_category_revenue", "agg_delivery_by_state", "agg_review_by_delivery",
              "agg_payment_mix", "agg_repeat_customers", "agg_seller_concentration", "agg_state_revenue"]:
        print(f"gold_{t}: {count(con, 'gold_' + t):,} rows")


def run(con):
    build(con)
