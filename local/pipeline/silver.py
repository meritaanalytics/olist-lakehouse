"""Silver: fix types, trim text, remove duplicates, add delivery measures, run data-quality checks."""
from .config import count

TS = "try_cast({c} AS TIMESTAMP)"


def dedupe(select_sql, keys):
    return f"{select_sql} QUALIFY row_number() OVER (PARTITION BY {keys} ORDER BY _ingested_at DESC) = 1"


def build(con):
    # ---- orders -----------------------------------------------------------------------------
    con.execute(f"""
    CREATE OR REPLACE TABLE silver_orders AS
    WITH d AS ({dedupe(f'''
        SELECT trim(order_id) AS order_id, trim(customer_id) AS customer_id,
               lower(trim(order_status)) AS order_status,
               {TS.format(c="order_purchase_timestamp")}      AS purchase_ts,
               {TS.format(c="order_approved_at")}             AS approved_ts,
               {TS.format(c="order_delivered_carrier_date")}  AS carrier_ts,
               {TS.format(c="order_delivered_customer_date")} AS delivered_ts,
               {TS.format(c="order_estimated_delivery_date")} AS estimated_ts,
               _ingested_at
        FROM bronze_orders''', "trim(order_id)")})
    SELECT order_id, customer_id, order_status, purchase_ts, approved_ts, carrier_ts, delivered_ts, estimated_ts,
           round(date_diff('second', purchase_ts, delivered_ts) / 86400.0, 1)               AS delivery_days,
           date_diff('day', CAST(estimated_ts AS DATE), CAST(delivered_ts AS DATE))          AS delay_days,
           CASE WHEN delivered_ts IS NULL THEN NULL
                ELSE date_diff('day', CAST(estimated_ts AS DATE), CAST(delivered_ts AS DATE)) > 0 END AS is_late
    FROM d""")

    # ---- order items, payments, reviews -----------------------------------------------------
    con.execute(f"""
    CREATE OR REPLACE TABLE silver_order_items AS
    WITH d AS ({dedupe(f'''
        SELECT trim(order_id) AS order_id, try_cast(order_item_id AS INTEGER) AS order_item_id,
               trim(product_id) AS product_id, trim(seller_id) AS seller_id,
               {TS.format(c="shipping_limit_date")} AS shipping_limit_ts,
               try_cast(price AS DECIMAL(12,2)) AS price, try_cast(freight_value AS DECIMAL(12,2)) AS freight_value,
               _ingested_at
        FROM bronze_order_items''', "trim(order_id), try_cast(order_item_id AS INTEGER)")})
    SELECT * EXCLUDE (_ingested_at) FROM d""")

    con.execute(f"""
    CREATE OR REPLACE TABLE silver_order_payments AS
    WITH d AS ({dedupe('''
        SELECT trim(order_id) AS order_id, try_cast(payment_sequential AS INTEGER) AS payment_sequential,
               lower(trim(payment_type)) AS payment_type,
               try_cast(payment_installments AS INTEGER) AS payment_installments,
               try_cast(payment_value AS DECIMAL(12,2)) AS payment_value, _ingested_at
        FROM bronze_order_payments''', "trim(order_id), try_cast(payment_sequential AS INTEGER)")})
    SELECT * EXCLUDE (_ingested_at) FROM d""")

    # Some review_ids repeat across orders, so the key is (review_id, order_id)
    con.execute(f"""
    CREATE OR REPLACE TABLE silver_order_reviews AS
    WITH d AS ({dedupe(f'''
        SELECT trim(review_id) AS review_id, trim(order_id) AS order_id,
               try_cast(review_score AS INTEGER) AS review_score,
               trim(review_comment_title) AS review_comment_title,
               trim(review_comment_message) AS review_comment_message,
               {TS.format(c="review_creation_date")} AS review_created_ts,
               {TS.format(c="review_answer_timestamp")} AS review_answered_ts, _ingested_at
        FROM bronze_order_reviews''', "trim(review_id), trim(order_id)")})
    SELECT * EXCLUDE (_ingested_at) FROM d""")

    # ---- customers, sellers, products, geolocation ------------------------------------------
    con.execute(f"""
    CREATE OR REPLACE TABLE silver_customers AS
    WITH d AS ({dedupe('''
        SELECT trim(customer_id) AS customer_id, trim(customer_unique_id) AS customer_unique_id,
               trim(customer_zip_code_prefix) AS zip_prefix, initcap(customer_city) AS city,
               upper(trim(customer_state)) AS state, _ingested_at
        FROM bronze_customers''', "trim(customer_id)")})
    SELECT * EXCLUDE (_ingested_at) FROM d""")

    con.execute(f"""
    CREATE OR REPLACE TABLE silver_sellers AS
    WITH d AS ({dedupe('''
        SELECT trim(seller_id) AS seller_id, trim(seller_zip_code_prefix) AS zip_prefix,
               initcap(seller_city) AS city, upper(trim(seller_state)) AS state, _ingested_at
        FROM bronze_sellers''', "trim(seller_id)")})
    SELECT * EXCLUDE (_ingested_at) FROM d""")

    # The source misspells "length" as "lenght"; we fix the names. English category, else Portuguese, else 'unknown'
    con.execute(f"""
    CREATE OR REPLACE TABLE silver_products AS
    WITH tr AS ({dedupe('''
        SELECT trim(product_category_name) AS category_pt, trim(product_category_name_english) AS category_en,
               _ingested_at FROM bronze_category_translation''', "trim(product_category_name)")}),
    p AS ({dedupe('''
        SELECT trim(product_id) AS product_id, trim(product_category_name) AS category_pt,
               try_cast(product_name_lenght AS INTEGER) AS name_length,
               try_cast(product_description_lenght AS INTEGER) AS description_length,
               try_cast(product_photos_qty AS INTEGER) AS photos_qty,
               try_cast(product_weight_g AS INTEGER) AS weight_g,
               try_cast(product_length_cm AS INTEGER) AS length_cm,
               try_cast(product_height_cm AS INTEGER) AS height_cm,
               try_cast(product_width_cm AS INTEGER) AS width_cm, _ingested_at
        FROM bronze_products''', "trim(product_id)")})
    SELECT p.product_id, p.category_pt, p.name_length, p.description_length, p.photos_qty, p.weight_g,
           p.length_cm, p.height_cm, p.width_cm,
           coalesce(tr.category_en, p.category_pt, 'unknown') AS category
    FROM p LEFT JOIN tr USING (category_pt)""")

    # Many rows per zip prefix -> one row per prefix with the average position, inside Brazil's bounds
    con.execute("""
    CREATE OR REPLACE TABLE silver_geolocation AS
    SELECT trim(geolocation_zip_code_prefix) AS zip_prefix,
           avg(lat) AS lat, avg(lng) AS lng, min(city) AS city, min(state) AS state, count(*) AS points
    FROM (SELECT geolocation_zip_code_prefix,
                 try_cast(geolocation_lat AS DOUBLE) AS lat, try_cast(geolocation_lng AS DOUBLE) AS lng,
                 initcap(geolocation_city) AS city, upper(trim(geolocation_state)) AS state
          FROM bronze_geolocation)
    WHERE lat BETWEEN -34 AND 6 AND lng BETWEEN -74 AND -34
    GROUP BY trim(geolocation_zip_code_prefix)""")

    for t in ["orders", "order_items", "order_payments", "order_reviews", "customers", "sellers",
              "products", "geolocation"]:
        print(f"silver_{t}: {count(con, 'silver_' + t):,} rows")


# (table, check name, SQL that returns the rows breaking the rule)
CHECKS = [
    ("orders", "order_id is unique", "SELECT order_id FROM silver_orders GROUP BY 1 HAVING count(*) > 1"),
    ("customers", "customer_id is unique", "SELECT customer_id FROM silver_customers GROUP BY 1 HAVING count(*) > 1"),
    ("products", "product_id is unique", "SELECT product_id FROM silver_products GROUP BY 1 HAVING count(*) > 1"),
    ("orders", "purchase_ts is not null", "SELECT 1 FROM silver_orders WHERE purchase_ts IS NULL"),
    ("order_items", "price is not null", "SELECT 1 FROM silver_order_items WHERE price IS NULL"),
    ("order_items", "price >= 0", "SELECT 1 FROM silver_order_items WHERE price < 0"),
    ("order_items", "freight_value >= 0", "SELECT 1 FROM silver_order_items WHERE freight_value < 0"),
    ("order_payments", "payment_value >= 0", "SELECT 1 FROM silver_order_payments WHERE payment_value < 0"),
    ("order_reviews", "review_score between 1 and 5",
     "SELECT 1 FROM silver_order_reviews WHERE review_score IS NULL OR review_score NOT BETWEEN 1 AND 5"),
    ("orders", "delivered after purchase", "SELECT 1 FROM silver_orders WHERE delivered_ts < purchase_ts"),
    ("order_items", "order_id exists in orders",
     "SELECT 1 FROM silver_order_items i ANTI JOIN silver_orders o USING (order_id)"),
    ("order_items", "product_id exists in products",
     "SELECT 1 FROM silver_order_items i ANTI JOIN silver_products p USING (product_id)"),
    ("order_items", "seller_id exists in sellers",
     "SELECT 1 FROM silver_order_items i ANTI JOIN silver_sellers s USING (seller_id)"),
    ("orders", "customer_id exists in customers",
     "SELECT 1 FROM silver_orders o ANTI JOIN silver_customers c USING (customer_id)"),
    ("order_reviews", "order_id exists in orders",
     "SELECT 1 FROM silver_order_reviews r ANTI JOIN silver_orders o USING (order_id)"),
    ("orders", "delivered orders have delivered_ts",
     "SELECT 1 FROM silver_orders WHERE order_status = 'delivered' AND delivered_ts IS NULL"),
]


def data_quality(con):
    con.execute("""CREATE OR REPLACE TABLE silver_dq_results (
        table_name VARCHAR, check_name VARCHAR, rows_checked BIGINT, rows_failed BIGINT,
        status VARCHAR, run_at TIMESTAMP)""")
    for table, name, bad_sql in CHECKS:
        total = count(con, f"silver_{table}")
        bad = con.execute(f"SELECT count(*) FROM ({bad_sql})").fetchall()[0][0]
        con.execute("INSERT INTO silver_dq_results VALUES (?, ?, ?, ?, ?, now())",
                    [table, name, total, bad, "PASS" if bad == 0 else "FAIL"])
    out = con.execute("SELECT table_name, check_name, rows_checked, rows_failed, status "
                      "FROM silver_dq_results ORDER BY status, table_name").df()
    passed = (out.status == "PASS").sum()
    print(f"\nData quality: {passed}/{len(out)} checks passed")
    print(out[out.status == "FAIL"].to_string(index=False) if passed < len(out) else "All checks passed")


def run(con):
    build(con)
    data_quality(con)
