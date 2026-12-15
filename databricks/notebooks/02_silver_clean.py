# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Silver: clean, type, deduplicate, check
# MAGIC Reads the `bronze_*` tables, fixes types and quality problems, and writes `silver_*` Delta tables.
# MAGIC Every data-quality check is written to `silver_dq_results`.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "olist"

from pyspark.sql import functions as F, Window

def bronze(name):
    return spark.table(f"{CATALOG}.{SCHEMA}.bronze_{name}")

def save_silver(df, name):
    (df.write.mode("overwrite").option("overwriteSchema", True)
       .saveAsTable(f"{CATALOG}.{SCHEMA}.silver_{name}"))
    n = spark.table(f"{CATALOG}.{SCHEMA}.silver_{name}").count()
    print(f"silver_{name}: {n:,} rows")

# Safe casts: a bad value becomes NULL instead of stopping the job
def to_int(c):  return F.expr(f"try_cast({c} as int)")
def to_dec(c):  return F.expr(f"try_cast({c} as decimal(12,2))")
def to_ts(c):   return F.expr(f"try_to_timestamp({c})")

def dedupe(df, keys, order_col="_ingested_at"):
    w = Window.partitionBy(*keys).orderBy(F.col(order_col).desc())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Orders
# MAGIC Timestamps arrive as text. We convert them and add delivery measures used later in the gold layer.

# COMMAND ----------

orders = (
    bronze("orders")
    .select(
        F.trim("order_id").alias("order_id"),
        F.trim("customer_id").alias("customer_id"),
        F.lower(F.trim("order_status")).alias("order_status"),
        to_ts("order_purchase_timestamp").alias("purchase_ts"),
        to_ts("order_approved_at").alias("approved_ts"),
        to_ts("order_delivered_carrier_date").alias("carrier_ts"),
        to_ts("order_delivered_customer_date").alias("delivered_ts"),
        to_ts("order_estimated_delivery_date").alias("estimated_ts"),
        "_ingested_at",
    )
)
orders = dedupe(orders, ["order_id"])
orders = (
    orders
    .withColumn("delivery_days", F.round((F.unix_timestamp("delivered_ts") - F.unix_timestamp("purchase_ts")) / 86400, 1))
    .withColumn("delay_days", F.datediff(F.to_date("delivered_ts"), F.to_date("estimated_ts")))
    .withColumn("is_late", F.when(F.col("delivered_ts").isNull(), None).otherwise(F.col("delay_days") > 0))
    .drop("_ingested_at")
)
save_silver(orders, "orders")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Order items, payments, reviews

# COMMAND ----------

order_items = dedupe(
    bronze("order_items").select(
        F.trim("order_id").alias("order_id"),
        to_int("order_item_id").alias("order_item_id"),
        F.trim("product_id").alias("product_id"),
        F.trim("seller_id").alias("seller_id"),
        to_ts("shipping_limit_date").alias("shipping_limit_ts"),
        to_dec("price").alias("price"),
        to_dec("freight_value").alias("freight_value"),
        "_ingested_at"),
    ["order_id", "order_item_id"]).drop("_ingested_at")
save_silver(order_items, "order_items")

payments = dedupe(
    bronze("order_payments").select(
        F.trim("order_id").alias("order_id"),
        to_int("payment_sequential").alias("payment_sequential"),
        F.lower(F.trim("payment_type")).alias("payment_type"),
        to_int("payment_installments").alias("payment_installments"),
        to_dec("payment_value").alias("payment_value"),
        "_ingested_at"),
    ["order_id", "payment_sequential"]).drop("_ingested_at")
save_silver(payments, "order_payments")

# Some review_ids repeat across orders, so the key is (review_id, order_id).
reviews = dedupe(
    bronze("order_reviews").select(
        F.trim("review_id").alias("review_id"),
        F.trim("order_id").alias("order_id"),
        to_int("review_score").alias("review_score"),
        F.trim("review_comment_title").alias("review_comment_title"),
        F.trim("review_comment_message").alias("review_comment_message"),
        to_ts("review_creation_date").alias("review_created_ts"),
        to_ts("review_answer_timestamp").alias("review_answered_ts"),
        "_ingested_at"),
    ["review_id", "order_id"]).drop("_ingested_at")
save_silver(reviews, "order_reviews")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Customers, sellers, products, geolocation

# COMMAND ----------

customers = dedupe(
    bronze("customers").select(
        F.trim("customer_id").alias("customer_id"),
        F.trim("customer_unique_id").alias("customer_unique_id"),
        F.trim("customer_zip_code_prefix").alias("zip_prefix"),
        F.initcap(F.trim("customer_city")).alias("city"),
        F.upper(F.trim("customer_state")).alias("state"),
        "_ingested_at"),
    ["customer_id"]).drop("_ingested_at")
save_silver(customers, "customers")

sellers = dedupe(
    bronze("sellers").select(
        F.trim("seller_id").alias("seller_id"),
        F.trim("seller_zip_code_prefix").alias("zip_prefix"),
        F.initcap(F.trim("seller_city")).alias("city"),
        F.upper(F.trim("seller_state")).alias("state"),
        "_ingested_at"),
    ["seller_id"]).drop("_ingested_at")
save_silver(sellers, "sellers")

translation = dedupe(
    bronze("category_translation").select(
        F.trim("product_category_name").alias("category_pt"),
        F.trim("product_category_name_english").alias("category_en"),
        "_ingested_at"),
    ["category_pt"]).drop("_ingested_at")

# The source misspells "length" as "lenght". We fix the names here.
products = (
    dedupe(
        bronze("products").select(
            F.trim("product_id").alias("product_id"),
            F.trim("product_category_name").alias("category_pt"),
            to_int("product_name_lenght").alias("name_length"),
            to_int("product_description_lenght").alias("description_length"),
            to_int("product_photos_qty").alias("photos_qty"),
            to_int("product_weight_g").alias("weight_g"),
            to_int("product_length_cm").alias("length_cm"),
            to_int("product_height_cm").alias("height_cm"),
            to_int("product_width_cm").alias("width_cm"),
            "_ingested_at"),
        ["product_id"]).drop("_ingested_at")
    .join(translation, "category_pt", "left")
    # English name, else the Portuguese name (2 categories are not in the translation file), else 'unknown'
    .withColumn("category", F.coalesce("category_en", "category_pt", F.lit("unknown")))
    .drop("category_en")
)
save_silver(products, "products")

# Geolocation has many rows per zip prefix. We keep one row per prefix with the average position.
geo = (
    bronze("geolocation").select(
        F.trim("geolocation_zip_code_prefix").alias("zip_prefix"),
        F.expr("try_cast(geolocation_lat as double)").alias("lat"),
        F.expr("try_cast(geolocation_lng as double)").alias("lng"),
        F.initcap(F.trim("geolocation_city")).alias("city"),
        F.upper(F.trim("geolocation_state")).alias("state"))
    .filter("lat between -34 and 6 and lng between -74 and -34")   # inside Brazil
    .groupBy("zip_prefix")
    .agg(F.avg("lat").alias("lat"), F.avg("lng").alias("lng"),
         F.min("city").alias("city"), F.min("state").alias("state"),
         F.count("*").alias("points"))
)
save_silver(geo, "geolocation")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Data-quality checks
# MAGIC Each check counts the rows that break a rule. Results go to `silver_dq_results`.

# COMMAND ----------

def tbl(n): return spark.table(f"{CATALOG}.{SCHEMA}.silver_{n}")
results = []

def check(table, name, bad_df, total=None):
    t = total if total is not None else tbl(table).count()
    bad = bad_df.count()
    results.append((table, name, int(t), int(bad), "PASS" if bad == 0 else "FAIL"))

o, i, p, r = tbl("orders"), tbl("order_items"), tbl("order_payments"), tbl("order_reviews")
c, s, pr = tbl("customers"), tbl("sellers"), tbl("products")

# Uniqueness
check("orders", "order_id is unique", o.groupBy("order_id").count().filter("count > 1"))
check("customers", "customer_id is unique", c.groupBy("customer_id").count().filter("count > 1"))
check("products", "product_id is unique", pr.groupBy("product_id").count().filter("count > 1"))
# Not null
check("orders", "purchase_ts is not null", o.filter("purchase_ts is null"))
check("order_items", "price is not null", i.filter("price is null"))
# Value ranges
check("order_items", "price >= 0", i.filter("price < 0"))
check("order_items", "freight_value >= 0", i.filter("freight_value < 0"))
check("order_payments", "payment_value >= 0", p.filter("payment_value < 0"))
check("order_reviews", "review_score between 1 and 5", r.filter("review_score is null or review_score not between 1 and 5"))
check("orders", "delivered after purchase", o.filter("delivered_ts < purchase_ts"))
# Referential integrity
check("order_items", "order_id exists in orders", i.join(o, "order_id", "left_anti"))
check("order_items", "product_id exists in products", i.join(pr, "product_id", "left_anti"))
check("order_items", "seller_id exists in sellers", i.join(s, "seller_id", "left_anti"))
check("orders", "customer_id exists in customers", o.join(c, "customer_id", "left_anti"))
check("order_reviews", "order_id exists in orders", r.join(o, "order_id", "left_anti"))
# Business rule: a delivered order should have a delivery date
check("orders", "delivered orders have delivered_ts", o.filter("order_status = 'delivered' and delivered_ts is null"))

dq = spark.createDataFrame(results, "table_name string, check_name string, rows_checked long, rows_failed long, status string") \
          .withColumn("run_at", F.current_timestamp())
dq.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{CATALOG}.{SCHEMA}.silver_dq_results")
display(dq.orderBy("status", "table_name"))

# COMMAND ----------
# MAGIC %md
# MAGIC ## Read the results
# MAGIC A FAIL is not always a bug. Some rows break a rule in the raw data (for example a delivered order with no delivery date). Decide for each FAIL whether to fix it in silver, keep it and document it, or exclude it in gold.
