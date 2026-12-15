# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Gold: star schema and business tables
# MAGIC Builds dimensions, two fact tables, and one summary table for each business question.
# MAGIC
# MAGIC **Revenue definition:** the sum of item `price` for orders whose status is not `canceled` or `unavailable`. Freight is reported separately.
# MAGIC
# MAGIC **Known data issue (from the silver checks):** 8 orders are marked `delivered` but have no delivery date. They stay in revenue and are left out of delivery-time measures, because `is_late` is empty for them.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "olist"

from pyspark.sql import functions as F, Window

def silver(name):
    return spark.table(f"{CATALOG}.{SCHEMA}.silver_{name}")

def save_gold(df, name):
    (df.write.mode("overwrite").option("overwriteSchema", True)
       .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_{name}"))
    print(f"gold_{name}: {spark.table(f'{CATALOG}.{SCHEMA}.gold_{name}').count():,} rows")

VALID = ~F.col("order_status").isin("canceled", "unavailable")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Dimensions

# COMMAND ----------

geo = silver("geolocation").select("zip_prefix", "lat", "lng")

dim_customer = (silver("customers").join(geo, "zip_prefix", "left")
    .select("customer_id", "customer_unique_id", "city", "state", "zip_prefix", "lat", "lng"))
save_gold(dim_customer, "dim_customer")

dim_seller = (silver("sellers").join(geo, "zip_prefix", "left")
    .select("seller_id", "city", "state", "zip_prefix", "lat", "lng"))
save_gold(dim_seller, "dim_seller")

dim_product = silver("products").select(
    "product_id", "category", "category_pt", "photos_qty", "weight_g", "length_cm", "height_cm", "width_cm")
save_gold(dim_product, "dim_product")

# Date dimension: every day from the first purchase to the last estimated delivery
o = silver("orders")
bounds = o.agg(F.min(F.to_date("purchase_ts")).alias("d0"), F.max(F.to_date("estimated_ts")).alias("d1")).first()
dim_date = (
    spark.range(1).select(F.explode(F.sequence(F.lit(bounds["d0"]), F.lit(bounds["d1"]))).alias("date"))
    .select(
        F.date_format("date", "yyyyMMdd").cast("int").alias("date_key"),
        "date",
        F.year("date").alias("year"),
        F.quarter("date").alias("quarter"),
        F.month("date").alias("month"),
        F.date_format("date", "yyyy-MM").alias("year_month"),
        F.date_format("date", "MMMM").alias("month_name"),
        F.dayofmonth("date").alias("day"),
        F.date_format("date", "EEEE").alias("day_name"),
        (F.dayofweek("date").isin(1, 7)).alias("is_weekend"))
)
save_gold(dim_date, "dim_date")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Facts
# MAGIC `fact_order_items` has one row per item. `fact_orders` has one row per order.
# MAGIC Items, payments and reviews are summed to order level **before** joining, so no order is counted twice.

# COMMAND ----------

# Latest review per order
rw = Window.partitionBy("order_id").orderBy(F.col("review_created_ts").desc_nulls_last(), F.col("review_id"))
latest_review = (silver("order_reviews").withColumn("rn", F.row_number().over(rw))
                 .filter("rn = 1").select("order_id", "review_score"))

items = silver("order_items")

fact_order_items = (
    items.join(o.select("order_id", "customer_id", "order_status", "purchase_ts", "delivery_days", "delay_days", "is_late"), "order_id")
    .join(latest_review, "order_id", "left")
    .select(
        "order_id", "order_item_id", "product_id", "seller_id", "customer_id",
        F.date_format("purchase_ts", "yyyyMMdd").cast("int").alias("purchase_date_key"),
        "order_status", "price", "freight_value",
        (F.col("price") + F.col("freight_value")).alias("item_total"),
        "delivery_days", "delay_days", "is_late", "review_score")
)
save_gold(fact_order_items, "fact_order_items")

item_agg = items.groupBy("order_id").agg(
    F.count("*").alias("items_count"),
    F.sum("price").alias("items_value"),
    F.sum("freight_value").alias("freight_value"))

pay = silver("order_payments")
pw = Window.partitionBy("order_id").orderBy(F.col("payment_value").desc(), F.col("payment_sequential"))
main_type = (pay.withColumn("rn", F.row_number().over(pw)).filter("rn = 1")
             .select("order_id", F.col("payment_type").alias("main_payment_type")))
pay_agg = (pay.groupBy("order_id").agg(
    F.sum("payment_value").alias("payment_value"),
    F.max("payment_installments").alias("max_installments"),
    F.count("*").alias("payment_count"))
    .join(main_type, "order_id", "left"))

fact_orders = (
    o.join(item_agg, "order_id", "left")
     .join(pay_agg, "order_id", "left")
     .join(latest_review, "order_id", "left")
     .select(
        "order_id", "customer_id",
        F.date_format("purchase_ts", "yyyyMMdd").cast("int").alias("purchase_date_key"),
        "order_status", "items_count", "items_value", "freight_value",
        "payment_value", "main_payment_type", "max_installments",
        "delivery_days", "delay_days", "is_late", "review_score")
)
save_gold(fact_orders, "fact_orders")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Summary tables: one per business question

# COMMAND ----------

fi = spark.table(f"{CATALOG}.{SCHEMA}.gold_fact_order_items").filter(VALID)
fo = spark.table(f"{CATALOG}.{SCHEMA}.gold_fact_orders")
dc = spark.table(f"{CATALOG}.{SCHEMA}.gold_dim_customer")
dp = spark.table(f"{CATALOG}.{SCHEMA}.gold_dim_product")
dd = spark.table(f"{CATALOG}.{SCHEMA}.gold_dim_date")

# Q1: monthly revenue, orders and growth
m = (fi.join(dd.select(F.col("date_key").alias("purchase_date_key"), "year_month"), "purchase_date_key")
       .groupBy("year_month")
       .agg(F.sum("price").alias("revenue"), F.sum("freight_value").alias("freight"),
            F.countDistinct("order_id").alias("orders")))
mw = Window.orderBy("year_month")
q1 = (m.withColumn("prev_revenue", F.lag("revenue").over(mw))
        .withColumn("revenue_growth_pct", F.round(100 * (F.col("revenue") - F.col("prev_revenue")) / F.col("prev_revenue"), 1))
        .drop("prev_revenue").orderBy("year_month"))
save_gold(q1, "agg_monthly_revenue")

# Q2: revenue by product category
q2 = (fi.join(dp.select("product_id", "category"), "product_id")
        .groupBy("category")
        .agg(F.sum("price").alias("revenue"), F.count("*").alias("items_sold"),
             F.countDistinct("order_id").alias("orders"), F.round(F.avg("price"), 2).alias("avg_price"))
        .orderBy(F.col("revenue").desc()))
save_gold(q2, "agg_category_revenue")

# Q3: on-time delivery by customer state (delivered orders with a delivery date)
dlv = fo.filter(VALID & F.col("is_late").isNotNull()).join(dc.select("customer_id", "state"), "customer_id")
q3 = (dlv.groupBy("state").agg(
        F.count("*").alias("delivered_orders"),
        F.sum(F.when(F.col("is_late"), 1).otherwise(0)).alias("late_orders"),
        F.round(F.avg("delivery_days"), 1).alias("avg_delivery_days"),
        F.round(F.avg(F.when(F.col("is_late"), F.col("delay_days"))), 1).alias("avg_days_late_when_late"))
      .withColumn("on_time_pct", F.round(100 * (1 - F.col("late_orders") / F.col("delivered_orders")), 1))
      .orderBy(F.col("delivered_orders").desc()))
save_gold(q3, "agg_delivery_by_state")

# Q4: review score by lateness
q4 = (fo.filter(VALID & F.col("is_late").isNotNull() & F.col("review_score").isNotNull())
        .withColumn("delivery_bucket",
            F.when(F.col("delay_days") <= 0, "1 On time or early")
             .when(F.col("delay_days") <= 3, "2 Late 1-3 days")
             .when(F.col("delay_days") <= 7, "3 Late 4-7 days")
             .otherwise("4 Late more than 7 days"))
        .groupBy("delivery_bucket")
        .agg(F.count("*").alias("orders"), F.round(F.avg("review_score"), 2).alias("avg_review_score"),
             F.round(100 * F.avg((F.col("review_score") <= 2).cast("int")), 1).alias("pct_low_scores_1_2"))
        .orderBy("delivery_bucket"))
save_gold(q4, "agg_review_by_delivery")

# Q5: payment mix
vo = fo.filter(VALID).select("order_id")
pm = silver("order_payments").join(vo, "order_id")
tot = pm.agg(F.sum("payment_value")).first()[0]
q5 = (pm.groupBy("payment_type").agg(
        F.count("*").alias("payments"), F.sum("payment_value").alias("value"),
        F.round(F.avg("payment_installments"), 2).alias("avg_installments"))
      .withColumn("value_share_pct", F.round(100 * F.col("value") / F.lit(tot), 1))
      .orderBy(F.col("value").desc()))
save_gold(q5, "agg_payment_mix")

# Q6: repeat customers (a person can have several customer_id values; customer_unique_id is the person)
per = (fo.filter(VALID).join(dc.select("customer_id", "customer_unique_id"), "customer_id")
         .groupBy("customer_unique_id").agg(F.count("*").alias("orders")))
q6 = (per.agg(F.count("*").alias("customers"),
              F.sum(F.when(F.col("orders") > 1, 1).otherwise(0)).alias("repeat_customers"))
         .withColumn("repeat_rate_pct", F.round(100 * F.col("repeat_customers") / F.col("customers"), 1)))
save_gold(q6, "agg_repeat_customers")

# Q7: seller revenue concentration (Pareto)
sw = Window.orderBy(F.col("revenue").desc(), F.col("seller_id"))
sr = fi.groupBy("seller_id").agg(F.sum("price").alias("revenue"), F.countDistinct("order_id").alias("orders"))
total_rev = sr.agg(F.sum("revenue")).first()[0]
n_sellers = sr.count()
q7 = (sr.withColumn("rank", F.row_number().over(sw))
        .withColumn("cum_revenue", F.sum("revenue").over(sw.rowsBetween(Window.unboundedPreceding, Window.currentRow)))
        .withColumn("cum_share_pct", F.round(100 * F.col("cum_revenue") / F.lit(total_rev), 1))
        .withColumn("seller_pct_rank", F.round(100 * F.col("rank") / F.lit(n_sellers), 1)))
save_gold(q7, "agg_seller_concentration")

# Q8: revenue and freight burden by customer state
q8 = (fi.join(dc.select("customer_id", "state"), "customer_id")
        .groupBy("state").agg(
            F.sum("price").alias("revenue"), F.sum("freight_value").alias("freight"),
            F.countDistinct("order_id").alias("orders"))
        .withColumn("freight_pct_of_price", F.round(100 * F.col("freight") / F.col("revenue"), 1))
        .orderBy(F.col("revenue").desc()))
save_gold(q8, "agg_state_revenue")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Quick look at the answers

# COMMAND ----------

display(spark.table(f"{CATALOG}.{SCHEMA}.gold_agg_monthly_revenue"))
display(spark.table(f"{CATALOG}.{SCHEMA}.gold_agg_category_revenue").limit(10))
display(spark.table(f"{CATALOG}.{SCHEMA}.gold_agg_review_by_delivery"))
display(spark.table(f"{CATALOG}.{SCHEMA}.gold_agg_repeat_customers"))
