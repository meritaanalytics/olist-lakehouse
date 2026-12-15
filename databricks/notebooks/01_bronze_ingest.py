# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Bronze ingest
# MAGIC Reads the 9 raw Olist CSVs from a Unity Catalog Volume and saves them as Delta tables with ingestion metadata.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "olist"
RAW_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/raw"

FILES = {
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

# COMMAND ----------

from pyspark.sql import functions as F

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

for name, file in FILES.items():
    df = (
        spark.read
        .option("header", True)
        .option("multiLine", True)          # review comments contain line breaks
        .option("quote", '"').option("escape", '"')
        .csv(f"{RAW_PATH}/{file}")          # all columns as strings: bronze keeps raw values
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    (df.write.mode("overwrite").option("overwriteSchema", True)
       .saveAsTable(f"{CATALOG}.{SCHEMA}.bronze_{name}"))
    print(f"bronze_{name}: {spark.table(f'{CATALOG}.{SCHEMA}.bronze_{name}').count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check
# MAGIC Expect roughly: orders 99,441 | order_items 112,650 | payments 103,886 | customers 99,441 | products 32,951 | sellers 3,095 | geolocation about 1,000,163.

# COMMAND ----------

display(spark.sql(f"SHOW TABLES IN {CATALOG}.{SCHEMA}"))
