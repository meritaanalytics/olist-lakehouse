# Databricks notebook source
# MAGIC %md
# MAGIC # 05 Data science: customer segmentation
# MAGIC **Business question:** who are our customers, and which groups need different treatment?
# MAGIC
# MAGIC **Method:** one row per real person (`customer_unique_id`), described by Recency, Frequency and Monetary value (RFM), plus how happy they were (review score) and whether late delivery hit them. Then **K-means clustering**, with the number of clusters chosen by silhouette score. Runs are tracked in MLflow.
# MAGIC
# MAGIC **Reminder from the dashboard:** only about 3% of customers ever order twice, so "frequency" barely varies. That is why review score and late-delivery experience are added to the features.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "olist"

import numpy as np
import pandas as pd
import mlflow
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1. One row per customer from the gold layer

# COMMAND ----------

sql = f"""
SELECT c.customer_unique_id,
       COUNT(*)                                   AS frequency,
       SUM(fo.items_value + fo.freight_value)     AS monetary,
       MAX(d.`date`)                              AS last_purchase,
       AVG(fo.review_score)                       AS avg_review,
       AVG(CASE WHEN fo.is_late IS NULL THEN NULL WHEN fo.is_late THEN 1.0 ELSE 0.0 END) AS late_share,
       AVG(fo.max_installments)                   AS avg_installments
FROM {CATALOG}.{SCHEMA}.gold_fact_orders fo
JOIN {CATALOG}.{SCHEMA}.gold_dim_customer c ON c.customer_id = fo.customer_id
JOIN {CATALOG}.{SCHEMA}.gold_dim_date d      ON d.date_key = fo.purchase_date_key
WHERE fo.order_status NOT IN ('canceled', 'unavailable')
  AND fo.items_value IS NOT NULL
GROUP BY c.customer_unique_id
"""
cust = spark.sql(sql).toPandas()
for col in ["frequency", "monetary", "avg_review", "late_share", "avg_installments"]:
    cust[col] = pd.to_numeric(cust[col], errors="coerce")
cust["last_purchase"] = pd.to_datetime(cust["last_purchase"])
snapshot = cust.last_purchase.max() + pd.Timedelta(days=1)
cust["recency_days"] = (snapshot - cust.last_purchase).dt.days
print(f"{len(cust):,} customers | repeat buyers: {(cust.frequency > 1).mean():.1%} | snapshot date {snapshot.date()}")

# Missing values: customers with no review or no delivery date get the typical value
for col in ["avg_review", "late_share", "avg_installments"]:
    cust[col] = cust[col].fillna(cust[col].median())

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. Prepare features
# MAGIC Spend and counts are very skewed (a few huge spenders), so we use `log1p` before scaling. Without it, clusters would just split off the biggest spenders.

# COMMAND ----------

FEATURES = ["recency_days", "frequency", "monetary", "avg_review", "late_share", "avg_installments"]
X = cust[FEATURES].copy()
for col in ["recency_days", "frequency", "monetary", "avg_installments"]:
    X[col] = np.log1p(X[col])
X_scaled = StandardScaler().fit_transform(X)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. Choose the number of clusters (silhouette score, tracked in MLflow)

# COMMAND ----------

rng = np.random.RandomState(42)
sample_idx = rng.choice(len(X_scaled), size=min(10000, len(X_scaled)), replace=False)

scores = {}
for k in range(3, 8):
    with mlflow.start_run(run_name=f"kmeans_k{k}"):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
        sil = silhouette_score(X_scaled[sample_idx], km.labels_[sample_idx])
        mlflow.log_params({"k": k, "features": ",".join(FEATURES), "customers": len(cust)})
        mlflow.log_metrics({"silhouette": sil, "inertia": km.inertia_})
        scores[k] = sil
        print(f"k = {k}: silhouette {sil:.3f}")

BEST_K = max(scores, key=scores.get)
print("\nChosen k:", BEST_K)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. Fit the final model and name the segments
# MAGIC Each cluster is named after the feature where it stands out most from the average customer. Rename them yourself after reading the profile table below.

# COMMAND ----------

final = KMeans(n_clusters=BEST_K, n_init=20, random_state=42).fit(X_scaled)
cust["cluster"] = final.labels_

overall_mean, overall_std = cust[FEATURES].mean(), cust[FEATURES].std()
z = (cust.groupby("cluster")[FEATURES].mean() - overall_mean) / overall_std

NAMES = {   # feature: (label if above average, label if below average)
    "recency_days":     ("Lapsed customers", "Recent buyers"),
    "frequency":        ("Repeat buyers", "One-time buyers"),
    "monetary":         ("Big spenders", "Low spenders"),
    "avg_review":       ("Satisfied customers", "Unhappy customers"),
    "late_share":       ("Hit by late delivery", "On-time deliveries"),
    "avg_installments": ("Heavy instalment users", "Pay-in-full buyers"),
}
def name_cluster(row):
    feat = row.abs().idxmax()
    return NAMES[feat][0] if row[feat] > 0 else NAMES[feat][1]

seg_names = z.apply(name_cluster, axis=1)
# keep names unique if two clusters stand out on the same feature
seen = {}
for c in seg_names.index:
    base = seg_names[c]
    seen[base] = seen.get(base, 0) + 1
    if seen[base] > 1:
        seg_names[c] = f"{base} ({seen[base]})"
cust["segment"] = cust.cluster.map(seg_names)

profile = (cust.groupby("segment").agg(
              customers=("customer_unique_id", "count"),
              avg_spend=("monetary", "mean"),
              avg_orders=("frequency", "mean"),
              recency_days=("recency_days", "mean"),
              avg_review=("avg_review", "mean"),
              late_share=("late_share", "mean"))
           .assign(share_pct=lambda d: 100 * d.customers / d.customers.sum())
           .round(2).sort_values("customers", ascending=False).reset_index())
display(spark.createDataFrame(profile))

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. Save to the gold layer

# COMMAND ----------

out = cust[["customer_unique_id", "segment", "recency_days", "frequency", "monetary",
            "avg_review", "late_share", "avg_installments"]]
(spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", True)
      .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_customer_segments"))
(spark.createDataFrame(profile).write.mode("overwrite").option("overwriteSchema", True)
      .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_customer_segment_profile"))
print(f"gold_customer_segments: {len(out):,} rows | gold_customer_segment_profile: {len(profile)} rows")
