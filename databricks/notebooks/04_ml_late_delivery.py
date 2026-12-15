# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Data science: predicting late deliveries
# MAGIC **Business question:** the dashboard showed that late orders get far lower review scores (4.29 on time, 1.70 when more than 7 days late). Can we flag, at the moment a customer buys, which orders are likely to arrive late?
# MAGIC
# MAGIC **Method**
# MAGIC - Target: `is_late` (arrived after the estimated delivery date). About 7% of delivered orders.
# MAGIC - Features: only things known **at purchase time** (price, freight, product size, distance seller to customer, states, month, the promised delivery window), plus **track-record features**: how often this seller's earlier orders were late, and how late the whole network has been recently. Track records use only orders already *delivered* before the purchase, so there is no data leakage.
# MAGIC - Split by **time**: train on older orders, test on the most recent months, like real use.
# MAGIC - Models: logistic regression (baseline) versus gradient boosting. Every run is tracked in MLflow.
# MAGIC - Metrics: ROC-AUC, PR-AUC and top-decile lift. Accuracy is misleading when only 7% of orders are late.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "olist"
TRAIN_BEFORE = "2018-06-01"   # orders before this date train the model, later ones test it

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1. Load one row per delivered order from the gold layer

# COMMAND ----------

sql = f"""
WITH items AS (
  SELECT fi.order_id,
         MIN(fi.seller_id)                       AS seller_id,
         COUNT(DISTINCT fi.seller_id)            AS n_sellers,
         SUM(p.weight_g)                         AS weight_g,
         MAX(p.length_cm * p.height_cm * p.width_cm) AS volume_cm3,
         MAX(p.category)                         AS category
  FROM {CATALOG}.{SCHEMA}.gold_fact_order_items fi
  JOIN {CATALOG}.{SCHEMA}.gold_dim_product p USING (product_id)
  GROUP BY fi.order_id
)
SELECT o.order_id, o.purchase_ts, o.estimated_ts, o.delivered_ts, o.is_late, i.seller_id,
       fo.items_count, fo.items_value, fo.freight_value,
       fo.main_payment_type, fo.max_installments,
       c.state AS cust_state, c.lat AS cust_lat, c.lng AS cust_lng,
       s.state AS seller_state, s.lat AS seller_lat, s.lng AS seller_lng,
       i.n_sellers, i.weight_g, i.volume_cm3, i.category
FROM {CATALOG}.{SCHEMA}.silver_orders o
JOIN {CATALOG}.{SCHEMA}.gold_fact_orders fo USING (order_id)
JOIN {CATALOG}.{SCHEMA}.gold_dim_customer c ON c.customer_id = o.customer_id
JOIN items i ON i.order_id = o.order_id
JOIN {CATALOG}.{SCHEMA}.gold_dim_seller s ON s.seller_id = i.seller_id
WHERE o.is_late IS NOT NULL            -- delivered orders that have a delivery date
"""
df = spark.sql(sql).toPandas()
for col in ["items_value", "freight_value", "weight_g", "volume_cm3", "cust_lat", "cust_lng",
            "seller_lat", "seller_lng", "items_count", "max_installments", "n_sellers"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["purchase_ts"] = pd.to_datetime(df["purchase_ts"])
df["estimated_ts"] = pd.to_datetime(df["estimated_ts"])
df["delivered_ts"] = pd.to_datetime(df["delivered_ts"])
df["is_late"] = df["is_late"].astype(int)
print(f"{len(df):,} delivered orders, late rate {df.is_late.mean():.1%}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. Feature engineering (purchase-time information only)

# COMMAND ----------

def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

df["distance_km"] = haversine_km(df.seller_lat, df.seller_lng, df.cust_lat, df.cust_lng)
df["same_state"] = (df.cust_state == df.seller_state).astype(int)
df["promised_days"] = (df.estimated_ts - df.purchase_ts).dt.total_seconds() / 86400
df["freight_ratio"] = df.freight_value / df.items_value.replace(0, np.nan)
df["purchase_month"] = df.purchase_ts.dt.month
df["purchase_dow"] = df.purchase_ts.dt.dayofweek
df["purchase_hour"] = df.purchase_ts.dt.hour
df["is_black_friday_month"] = ((df.purchase_ts.dt.year == 2017) & (df.purchase_ts.dt.month == 11)).astype(int)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Track-record features (leak-free)
# MAGIC For each order we look only at orders that were **already delivered before this purchase**, because that is all anyone could have known on that day.
# MAGIC The rates are smoothed toward the overall rate, so a seller with 2 orders is not judged as harshly as one with 500.

# COMMAND ----------

PRIOR = df.loc[df.purchase_ts < TRAIN_BEFORE, "is_late"].mean()   # training-period late rate only

def history_rate(frame, keys, window_days=None, k=20):
    """Smoothed late rate among earlier orders already delivered before each order's purchase time."""
    frame = frame.reset_index(drop=True)
    rate = np.full(len(frame), PRIOR)
    count = np.zeros(len(frame))
    groups = frame.groupby(keys).indices.values() if keys else [np.arange(len(frame))]
    for pos in groups:
        g = frame.iloc[pos].sort_values("delivered_ts")
        deliv = g.delivered_ts.values
        cum = np.concatenate([[0], np.cumsum(g.is_late.values)])
        buy = frame.purchase_ts.values[pos]
        hi = np.searchsorted(deliv, buy, side="left")               # delivered strictly before the purchase
        lo = (np.searchsorted(deliv, buy - np.timedelta64(window_days, "D"), side="left")
              if window_days else np.zeros(len(pos), dtype=int))
        n = hi - lo
        late = cum[hi] - cum[lo]
        rate[pos] = (late + k * PRIOR) / (n + k)
        count[pos] = n
    return rate, count

df = df.reset_index(drop=True)
df["seller_late_rate"], df["seller_prior_orders"] = history_rate(df, ["seller_id"], k=20)
df["network_late_rate_30d"], _ = history_rate(df, None, window_days=30, k=200)
df["cust_state_late_rate_60d"], _ = history_rate(df, ["cust_state"], window_days=60, k=50)
print(df[["seller_late_rate", "seller_prior_orders", "network_late_rate_30d", "cust_state_late_rate_60d"]].describe().round(3))

# COMMAND ----------

NUM = ["items_count", "items_value", "freight_value", "freight_ratio", "weight_g", "volume_cm3",
       "n_sellers", "max_installments", "distance_km", "same_state", "promised_days",
       "purchase_month", "purchase_dow", "purchase_hour", "is_black_friday_month",
       "seller_late_rate", "seller_prior_orders", "network_late_rate_30d", "cust_state_late_rate_60d"]
CAT = ["main_payment_type", "cust_state", "seller_state", "category"]

train = df[df.purchase_ts < TRAIN_BEFORE]
test = df[df.purchase_ts >= TRAIN_BEFORE]
X_train, y_train = train[NUM + CAT], train.is_late
X_test, y_test = test[NUM + CAT], test.is_late
print(f"train {len(train):,} orders (late {y_train.mean():.1%}) | test {len(test):,} orders (late {y_test.mean():.1%})")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. Train, evaluate and track two models in MLflow

# COMMAND ----------

def preprocessor(scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False), CAT),
    ])

def top_decile_lift(y_true, score):
    """Share of late orders among the 10% highest-risk orders, divided by the overall late rate."""
    y_true = np.asarray(y_true)
    n = max(1, int(len(y_true) * 0.10))
    idx = np.argsort(-np.asarray(score))[:n]
    return y_true[idx].mean() / y_true.mean(), y_true[idx].mean()

models = {
    "logistic_regression": Pipeline([("prep", preprocessor(True)),
                                     ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    "hist_gradient_boosting": Pipeline([("prep", preprocessor(False)),
                                        ("model", HistGradientBoostingClassifier(
                                            max_depth=6, learning_rate=0.08, max_iter=250,
                                            class_weight="balanced", random_state=42))]),
}

results = {}
for name, pipe in models.items():
    with mlflow.start_run(run_name=name) as run:
        pipe.fit(X_train, y_train)
        score = pipe.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, score)
        pr = average_precision_score(y_test, score)
        lift, precision10 = top_decile_lift(y_test, score)
        mlflow.log_params({"model": name, "train_before": TRAIN_BEFORE, "n_features": len(NUM) + len(CAT),
                           "train_rows": len(train), "test_rows": len(test)})
        mlflow.log_metrics({"roc_auc": roc, "pr_auc": pr, "top_decile_lift": lift,
                            "top_decile_precision": precision10, "baseline_late_rate": float(y_test.mean())})
        try:
            mlflow.sklearn.log_model(pipe, "model")
        except Exception as e:      # model logging is nice to have, never fatal
            print("model logging skipped:", e)
        results[name] = dict(roc_auc=roc, pr_auc=pr, lift=lift, precision10=precision10, score=score)
        print(f"{name}: ROC-AUC {roc:.3f} | PR-AUC {pr:.3f} (random = {y_test.mean():.3f}) | "
              f"top 10% riskiest orders are {precision10:.0%} late ({lift:.1f}x lift)")

best = max(results, key=lambda k: results[k]["pr_auc"])
print("\nBest model by PR-AUC:", best)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. What drives late deliveries? (permutation importance on the test set)

# COMMAND ----------

best_pipe = models[best]
sample = test.sample(min(len(test), 5000), random_state=42)
imp = permutation_importance(best_pipe, sample[NUM + CAT], sample.is_late,
                             scoring="average_precision", n_repeats=5, random_state=42)
importance = (pd.DataFrame({"feature": NUM + CAT, "importance": imp.importances_mean})
              .sort_values("importance", ascending=False).reset_index(drop=True))
display(spark.createDataFrame(importance))

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. Save the risk scores to the gold layer
# MAGIC `gold_ml_late_risk` holds the predicted late probability for each test-period order, so the result can be used in the dashboard.

# COMMAND ----------

scored = test[["order_id", "purchase_ts", "cust_state", "is_late"]].copy()
scored["late_probability"] = results[best]["score"]
scored["risk_band"] = pd.qcut(scored.late_probability.rank(method="first"), 10,
                              labels=[f"D{i}" for i in range(1, 11)]).astype(str)
(spark.createDataFrame(scored)
      .write.mode("overwrite").option("overwriteSchema", True)
      .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_ml_late_risk"))
print(f"gold_ml_late_risk: {len(scored):,} rows")

summary = (scored.groupby("risk_band").agg(orders=("order_id", "count"), late_rate=("is_late", "mean"))
           .reindex([f"D{i}" for i in range(1, 11)]))
display(spark.createDataFrame(summary.reset_index()))
