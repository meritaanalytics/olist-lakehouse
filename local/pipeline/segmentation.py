"""Customer segmentation: RFM + review + late-delivery features, K-means, tracked in MLflow."""
import numpy as np
import pandas as pd
import mlflow
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from .config import CATALOG, SCHEMA
from .util import save_table, setup_mlflow


def run(con):
    setup_mlflow("olist_customer_segments")


    sql = f"""
    SELECT c.customer_unique_id,
           COUNT(*)                                   AS frequency,
           SUM(fo.items_value + fo.freight_value)     AS monetary,
           MAX(d."date")                              AS last_purchase,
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
    cust = con.sql(sql).df()
    # DuckDB returns GROUP BY rows in a different order on every run. Sort so the sample, the
    # K-means starting points and therefore the segments are identical on every run and every machine.
    cust = cust.sort_values("customer_unique_id").reset_index(drop=True)
    for col in ["frequency", "monetary", "avg_review", "late_share", "avg_installments"]:
        cust[col] = pd.to_numeric(cust[col], errors="coerce")
    cust["last_purchase"] = pd.to_datetime(cust["last_purchase"])
    snapshot = cust.last_purchase.max() + pd.Timedelta(days=1)
    cust["recency_days"] = (snapshot - cust.last_purchase).dt.days
    print(f"{len(cust):,} customers | repeat buyers: {(cust.frequency > 1).mean():.1%} | snapshot date {snapshot.date()}")

    # Missing values: customers with no review or no delivery date get the typical value
    for col in ["avg_review", "late_share", "avg_installments"]:
        cust[col] = cust[col].fillna(cust[col].median())



    FEATURES = ["recency_days", "frequency", "monetary", "avg_review", "late_share", "avg_installments"]
    X = cust[FEATURES].copy()
    for col in ["recency_days", "frequency", "monetary", "avg_installments"]:
        X[col] = np.log1p(X[col])
    X_scaled = StandardScaler().fit_transform(X)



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

    # k is chosen by the best silhouette score. Rows are sorted above, so the choice is the same on every run.
    BEST_K = max(scores, key=scores.get)
    print("\nChosen k:", BEST_K)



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
    print(profile.to_string(index=False))



    out = cust[["customer_unique_id", "segment", "recency_days", "frequency", "monetary",
                "avg_review", "late_share", "avg_installments"]]
    save_table(con, out, "gold_customer_segments")
    save_table(con, profile, "gold_customer_segment_profile")


