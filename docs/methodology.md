# Data quality, testing and modelling methodology

## Data quality
Sixteen checks run in the silver layer and are stored in `silver_dq_results`: uniqueness of keys, no missing purchase time or price, no negative price, freight or payment, review scores between 1 and 5, delivery after purchase, referential integrity between orders, items, products, sellers, customers and reviews, and delivered orders having a delivery date.

**Result: 15 of 16 pass.** The failure is 8 orders marked `delivered` with no delivery date. Decision: they stay in revenue, because they were paid and shipped, and are excluded from delivery measures, because lateness cannot be calculated. The failure is left visible instead of hidden.

Other cleaning: 1,000,163 raw geolocation rows reduced to 19,010 (one per zip prefix); 71 category translations applied; duplicate rows removed.

## Verification
- The pipeline runs on two engines: PySpark on Databricks and DuckDB locally. Row counts match at every layer.
- `tests/test_pipeline.py` has 9 tests that recompute revenue, orders, state and category totals with independent pandas code and compare them with the pipeline.
- The orchestration is a Databricks job of three tasks (bronze, silver, gold) that runs daily.

## Late-delivery model
- **Target:** `is_late`. **Split:** by time. Orders purchased before 1 June 2018 train the model (77,873 orders, 7.5% late) and later orders test it (18,603 orders, 3.6% late).
- **Features:** promised delivery days, route distance and states, same-state flag, product weight and volume, price and freight, instalments, purchase month, hour and weekday, and four track-record features (seller late rate, seller order count, network late rate over 30 days, customer-state late rate over 60 days). Track-record features use only orders delivered before each purchase and are smoothed towards the training average, so nothing from the future leaks in. This was checked against a brute-force calculation.
- **Models:** logistic regression and gradient boosting.

| Model | ROC-AUC | PR-AUC | Top 10% lift |
|---|---|---|---|
| Logistic regression | 0.699 | 0.078 | 2.1x |
| Gradient boosting | 0.613 | 0.063 | 1.8x |

Random guessing gives a PR-AUC of 0.036.

- **Honest reading.** The model is useful for ranking risk, not for exact prediction. Track-record features helped little (version 1 without them: ROC-AUC 0.689). Gradient boosting did worse than the simpler model because the late rate in the training period (7.5%, including a spell of unusually late deliveries) differs from the test period (3.6%). The simpler model was kept.
- Permutation importance puts promised delivery days first by a wide margin.

## Customer segments
- **Features:** recency, frequency, spend, average review, share of late orders and average instalments, log-transformed where skewed and standardised.
- **Method:** K-means for k = 3 to 7, with k chosen by silhouette on a 10,000-customer sample, tracked in MLflow. Customers are sorted by id first so results repeat exactly on every run.
- **Result:** k = 6 with silhouette 0.31.
- **Limitation:** silhouette is about 0.3 at every k, so the groups overlap. Treat them as a descriptive guide. The dependable groups are customers hit by late delivery (6,187) and repeat buyers (2,887), which appeared in every run and on Databricks.

## Limitations
- One marketplace, 2016 to 2018. Late 2016 and September 2018 are nearly empty.
- Reviews cover nearly all delivered orders but reflect only customers who chose to leave one.
- Associations (late delivery and reviews) are not proof of cause.
- Costs and margins are not in the data, so profit cannot be measured.
