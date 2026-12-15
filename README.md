# Olist lakehouse: data engineering, analytics and data science

An end-to-end project on the Brazilian Olist e-commerce dataset (98,199 orders, R$13.5M revenue, 2016 to 2018). Raw CSVs become a tested star schema, answer eight business questions, feed a dashboard, and power a late-delivery model and a customer segmentation. It runs on **Databricks** and, with the same results, **locally on DuckDB**.

**Skills shown:** data engineering (medallion pipeline, data-quality checks, orchestration, tests), analytics (star schema, SQL, dashboard, business report) and data science (leak-free features, time-based validation, MLflow tracking).

## Key findings
- Revenue more than doubled: January to August 2018 was R$7.34M against R$3.08M a year earlier (+138%), then levelled off near R$0.9M a month.
- **Late delivery drives bad reviews.** 6.8% of orders arrive late. On-time orders average 4.29 stars, orders 1 to 3 days late 3.29, and orders more than a week late 1.70.
- Remote states (AL, MA, SE) have the worst on-time rates and freight of up to a quarter of the item price.
- Only 3.0% of customers buy twice. 17.7% of sellers earn 80% of revenue. São Paulo is 38% of revenue.
- A late-delivery model ranks risk with ROC-AUC 0.70; the riskiest 10% of orders are 2.1 times as likely to be late.
- 11% of customers are very unhappy (average review 1.6) although their delivery was on time.

Full write-up with recommendations: [docs/business_report.md](docs/business_report.md)

## Architecture

```
9 Kaggle CSVs -> BRONZE (raw text) -> SILVER (typed, cleaned, 16 checks) -> GOLD (star schema + 8 aggregates)
                                                                              |-> dashboard (7 charts, 4 KPIs)
                                                                              |-> late-delivery model (MLflow)
                                                                              |-> customer segments (MLflow)
Databricks: serverless notebooks, Delta tables, Unity Catalog, daily job (bronze -> silver -> gold)
Local:      DuckDB + pandas + scikit-learn, same table names (workspace.olist.*)
```

## Screenshots

**Dashboard** (4 KPIs and 7 charts, published from the gold tables)

![Dashboard](docs/images/dashboard.png)
![Dashboard charts](docs/images/dashboard_charts.png)

**Daily job**: bronze, silver and gold tasks all succeed (2m 45s)

![Job run](docs/images/job_run.png)

**Data-quality results**: 15 of 16 checks pass; the one failure is documented

![Data quality](docs/images/data_quality.png)

**MLflow experiments**: late-delivery models and customer-segmentation runs

![Late delivery runs](docs/images/mlflow.png)
![Model comparison](docs/images/mlflow_compare.png)
![Segmentation runs](docs/images/mlflow_segments.png)

## Repository
| Path | Contents |
|---|---|
| `databricks/notebooks/` | Bronze, silver, gold, late-delivery model and segmentation notebooks |
| `databricks/dashboard/` | The 8 dashboard dataset queries |
| `local/` | The same pipeline in DuckDB and scikit-learn, see [local/README.md](local/README.md) |
| `tests/` | 9 tests comparing the pipeline with independent pandas calculations |
| `tools/make_sample_data.py` | Synthetic Olist-shaped data, so the repo runs without the Kaggle download |
| `docs/` | Business report, data model and metric definitions, methodology |

## Run it locally (Windows or any system)
1. Install the packages: double-click `setup.bat`, or `python -m pip install -r requirements.txt`.
2. Download the data from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`, or run `python tools/make_sample_data.py` for synthetic data.
3. Run everything: double-click `run.bat`, or `python local/run_pipeline.py`.
4. Check it: `python -m pytest -q`.

## Verification
The pipeline was built twice, in PySpark and in DuckDB, and the row counts match at every layer. Of 16 data-quality checks, 15 pass. The one failure (8 delivered orders with no delivery date) is documented and handled, see [docs/methodology.md](docs/methodology.md).

## Honest caveats
The late-delivery model is a screening tool, not a precise predictor. Customer segments overlap (silhouette about 0.3). The data covers one marketplace and no costs, so profit is not measured. Late delivery and bad reviews are associated, not proven cause and effect.

## Data and contact
Data: Olist, "Brazilian E-Commerce Public Dataset by Olist" (Kaggle, CC BY-NC-SA 4.0). Raw data is not stored in this repository.

**Benson M. Merita**, Mathematician and Data Analyst, Nairobi. Founder of Merita Analytics.

- Email: meritaanalytics@gmail.com
- LinkedIn: [benson-merita](https://www.linkedin.com/in/benson-merita/)
- GitHub: [meritaanalytics](https://github.com/meritaanalytics)
- YouTube: [@MeritaAnalytics](https://www.youtube.com/@MeritaAnalytics) (the "Data with Merita" series)
- TikTok: [@MeritaAnalytics](https://www.tiktok.com/@MeritaAnalytics)
- Instagram: [@MeritaAnalytics](https://www.instagram.com/MeritaAnalytics)