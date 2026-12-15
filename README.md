# Olist lakehouse: data engineering, analytics and data science

Draft. The final README (findings, screenshots, architecture diagram) is written when the project is complete.

- `databricks/` : the Databricks Free Edition version (PySpark notebooks, dashboard queries)
- `local/` : the same project running on a laptop with DuckDB, scikit-learn and MLflow. See `local/README.md`
- `tools/make_sample_data.py` : synthetic Olist-shaped data, so the repo runs without the Kaggle download
- `tests/` : pipeline checks against an independent pandas calculation
