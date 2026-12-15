# Run the whole project locally (Windows 11, VS Code)

## The easy way (no typing in a terminal)
1. **Once:** double-click `setup.bat`. It creates the environment and installs everything (a few minutes).
2. Put the 9 Olist CSV files in `data\raw\` (or pick **5. Make sample data** in step 4 below).
3. **Run everything:** double-click `run.bat`.
4. **Or use the buttons in VS Code:** open the **Run and Debug** panel (the play-with-bug icon, `Ctrl+Shift+D`), choose a
   configuration from the dropdown and press the green play button (`F5`):
   1. Run the whole pipeline
   2. Data steps only
   3. Models only
   4. Run the tests
   5. Make sample data
   6. Open the MLflow experiments page (then browse to http://127.0.0.1:5000)

The rest of this page explains the same steps with terminal commands.

The same bronze, silver and gold logic as the Databricks version, written in SQL on **DuckDB**, plus the two
scikit-learn models tracked with **MLflow**. No Spark, Java or Hadoop needed.

## 1. One-time setup
1. Install **Python 3.11 or newer** from python.org (tick **Add python.exe to PATH**) and **VS Code** with the *Python* extension.
2. Open this folder in VS Code (File > Open Folder), then open a terminal (Terminal > New Terminal, PowerShell).
3. Create and activate a virtual environment, then install the packages:
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell blocks the activation script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
4. In VS Code press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick the `.venv` one.

## 2. Get the data
- **Real data:** copy the 9 Olist CSV files from Kaggle into `data\raw\`.
- **No download yet?** Generate a small look-alike dataset (synthetic, with planted problems): `python tools\make_sample_data.py`

## 3. Run
```powershell
python local\run_pipeline.py                       # everything
python local\run_pipeline.py --steps bronze,silver,gold
python local\run_pipeline.py --steps ml,segment    # models only
```
Outputs: the database `data\olist.duckdb` (tables in `workspace.olist`, same names as on Databricks) and CSV copies of
every gold table in `data\exports\` (open them in Power BI or Excel).

## 4. Check it works
```powershell
python -m pytest -q
```
The tests compare the pipeline's revenue, late rate and repeat-customer numbers with an independent pandas calculation made straight from the raw CSVs.

## 5. Look at the experiments
```powershell
python -m mlflow ui --backend-store-uri mlruns
```
Then open http://127.0.0.1:5000 to compare the model runs.

## 6. Query the tables yourself
```python
import duckdb
con = duckdb.connect()
con.execute("ATTACH 'data/olist.duckdb' AS workspace (READ_ONLY)")
print(con.sql("SELECT * FROM workspace.olist.gold_agg_monthly_revenue").df())
```

## Databricks versus local
| Databricks | Local |
|---|---|
| Unity Catalog `workspace.olist` | DuckDB file, same `workspace.olist` names |
| PySpark notebooks `databricks/notebooks/01-03` | SQL in `local/pipeline/bronze.py`, `silver.py`, `gold.py` |
| Databricks Job (bronze, silver, gold) | `local/run_pipeline.py` |
| AI/BI dashboard | CSV exports for Power BI |
| MLflow on Databricks | MLflow with a local SQLite file |

## If Windows says "blocked by an Application Control policy"
Some laptops block the newest versions of packages that contain compiled files. `requirements.txt` already pins versions that load.
If another package is blocked, install an older version with `.venv\Scripts\python.exe -m pip install "<package>==<older version>"`.
(Use `python -m pip`, because the small `pip.exe` launcher can be blocked too.)
