"""Small helpers shared by the ML steps."""
import os
import mlflow
from .config import ROOT


def save_table(con, df, name):
    """Write a pandas DataFrame to the project database as workspace.olist.<name>."""
    con.register("_tmp_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0]
    print(f"{name}: {n:,} rows")


def setup_mlflow(experiment):
    """Track runs locally.

    Default: a SQLite file (view with: python -m mlflow ui --backend-store-uri sqlite:///mlflow.db).
    If SQLAlchemy cannot load (for example it is blocked by a Windows Application Control policy),
    fall back to MLflow's plain folder store in ./mlruns (view with: python -m mlflow ui --backend-store-uri mlruns).
    Set MLFLOW_TRACKING_URI to override both.
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        try:
            import sqlalchemy  # noqa: F401
            uri = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
        except ImportError:
            uri = (ROOT / "mlruns").as_uri()
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            print(f"[mlflow] SQLAlchemy unavailable, using the folder store at {uri}")
    elif uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    print(f"[mlflow] tracking to {uri}")
