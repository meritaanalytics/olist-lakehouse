"""Run the Olist lakehouse locally with DuckDB.

    python local/run_pipeline.py                       # everything, raw files in data/raw
    python local/run_pipeline.py --raw path/to/csvs    # custom raw folder
    python local/run_pipeline.py --steps bronze,silver,gold
    python local/run_pipeline.py --steps ml,segment
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import bronze, silver, gold, config      # noqa: E402

STEPS = ["bronze", "silver", "gold", "export", "ml", "segment"]


def export_gold(con):
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'olist' "
        "AND table_name LIKE 'gold_%' ORDER BY 1").fetchall()]
    for t in tables:
        con.execute(f"COPY {t} TO '{(config.EXPORT_DIR / (t + '.csv')).as_posix()}' (HEADER, DELIMITER ',')")
    print(f"Exported {len(tables)} gold tables to {config.EXPORT_DIR} (open them in Power BI or Excel)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(config.RAW_DIR), help="folder with the 9 Olist CSV files")
    ap.add_argument("--db", default=str(config.DB_PATH), help="DuckDB file to create")
    ap.add_argument("--steps", default="all", help=f"comma list from {STEPS}, or 'all'")
    a = ap.parse_args()
    steps = STEPS if a.steps == "all" else [s.strip() for s in a.steps.split(",")]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        sys.exit(f"Unknown step(s): {bad}. Choose from {STEPS}")

    con = config.connect(a.db)
    t0 = time.time()
    for step in steps:
        print(f"\n=== {step} ===")
        t = time.time()
        if step == "bronze":
            bronze.run(con, a.raw)
        elif step == "silver":
            silver.run(con)
        elif step == "gold":
            gold.run(con)
        elif step == "export":
            export_gold(con)
        elif step == "ml":
            from pipeline import ml_late_delivery
            ml_late_delivery.run(con)
        elif step == "segment":
            from pipeline import segmentation
            segmentation.run(con)
        print(f"[{step} took {time.time() - t:.1f}s]")
    print(f"\nDone in {time.time() - t0:.1f}s. Database: {a.db}")


if __name__ == "__main__":
    main()
