"""Bronze: load the 9 raw CSVs as-is (all text), plus ingestion metadata."""
from pathlib import Path
from .config import RAW_FILES, count


def run(con, raw_dir):
    raw_dir = Path(raw_dir)
    for name, file in RAW_FILES.items():
        path = raw_dir / file
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Put the 9 Olist CSVs in {raw_dir} "
                                    f"(or run: python tools/make_sample_data.py)")
        con.execute(f"""
            CREATE OR REPLACE TABLE bronze_{name} AS
            SELECT * EXCLUDE (filename), filename AS _source_file, now() AS _ingested_at
            FROM read_csv(?, header = true, all_varchar = true, quote = '"', escape = '"', filename = true)
        """, [path.as_posix()])
        print(f"bronze_{name}: {count(con, 'bronze_' + name):,} rows")
