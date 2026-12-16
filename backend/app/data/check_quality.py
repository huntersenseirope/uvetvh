"""Data quality audit for raw daily prices (DuckDB SQL on Parquet).

Run from repo root:  python backend/app/data/check_quality.py
Research / paper trading only. Not financial advice.
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[3]
PQ = (ROOT / "data" / "raw" / "prices_daily.parquet").as_posix()

con = duckdb.connect()
con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{PQ}')")


def show(title, sql):
    print(f"\n=== {title} ===")
    out = con.execute(sql).df()
    print("(none, good)" if out.empty else out.to_string(index=False))


show("1. Overview", """
    SELECT count(*) AS rows, count(DISTINCT ticker) AS tickers,
           count(DISTINCT date) AS days, min(date) AS first, max(date) AS last
    FROM prices""")

show("2. Duplicate (date, ticker) rows - expect none", """
    SELECT ticker, date, count(*) AS n FROM prices
    GROUP BY ticker, date HAVING count(*) > 1""")

show("3. Missing values per column - expect all zeros", """
    SELECT count(*) FILTER (WHERE open IS NULL) AS open_null,
           count(*) FILTER (WHERE high IS NULL) AS high_null,
           count(*) FILTER (WHERE low IS NULL) AS low_null,
           count(*) FILTER (WHERE close IS NULL) AS close_null,
           count(*) FILTER (WHERE adj_close IS NULL) AS adj_close_null,
           count(*) FILTER (WHERE volume IS NULL) AS volume_null
    FROM prices""")

show("4. Impossible prices - expect none", """
    SELECT ticker, date, open, high, low, close, adj_close FROM prices
    WHERE open <= 0 OR close <= 0 OR adj_close <= 0
       OR high < low OR high < close OR low > close
    LIMIT 20""")

show("5. Zero-volume days - expect none", """
    SELECT ticker, count(*) AS zero_volume_days FROM prices
    WHERE volume = 0 GROUP BY ticker""")

show("6. Tickers present per date - expect 50 on every day", """
    SELECT n_tickers, count(*) AS days FROM (
        SELECT date, count(*) AS n_tickers FROM prices GROUP BY date)
    GROUP BY n_tickers ORDER BY n_tickers""")

show("7. Biggest one-day moves (|return| > 20%) - inspect by hand", """
    WITH r AS (
        SELECT ticker, date, adj_close,
               adj_close / lag(adj_close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS ret
        FROM prices)
    SELECT ticker, date, round(ret * 100, 1) AS ret_pct FROM r
    WHERE abs(ret) > 0.20 ORDER BY abs(ret) DESC LIMIT 20""")
