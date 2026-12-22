"""Print random rows to judge the filter by eye.

  sample.py 20                 20 kept rows
  sample.py 8 dropped          8 dropped rows for each reason
  add a number at the end to change the random seed
"""
import pathlib
import sys

import duckdb

ROOT = pathlib.Path(__file__).resolve().parent
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
dropped = "dropped" in sys.argv
seed = int(sys.argv[-1]) if len(sys.argv) > 2 and sys.argv[-1].isdigit() else 1
file, group = ("dropped", "reason") if dropped else ("rows", "source")
rows = duckdb.sql(f"""
    select {group}, kind, title, source_line, text from '{ROOT}/data/{file}.parquet'
    qualify row_number() over (partition by {group} order by hash(id || {seed})) <= {n} order by 1""").fetchall()
last = None
for g, kind, title, source_line, text in rows:
    if g != last:
        print(f"\n=== {g}")
        last = g
    print(f"- [{kind}] {title}: {text[:220]}" + (f"  <{source_line[:80]}>" if source_line else ""))
