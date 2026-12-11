# try_readonly.py
"""Demo for step 1.2: what the read-only SQL tool lets through, on a small database of its own."""

import sqlite3
import tempfile
from pathlib import Path

from database import connect_read_only, run_select

from askmyrepo_project.tools import ToolError

QUERIES = [
    "SELECT status, COUNT(*) FROM orders GROUP BY status",
    "DELETE FROM orders",
    "SELECT 1; DROP TABLE orders",
    "WITH doomed AS (SELECT 1) DELETE FROM orders",
    "SELECT * FROM pragma_table_info('orders')",
    "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n)"
    " SELECT COUNT(*) FROM n",
]

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "demo.db"
    setup = sqlite3.connect(path)
    setup.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT)")
    setup.executemany(
        "INSERT INTO orders (status) VALUES (?)",
        [("paid",), ("shipped",), ("shipped",)],
    )
    setup.commit()
    setup.close()
    conn = connect_read_only(path)
    for sql in QUERIES:
        try:
            result = run_select(conn, sql)
            print(f"ok      {sql}\n        -> {result['rows']}")
        except ToolError as exc:
            print(f"refused {sql}\n        -> {exc}")
    conn.close()
