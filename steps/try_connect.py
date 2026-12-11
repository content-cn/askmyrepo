# try_connect.py
"""Demo for step 1.1: a read-only file alone still allows a temporary table; the authorizer denies it."""

import sqlite3
import tempfile
from pathlib import Path

from database import connect_read_only


def attempt(conn: sqlite3.Connection, sql: str) -> str:
    """Run one statement and say what happened."""
    try:
        rows = conn.execute(sql).fetchall()
        return f"ok      {rows}" if rows else "ok"
    except sqlite3.Error as exc:
        return f"refused {exc}"


with tempfile.TemporaryDirectory() as folder:
    db = Path(folder) / "shop.db"
    with sqlite3.connect(db) as setup:
        setup.execute("CREATE TABLE orders (id INTEGER, status TEXT)")
        setup.execute("INSERT INTO orders VALUES (1, 'paid'), (2, 'shipped')")
    plain = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    guarded = connect_read_only(db)
    for sql in [
        "SELECT COUNT(*) FROM orders",
        "DELETE FROM orders",
        "CREATE TEMP TABLE notes (x)",
        "ATTACH DATABASE ':memory:' AS other",
    ]:
        print(sql)
        print(f"  read-only file only: {attempt(plain, sql)}")
        print(f"  connect_read_only:   {attempt(guarded, sql)}")
    plain.close()
    guarded.close()
