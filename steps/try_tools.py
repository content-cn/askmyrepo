# try_tools.py
"""Demo for step 2.2: the two tools called by name, as the agent calls them; the budget runs out."""

import sqlite3
import tempfile
from pathlib import Path

from agent_tools import Sources, make_tools

from askmyrepo_project.database import connect_read_only
from askmyrepo_project.tools import run_tool
from askmyrepo_project.vector_index import Hit


class StandInSearcher:
    """A stand-in for the real search: one passage for any question (no key, no index)."""

    def search(self, query: str, filters=None, top_k: int = 5) -> list[Hit]:
        """Return one passage."""
        return [
            Hit(
                score=0.8,
                repo="shoplite",
                path="shoplite/services/stock.py",
                language="python",
                symbol="",
                start_line=1,
                end_line=9,
                commit="abc1234",
                text="...",
                version="2.0",
                latest=True,
            )
        ]


with tempfile.TemporaryDirectory() as folder:
    db = Path(folder) / "shop.db"
    with sqlite3.connect(db) as setup:
        setup.execute("CREATE TABLE orders (id INTEGER, status TEXT)")
        setup.execute("INSERT INTO orders VALUES (1, 'paid'), (2, 'shipped')")
    sources = Sources()
    tools = {
        t.name: t
        for t in make_tools(StandInSearcher(), connect_read_only(db), sources)
    }
    for name, tool in tools.items():
        print(f"tool {name}: {tool.description.splitlines()[0]}")
    for n in range(1, 6):
        reply = run_tool(tools, "search_code", {"query": f"stock, try {n}"})
        print(
            f"search {n}: "
            + (
                f"source {reply['result'][0]['source']}"
                if "result" in reply
                else reply["error"]
            )
        )
    reply = run_tool(
        tools, "query_database", {"sql": "SELECT COUNT(*) FROM orders"}
    )
    print(
        f"query: source {reply['result']['source']},"
        f" rows {reply['result']['rows']}"
    )
