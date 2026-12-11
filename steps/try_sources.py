# try_sources.py
"""Demo for step 2.1: a passage and a query result, numbered in one list and described."""

from agent_tools import Sources

from askmyrepo_project.vector_index import Hit

sources = Sources()
passage = Hit(
    score=0.8,
    repo="shoplite",
    path="shoplite/api/reports.py",
    language="python",
    symbol="low_stock",
    start_line=44,
    end_line=48,
    commit="abc1234",
    text="...",
    version="2.0",
    latest=True,
)
first = sources.add(passage)
second = sources.add(
    {
        "sql": "SELECT COUNT(*) FROM payments WHERE status = 'declined'",
        "columns": ["COUNT(*)"],
        "rows": [[26]],
    }
)
for number in (first, second):
    print(f"[{number}] {sources.describe(number)}")
