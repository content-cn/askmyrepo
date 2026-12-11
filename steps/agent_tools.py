# agent_tools.py
"""The agent's two tools, search_code and query_database, and the numbered sources they return."""

import sqlite3

from askmyrepo_project.agent import Limits, run_agent
from askmyrepo_project.answer import (
    Answer,
    ContractBroken,
    check_contract,
    guard_names,
    link,
)
from askmyrepo_project.database import run_select
from askmyrepo_project.search import Searcher
from askmyrepo_project.tools import Tool, ToolError
from askmyrepo_project.tracing import Tracer
from askmyrepo_project.vector_index import Hit

MAX_SEARCHES = 4  # the search budget for one question
PASSAGES_PER_SEARCH = 5


class Sources:
    """Everything the agent was shown in one run, numbered [1], [2]... in the order it saw them."""

    def __init__(self):
        """No sources yet."""
        # a Hit for a passage, a dict for a query result
        self.items: list[Hit | dict] = []

    # Number a new source.
    def add(self, item) -> int:
        """Number a new source and return its number."""
        self.items.append(item)
        return len(self.items)

    # Say where source [number] came from.
    def describe(self, number: int) -> str:
        """Where source [number] came from: a file and lines, or the SQL that produced it."""
        item = self.items[number - 1]
        if isinstance(item, Hit):
            symbol = f", {item.symbol}" if item.symbol else ""
            return (
                f"{link(item)}  (lines"
                f" {item.start_line}-{item.end_line}{symbol})"
            )
        return f"SQL: {item['sql']}"


# Build the two tools for one question.
def make_tools(
    searcher: Searcher,
    conn: sqlite3.Connection,
    sources: Sources,
    filters: dict | None = None,
    max_searches: int = MAX_SEARCHES,
) -> list[Tool]:
    """Build the two tools for one question; they share its sources and its search budget."""
    searches = {"done": 0}

    def search_code(
        query: str, repo: str = "", folder: str = ""
    ) -> list[dict]:
        """Search ShopLite's and the warehouse's code, schema (models, migrations, SQL views)
        and docs. Returns up to 5 numbered passages, best first. Optional: repo
        ("shoplite" or "shoplite-warehouse") and folder (e.g. "shoplite/services") to narrow it.
        """
        if searches["done"] >= max_searches:
            raise ToolError(
                f"search budget of {max_searches} spent: answer with what you have"
            )
        searches["done"] += 1
        narrowed = dict(filters or {})
        if repo:
            narrowed["repo"] = repo
        if folder:
            narrowed["folder"] = folder.strip("/")
        hits = searcher.search(
            query, filters=narrowed, top_k=PASSAGES_PER_SEARCH
        )
        return [
            {
                "source": sources.add(hit),
                "location": hit.location,
                "version": hit.version,
                "text": hit.text,
            }
            for hit in hits
        ]

    def query_database(sql: str) -> dict:
        """Run one read-only SELECT on ShopLite's SQLite database (at most 50 rows, 2 seconds).
        Use real table and column names from the schema. Returns a numbered result.
        """
        result = run_select(conn, sql)
        return {"source": sources.add({"sql": sql, **result}), **result}

    return [Tool.from_function(search_code), Tool.from_function(query_database)]


# Print each claim with its file and lines, or the SQL behind it.
def render_agent_answer(answer: Answer, sources: Sources) -> str:
    """Each claim with its file and lines, or the SQL behind it; or the refusal."""
    if not answer.answered:
        return f"Not in the code or data I searched: {answer.refusal}"
    return "\n".join(
        f"- {claim.statement}\n    {sources.describe(claim.passage)}"
        for claim in answer.claims
    )


# The same contract as the pipeline, against every source the agent saw.
def check_agent_answer(answer: Answer, sources: Sources) -> None:
    """The same contract as the pipeline: every claim cites a source the agent was shown."""
    check_contract(answer, len(sources.items))


# Run the agent on one question and return its checked answer.
def ask_agent(
    client,
    searcher: Searcher,
    conn: sqlite3.Connection,
    question: str,
    filters: dict | None = None,
    limits: Limits | None = None,
    log=print,
    tracer: Tracer | None = None,
) -> dict:
    """Run the agent on one question; return its checked answer, usage, sources and steps."""
    sources = Sources()
    tools = make_tools(searcher, conn, sources, filters)
    tracer = tracer or Tracer(enabled=False)
    with tracer.run("askmyrepo ask", question) as record:
        run = run_agent(
            client,
            question,
            tools,
            Answer,
            limits or Limits(max_steps=8),
            log=log,
            tracer=tracer,
        )
        record(
            output=run.answer.model_dump() if run.answer else run.stop_reason,
            metadata={
                "stop_reason": run.stop_reason,
                "steps": run.steps,
                "cost_usd": run.cost_usd,
            },
        )
    if run.answer is None:
        raise ContractBroken(f"no answer: {run.stop_reason}")
    check_agent_answer(run.answer, sources)
    texts = [
        item.text if isinstance(item, Hit) else str(item)
        for item in sources.items
    ]
    final = guard_names(run.answer, question, texts)
    described = [
        {
            "location": item.location,
            "version": item.version,
            "text": item.text,
        }
        if isinstance(item, Hit)
        else {"sql": item["sql"], "text": str(item["rows"])}
        for item in sources.items
    ]
    return {
        "answer": final,
        "usage": run.usage,
        "sources": described,
        "steps": run.steps,
        "run": run,
        "source_log": sources,
    }
