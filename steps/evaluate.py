# evaluate.py
"""Measure search quality: did a right file come back in the top 5 for each labelled question?"""

import json
import time
from datetime import datetime
from pathlib import Path

from askmyrepo_project.config import RUNS_DIR
from askmyrepo_project.vector_index import Hit


# Read the labelled questions from questions.jsonl.
def load_questions(path: Path) -> list[dict]:
    """Read questions.jsonl: one {"id", "question", "sources"} per line."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


# True if any returned passage is from a file that answers the question.
def is_hit(hits: list[Hit], sources: list[dict]) -> bool:
    """True if any returned passage comes from one of the files that answer the question."""
    wanted = {
        (source["repo"], source["path"]) for source in sources
    }
    return any((hit.repo, hit.path) in wanted for hit in hits)


# Search every question and count how many found a right file.
def measure_recall(
    questions: list[dict], search, top_k: int = 5
) -> dict:
    """Search every question; search(question) returns hits, best first."""
    rows = []
    for q in questions:
        started = time.perf_counter()
        hits = search(q["question"])[:top_k]
        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "hit": is_hit(hits, q["sources"]),
                "seconds": round(time.perf_counter() - started, 3),
                "returned": [
                    {
                        "location": h.location,
                        "symbol": h.symbol,
                        "score": round(h.score, 4),
                    }
                    for h in hits
                ],
            }
        )
    hits_count = sum(row["hit"] for row in rows)
    return {
        "top_k": top_k,
        "questions": len(rows),
        "hits": hits_count,
        "recall": round(hits_count / len(rows), 3) if rows else 0.0,
        "rows": rows,
    }


# Save the result as a JSON file in runs/ and return its path.
def save_run(
    result: dict, name: str, runs_dir: Path = RUNS_DIR
) -> Path:
    """Save a run as runs/<date-time>-<name>.json and return the path."""
    runs_dir.mkdir(exist_ok=True)
    path = (
        runs_dir / f"{datetime.now():%Y-%m-%d-%H%M%S}-{name}.json"
    )
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
