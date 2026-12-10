# try_answer_hit.py
"""Demo for step 2.1: test two passages of stock.py against a question answered by release_stale_reservations."""

from pathlib import Path

from askmyrepo_project.manifest import list_corpus_files
from chunker import python_chunks
from evaluate import is_answer_hit, is_hit
from vector_index import Hit

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
stock = next(f for f in files if f.path == "shoplite/services/stock.py")
sources = [
    {"repo": "shoplite", "path": "shoplite/services/stock.py", "symbol": "release_stale_reservations"}
]
print("the answer is in: stock.py, release_stale_reservations")

for chunk in python_chunks(stock):
    if chunk.symbol in ("reserve_for_order", "release_stale_reservations"):
        hit = Hit(
            1.0,
            chunk.repo,
            chunk.path,
            chunk.language,
            chunk.symbol,
            chunk.start_line,
            chunk.end_line,
            chunk.commit,
            chunk.text,
        )
        print(
            f"passage holds {chunk.symbol}: is_hit {is_hit([hit], sources)},"
            f" is_answer_hit {is_answer_hit([hit], sources)}"
        )
