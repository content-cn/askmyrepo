# try_version_filter.py
"""Demo for step 1.2: the stale question searched across every version, then in the newest only."""

from askmyrepo_project.keyword_index import KeywordIndex
from askmyrepo_project.search import Searcher, pinecone_filter
from askmyrepo_project.vector_index import connect, open_index

QUESTION = (
    "When does checkout take units out of stock, and which function does it call?"
)
searcher = Searcher(open_index(connect()), KeywordIndex("syntax"), "syntax")
print(f"Question: {QUESTION}")
for label, filters in [("every version", {}), ("newest only", {"latest": True})]:
    print(f"\n{label}: filters {filters}, Pinecone filter {pinecone_filter(filters)}")
    for hit in searcher.search(QUESTION, "meaning", filters):
        print(
            f"  {hit.score:.4f}  {hit.location}  v{hit.version}"
            f"  ({hit.symbol or '-'})"
        )
