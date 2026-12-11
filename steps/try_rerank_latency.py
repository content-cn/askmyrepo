# try_rerank_latency.py
"""Demo for step 2.5: the local reranker against the hosted one, timed on the same 20 real passages."""

import time

import reranker as hosted
import reranker_1_local as local

from askmyrepo_project.keyword_index import KeywordIndex

QUESTION = "Where is the error SL-ORD-409 raised?"
keywords = KeywordIndex("syntax")


def timed(rerank) -> tuple[float, list]:
    """Seconds one rerank of the 20 passages takes, and the 3 it kept."""
    # fresh hits: rerank_top rewrites the scores
    short_list = keywords.search(QUESTION, top_k=20)
    started = time.perf_counter()
    kept = rerank(QUESTION, short_list, keep=3)
    return time.perf_counter() - started, kept


print(f"question: {QUESTION} (20 passages)")
for name, module in [
    (f"local:  {local.MODEL_NAME} on the laptop CPU", local),
    (f"hosted: {hosted.MODEL_NAME} at Pinecone", hosted),
]:
    first, _ = timed(module.rerank_top)
    warm, kept = timed(module.rerank_top)
    print(f"\n{name}")
    print(f"  first call: {first:5.1f} s   every later call: {warm:5.1f} s")
    for hit in kept:
        print(f"  {hit.score:7.4f}  {hit.location}")
