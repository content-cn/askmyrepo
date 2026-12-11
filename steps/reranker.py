# reranker.py
"""Score passages with a reranker hosted by Pinecone (bge-reranker-v2-m3): the question and each passage are read together."""

import time
from functools import lru_cache

from pinecone import Pinecone
from pinecone.exceptions import RateLimitException

from askmyrepo_project.config import RERANK_MODEL
from askmyrepo_project.vector_index import Hit, connect

MODEL_NAME = RERANK_MODEL
# the model's limit per call; the searches hand on 20
MAX_PASSAGES = 100
# The model reads at most 1,024 tokens of question and passage together;
# "END" cuts the end off a longer passage instead of failing the call (the
# start says what the passage is).
TRUNCATE = "END"
# on a 429 (too many requests a minute), wait, then try again
RETRY_DELAY_SECONDS = 60
MAX_RETRIES = 3


# Make the Pinecone client once and reuse it.
@lru_cache(maxsize=1)
def load_client() -> Pinecone:
    """The Pinecone client, made once. Nothing to download: the model runs at Pinecone."""
    return connect()


# Send one rerank request; on a 429 rate limit, wait and retry.
def rerank_call(client, question: str, texts: list[str], sleep=time.sleep):
    """One rerank call, retried after a pause when Pinecone answers 429."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.inference.rerank(
                model=MODEL_NAME,
                query=question,
                documents=texts,
                top_n=len(texts),
                return_documents=False,
                parameters={"truncate": TRUNCATE},
            )
        except RateLimitException:
            if attempt == MAX_RETRIES:
                raise
            print(
                f"Pinecone rate limit (429); retrying in"
                f" {RETRY_DELAY_SECONDS} s ({attempt + 1}/{MAX_RETRIES})",
                flush=True,
            )
            sleep(RETRY_DELAY_SECONDS)


# Score how well each passage answers the question (0 to 1), in the order given.
def score_passages(
    question: str, texts: list[str], client=None
) -> list[float]:
    """One relevance score per passage, in the order the passages were given."""
    if len(texts) > MAX_PASSAGES:
        raise ValueError(
            f"{len(texts)} passages; the reranker reads at most"
            f" {MAX_PASSAGES}"
        )
    result = rerank_call(client or load_client(), question, texts)
    scores = [0.0] * len(texts)
    # Pinecone returns them best first, each with its original index
    for row in result.data:
        scores[row.index] = float(row.score)
    return scores


# Rerank the short list and keep the best `keep`, with the reranker's scores.
def rerank_top(
    question: str, hits: list[Hit], keep: int = 5, client=None
) -> list[Hit]:
    """Score every (question, passage) pair, keep the best `keep`, with the new scores."""
    if not hits:
        return []
    scores = score_passages(question, [hit.text for hit in hits], client)
    ranked = sorted(
        zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True
    )
    reranked = []
    for score, hit in ranked[:keep]:
        hit.score = score
        reranked.append(hit)
    return reranked
