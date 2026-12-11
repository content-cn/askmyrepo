# reranker_1_local.py
"""A reranker that runs on this laptop: Qwen3-Reranker-0.6B reads the question and each passage together."""

from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder

from askmyrepo_project.vector_index import Hit

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
# only the start of a long passage is read
MAX_TOKENS = 512
# pairs are scored four at a time: batches waste less time padding
# short passages
BATCH_SIZE = 4


# Load the model once and keep it: loading is the slow part.
@lru_cache(maxsize=1)
def load_model() -> CrossEncoder:
    """Load the model once (the first call downloads it, about 1.2 GB)."""
    model = CrossEncoder(MODEL_NAME, model_kwargs={"dtype": torch.float32})
    model.max_length = MAX_TOKENS
    return model


# Rerank the short list and keep the best `keep`, with the reranker's scores.
def rerank_top(
    question: str, hits: list[Hit], keep: int = 5, model=None
) -> list[Hit]:
    """Score every (question, passage) pair, keep the best `keep`, with the new scores."""
    if not hits:
        return []
    model = model or load_model()
    scores = model.predict(
        [(question, hit.text) for hit in hits], batch_size=BATCH_SIZE
    )
    ranked = sorted(
        zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True
    )
    reranked = []
    for score, hit in ranked[:keep]:
        hit.score = float(score)
        reranked.append(hit)
    return reranked
