# try_gemini_embed.py
"""Demo for step 1.2: make the Gemini client, then embed two passages and a question."""

import time

import numpy as np
from embedder import (
    DIMENSIONS,
    MODEL_NAME,
    embed_documents,
    embed_question,
    load_model,
)

started = time.perf_counter()
load_model()
print(
    f"{MODEL_NAME}: ready in {time.perf_counter() - started:.2f} s"
    " (nothing to download or load)"
)

passages = [
    "Shipping is free on orders of 999 rupees or more.",
    "def reserve_stock(sku, quantity):",
]
started = time.perf_counter()
vectors = np.array(embed_documents(passages))
question = np.array(embed_question("How much does shipping cost?"))
print(
    f"2 passages and 1 question embedded in"
    f" {time.perf_counter() - started:.2f} s"
)
print(
    f"{vectors.shape[1]} numbers each (DIMENSIONS = {DIMENSIONS}),"
    f" length {np.linalg.norm(question):.4f}"
)
print(f"question vs shipping:   {question @ vectors[0]:.3f}")
print(f"question vs stock code: {question @ vectors[1]:.3f}")
