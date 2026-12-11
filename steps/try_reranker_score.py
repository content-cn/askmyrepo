# try_reranker_score.py
"""Demo for step 2.3: the reranker reads a question with each of two passages and scores them."""

from reranker import MODEL_NAME, score_passages

question = "How much does shipping cost?"
passages = [
    "def shipping_rate_for(total):\n    return 0 if total >= 999 else 49",
    'def reserve_for_order(order):\n    """Hold stock for every line."""',
]
print(f"model: {MODEL_NAME} (hosted by Pinecone: nothing to download)")
print(f"question: {question}")
for score, passage in zip(score_passages(question, passages), passages, strict=True):
    print(f"{score:.4f}  {passage.splitlines()[0]}")
