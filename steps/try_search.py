# try_search.py
"""Demo for step 2.4: store three passages in a demo namespace, ask one question, then clear it."""

from askmyrepo_project.chunker import Chunk
from embedder import embed_documents
from vector_index import (
    clear_namespace,
    connect,
    open_index,
    search_by_meaning,
    upload,
    wait_until_searchable,
)

NAMESPACE = "demo-search"
passages = [
    ("policy/shipping.md", "markdown", "Shipping is free on orders of 999 rupees or more."),
    ("policy/returns.md", "markdown", "Items can be returned within 30 days."),
    ("shop/stock.py", "python", "def reserve_stock(sku, quantity):\n    ..."),
]
chunks = [
    Chunk("demo", path, language, "", 1, text.count("\n") + 1, "demo", text)
    for path, language, text in passages
]
vectors = embed_documents([chunk.text for chunk in chunks])

index = open_index(connect())
clear_namespace(index, NAMESPACE)
upload(index, chunks, vectors, NAMESPACE)
wait_until_searchable(index, NAMESPACE, len(chunks))

question = "What does delivery cost?"
print(f"question: {question}")
for hit in search_by_meaning(index, question, NAMESPACE):
    print(f"  {hit.score:.4f}  {hit.location}")
clear_namespace(index, NAMESPACE)
print(f"{NAMESPACE} cleared")
