# try_upload.py
"""Demo for step 2.3: upload two short passages to a demo namespace, twice, then clear it."""

from askmyrepo_project.chunker import Chunk
from embedder import embed_documents
from vector_index import (
    INDEX_NAME,
    clear_namespace,
    connect,
    open_index,
    upload,
    wait_until_searchable,
)

NAMESPACE = "demo-upload"
texts = {
    "policy/shipping.md": "Shipping is free on orders of 999 rupees or more.",
    "policy/returns.md": "Items can be returned within 30 days.",
}
chunks = [
    Chunk("demo", path, "markdown", "", 1, 1, "demo", text)
    for path, text in texts.items()
]
vectors = embed_documents([chunk.text for chunk in chunks])

index = open_index(connect())
clear_namespace(index, NAMESPACE)
for attempt in (1, 2):
    upload(index, chunks, vectors, NAMESPACE)
    wait_until_searchable(index, NAMESPACE, len(chunks))
    count = index.describe_index_stats().namespaces[NAMESPACE].vector_count
    ids = ", ".join(chunk.id for chunk in chunks)
    print(f"upload {attempt}: {count} records in {NAMESPACE} (ids: {ids})")
clear_namespace(index, NAMESPACE)
print(f"{NAMESPACE} cleared")
