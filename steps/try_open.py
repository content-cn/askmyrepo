# try_open.py
"""Demo for step 2.2: connect to Pinecone and open the index (made on the first run)."""

from vector_index import INDEX_NAME, connect, open_index

pc = connect()
open_index(pc)
info = pc.describe_index(INDEX_NAME)

print(f"index {info.name}: dimension {info.dimension}, metric {info.metric}")
print(
    f"where: {info.spec.serverless.cloud} {info.spec.serverless.region};"
    f" ready: {info.status.ready}"
)
