# vector_index.py
"""The Pinecone vector database: create the index, upload vectors, search by meaning."""

import os
import time
from dataclasses import dataclass, fields

from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import NotFoundException

from askmyrepo_project.chunker import Chunk
from askmyrepo_project.embedder import DIMENSIONS, embed_question

# 768 numbers: the index is made for gemini-embedding-2
INDEX_NAME = "askmyrepo-gemini"
# Gemini Embedding 2 vectors are compared by cosine
METRIC = "cosine"
# the only region on Pinecone's free Starter plan
CLOUD, REGION = "aws", "us-east-1"
UPLOAD_BATCH = 100  # records per upsert call
READY_TIMEOUT_S = 60  # longest wait for new records to appear


# Connect to Pinecone with PINECONE_API_KEY.
def connect() -> Pinecone:
    """A Pinecone client, using PINECONE_API_KEY."""
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is not set (copy .env.example to"
            " .env)"
        )
    return Pinecone(api_key=api_key)


# Open the index, creating it first if it doesn't exist.
def open_index(
    pc: Pinecone, name: str = INDEX_NAME, metric: str = METRIC
):
    """Open the index, creating it first if it doesn't exist."""
    if not pc.has_index(name):
        pc.create_index(
            name=name,
            dimension=DIMENSIONS,
            metric=metric,
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )
    return pc.Index(name)


# Delete every vector in one namespace.
def clear_namespace(index, namespace: str) -> None:
    """Delete every vector in one namespace, so a reindex starts from nothing."""
    try:
        index.delete(delete_all=True, namespace=namespace)
    except NotFoundException:
        pass  # the namespace doesn't exist yet


# Store each chunk's vector in Pinecone, with its metadata.
def upload(
    index,
    chunks: list[Chunk],
    vectors: list[list[float]],
    namespace: str,
) -> None:
    """Store each chunk's vector with its metadata (where it came from, and its text)."""
    records = [
        {
            "id": chunk.id,
            "values": vector,
            "metadata": chunk.metadata(),
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    for start in range(0, len(records), UPLOAD_BATCH):
        index.upsert(
            vectors=records[start : start + UPLOAD_BATCH],
            namespace=namespace,
        )


# Wait until Pinecone shows all the uploaded vectors.
def wait_until_searchable(
    index, namespace: str, expected: int, sleep=time.sleep
) -> None:
    """Wait until Pinecone reports every uploaded vector (new writes take a moment to appear)."""
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        stats = index.describe_index_stats()
        count = (
            stats.namespaces[namespace].vector_count
            if namespace in stats.namespaces
            else 0
        )
        if count >= expected:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"only {count} of {expected} vectors visible after "
                f"{READY_TIMEOUT_S} s"
            )
        sleep(2)


@dataclass
class Hit:
    """One passage that came back from a search, with its score."""

    score: float
    repo: str
    path: str
    language: str
    symbol: str
    start_line: int
    end_line: int
    commit: str
    text: str
    version: str = ""  # the release the passage comes from, e.g. "2.0"
    # False for an older release (not the code on disk)
    latest: bool = True

    # Where the passage is, e.g. path/to/file.py:43-53.
    @property
    def location(self) -> str:
        """Where the passage is, e.g. shoplite/shoplite/services/stock.py:43-53."""
        return f"{self.repo}/{self.path}:{self.start_line}-{self.end_line}"

    # The same id as the chunk it came from.
    @property
    def id(self) -> str:
        """The same id as the chunk it came from, e.g. shoplite@2.0:shoplite/utils/ids.py:18-20."""
        return f"{self.repo}@{self.version}:{self.path}:{self.start_line}-{self.end_line}"


# Embed the question and return the closest passages, best first.
def search_by_meaning(
    index,
    question: str,
    namespace: str,
    top_k: int = 5,
    metadata_filter: dict | None = None,
) -> list[Hit]:
    """The top_k passages closest in meaning to the question, best first. metadata_filter, in
    Pinecone's filter language (see search.pinecone_filter), narrows them first.
    """
    result = index.query(
        vector=embed_question(question),
        top_k=top_k,
        namespace=namespace,
        filter=metadata_filter,
        include_metadata=True,
    )
    return [
        to_hit(match.score, match.metadata)
        for match in result.matches
    ]


# Turn one Pinecone match into a Hit.
def to_hit(score: float, metadata: dict) -> Hit:
    """Build a Hit; Pinecone returns stored numbers as floats, so line numbers become ints again.
    Fields a Hit doesn't have (e.g. folders) are skipped; vectors stored before versions existed
    have no version, so they read as version "" and latest.
    """
    known = {field.name for field in fields(Hit)}
    values = {key: value for key, value in metadata.items() if key in known}
    values["start_line"] = int(values["start_line"])
    values["end_line"] = int(values["end_line"])
    return Hit(score=score, **values)
