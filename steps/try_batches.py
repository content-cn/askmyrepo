# try_batches.py
"""Demo for step 1.3: split the 68 files into batches, with no API call."""

from pathlib import Path

from askmyrepo_project.chunker import chunk_files
from askmyrepo_project.manifest import list_corpus_files
from embedder import BATCH_TOKENS, estimate_tokens, make_batches

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
texts = [f"title: none | text: {chunk.text}" for chunk in chunk_files(files)]
batches = make_batches(texts)

total = sum(estimate_tokens(text) for text in texts)
print(f"{len(texts)} texts, about {total:,} tokens by the estimate")
print(f"{len(batches)} batches of at most {BATCH_TOKENS:,} tokens:")
for number, batch in enumerate(batches, 1):
    tokens = sum(estimate_tokens(text) for text in batch)
    print(f"  batch {number}: {len(batch):>2} texts, about {tokens:,} tokens")
