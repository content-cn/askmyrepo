# try_whole_files.py
"""Demo for step 4.1: chunk every file the manifest lists."""

from pathlib import Path

from chunker import chunk_files

from askmyrepo_project.manifest import list_corpus_files

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
chunks = chunk_files(files)

print(f"{len(chunks)} chunks, one per file")
print("the three longest:")
for chunk in sorted(chunks, key=lambda c: -len(c.text))[:3]:
    print(f"  {len(chunk.text):>7,} characters  {chunk.id}")
print("the first lines of one chunk:")
for line in chunks[0].text.splitlines()[:3]:
    print(f"  {line}")
