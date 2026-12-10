# try_python.py
"""Demo for step 1.2: cut stock.py on its definitions, and show one chunk in full."""

from pathlib import Path

from askmyrepo_project.manifest import list_corpus_files
from chunker import python_chunks

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
stock = next(f for f in files if f.path == "shoplite/services/stock.py")
chunks = python_chunks(stock)

print(f"{stock.path}: {len(stock.text.splitlines())} lines, {len(chunks)} chunks")
for chunk in chunks:
    print(
        f"  lines {chunk.start_line:>3}-{chunk.end_line:<3}"
        f" {chunk.symbol or '(the lines between)'}"
    )

print()
for chunk in chunks:
    if chunk.symbol == "reserve_for_order":
        print(f"--- the chunk for {chunk.symbol}: lines {chunk.start_line}-{chunk.end_line}")
        print(chunk.text)
