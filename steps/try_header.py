# try_header.py
"""Demo for step 1.1: build two chunks of stock.py, with their headers."""

from pathlib import Path

from askmyrepo_project.manifest import list_corpus_files
from chunker import make_chunk

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
stock = next(f for f in files if f.path == "shoplite/services/stock.py")
lines = stock.text.splitlines()

print("--- the whole file as one chunk: its first lines")
whole = make_chunk(stock, lines, 1, len(lines))
print("\n".join(whole.text.splitlines()[:4]))

print("--- a chunk of three lines, with its symbol and an import")
start = next(i for i, line in enumerate(lines) if "def reserve_for_order" in line)
part = make_chunk(
    stock,
    lines,
    start + 1,
    start + 3,
    "reserve_for_order",
    "from shoplite.models import Order",
)
print(part.text)
