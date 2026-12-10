# try_other_files.py
"""Demo for step 1.3: cut a Markdown file and a SQL file from ShopLite."""

from pathlib import Path

from askmyrepo_project.manifest import list_corpus_files
from chunker import syntax_chunks

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
for path in ("docs/architecture.md", "sql/reporting_views.sql"):
    file = next(f for f in files if f.path == path)
    chunks = syntax_chunks(file)
    count = f"{len(chunks)} chunk" + ("s" if len(chunks) != 1 else "")
    print(f"{path} ({file.language}, {len(file.text.splitlines())} lines): {count}")
    for chunk in chunks:
        print(f"  lines {chunk.start_line:>3}-{chunk.end_line:<3} {chunk.symbol}".rstrip())
