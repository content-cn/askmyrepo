# try_files.py
"""Demo for step 1.4: every file the manifest selects, then the totals."""

from pathlib import Path

from manifest import list_corpus_files

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")

for f in files:
    print(f"{f.repo}/{f.path}")
print(f"\n{len(files)} files, {sum(len(f.text) for f in files):,} characters")
