# try_missing_name.py
"""Demo for step 2.1: search for a function that does not exist, and look for its name."""

from pathlib import Path

from askmyrepo_project import vector_index
from askmyrepo_project.manifest import list_corpus_files

NAME = "reserve_stock_for_cart"
question = f"What does {NAME}() do?"

index = vector_index.open_index(vector_index.connect())
hits = vector_index.search_by_meaning(index, question, "syntax", top_k=5)
print(f"Question: {question}")
for n, hit in enumerate(hits, start=1):
    mention = "mentions " + NAME if NAME in hit.text else "no " + NAME
    print(
        f"[{n}] {hit.score:.4f}  {hit.location}  ({hit.symbol or '-'})  {mention}"
    )

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
count = sum(NAME in f.text for f in files)
print(f"Files in the corpus that mention {NAME}: {count} of {len(files)}")
