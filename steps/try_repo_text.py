# try_repo_text.py
"""Demo for step 2.1: build the whole-repository text, with no model call."""

from pathlib import Path

from baseline import repository_text

from askmyrepo_project.manifest import list_corpus_files

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
text = repository_text(files)

print(
    f"{len(files)} files joined into {len(text):,} characters,"
    f" {len(text.splitlines()):,} lines"
)
print("It starts:")
print("\n".join(text.splitlines()[:4]))
