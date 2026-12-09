# try_paths.py
"""Demo for step 1.3: apply corpus.toml and print the paths it selects."""

from pathlib import Path

from manifest import list_corpus_paths

paths = list_corpus_paths(Path(__file__).parent.parent / "corpus.toml")

for repo in ("shoplite", "shoplite-warehouse"):
    print(f"{repo}: {sum(1 for r, _ in paths if r == repo)} paths")
for repo, path in paths[:4]:
    print(f"  {repo}/{path}")
