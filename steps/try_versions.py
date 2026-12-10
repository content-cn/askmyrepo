# try_versions.py
"""Demo for step 1.1: apply the manifest, count the files of each version, and find checkout.py twice."""

from collections import Counter
from pathlib import Path

from manifest import list_corpus_files

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
counts = Counter((f.repo, f.version, f.latest) for f in files)
for (repo, version, latest), count in sorted(counts.items()):
    newest = "  (newest)" if latest else ""
    print(f"{repo:<20} version {version}: {count:>3} files{newest}")

for version in ("2.0", "1.1"):
    checkout = next(
        f
        for f in files
        if f.path == "shoplite/services/checkout.py" and f.version == version
    )
    print(
        f"checkout.py in {version}: commit {checkout.commit},"
        f" {len(checkout.text.splitlines())} lines"
    )
