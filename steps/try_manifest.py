# try_manifest.py
"""Demo for step 1.1: read corpus.toml and print what it holds."""

import tomllib
from pathlib import Path

with open(Path(__file__).parent.parent / "corpus.toml", "rb") as f:
    manifest = tomllib.load(f)

for repo in manifest["repository"]:
    print(f"{repo['name']}: path {repo['path']}")
    print(f"  include {repo['include']}")
    print(f"  exclude {repo.get('exclude', [])}")
