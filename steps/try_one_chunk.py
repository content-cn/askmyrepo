# try_one_chunk.py
"""Demo for step 4.1: cut one small file into a chunk, and look at it."""

from pathlib import Path

from askmyrepo_project.manifest import list_corpus_files
from chunker import chunk_files

files = list_corpus_files(Path(__file__).parent.parent / "corpus.toml")
file = next(f for f in files if f.path == "shoplite/utils/ids.py")
chunk = chunk_files([file])[0]

print(f"file:     {file.repo}/{file.path} ({len(file.text.splitlines())} lines)")
print(f"id:       {chunk.id}")
print(f"language: {chunk.language}")
print(f"commit:   {chunk.commit}")
print(f"lines:    {chunk.start_line} to {chunk.end_line}")
print("text:")
for line in chunk.text.splitlines():
    print(f"  | {line}")
