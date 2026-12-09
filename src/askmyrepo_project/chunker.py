# chunker.py
"""Cut the corpus files into chunks: for now, one chunk per file."""

from dataclasses import asdict, dataclass

from askmyrepo_project.manifest import CorpusFile


@dataclass
class Chunk:
    """One passage of one file, with the metadata a search can return."""

    repo: str
    path: str
    language: str
    # the function, class or heading it holds; "" for none
    symbol: str
    start_line: int  # first line in the file, counting from 1
    end_line: int  # last line, inclusive
    commit: str
    # what is embedded and shown: a short header, then the lines
    text: str

    # Build the chunk's unique name: repo:path:start-end.
    @property
    def id(self) -> str:
        """A unique id for the vector store, e.g. shoplite:shoplite/utils/ids.py:1-20."""
        return f"{self.repo}:{self.path}:{self.start_line}-{self.end_line}"

    # Return the chunk's fields as a dict, to save next to its vector.
    def metadata(self) -> dict:
        """Everything except the id, for storing next to the vector."""
        return asdict(self)


# Make one chunk from a range of lines, with a '# File:' header on top.
def make_chunk(
    file: CorpusFile,
    lines: list[str],
    start: int,
    end: int,
    symbol: str = "",
) -> Chunk:
    """Build a chunk from lines start..end (counting from 1, inclusive), under a file header."""
    body = "\n".join(lines[start - 1 : end])
    return Chunk(
        file.repo,
        file.path,
        file.language,
        symbol,
        start,
        end,
        file.commit,
        f"# File: {file.repo}/{file.path}\n\n{body}",
    )


# Turn a whole file into a single chunk.
def whole_file_chunks(file: CorpusFile) -> list[Chunk]:
    """The whole file as one chunk (the simplest thing that works)."""
    lines = file.text.splitlines()
    return [make_chunk(file, lines, 1, max(len(lines), 1))]


# Chunk every file and return all the chunks in one list.
def chunk_files(files: list[CorpusFile]) -> list[Chunk]:
    """Chunk every file."""
    return [chunk for file in files for chunk in whole_file_chunks(file)]
