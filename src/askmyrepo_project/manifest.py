# manifest.py
"""Which files AskMyRepo reads: the manifest, and the code that applies it."""

import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path


# Convert a pattern like **/*.py into a regex that can test paths.
def pattern_to_regex(pattern: str) -> re.Pattern:
    """Turn a pattern such as docs/** or **/*.py into a regular expression."""
    regex = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            # any number of folders, including none
            regex += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            regex += ".*"
            i += 2
        elif pattern[i] == "*":
            regex += "[^/]*"  # anything inside one folder
            i += 1
        else:
            regex += re.escape(pattern[i])
            i += 1
    return re.compile(regex + "$")


# Check if a path fits any of the given patterns.
def matches_any(path: str, patterns: list[str]) -> bool:
    """True if the path matches at least one pattern."""
    return any(
        pattern_to_regex(pattern).match(path)
        for pattern in patterns
    )


# Run a git command inside a repo and return its output.
def git(repo_dir: Path, *args: str) -> str:
    """Run a git command in a repository and return what it prints."""
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


# List every file git tracks at one version (a branch, tag or commit).
def tracked_files(repo_dir: Path, ref: str = "HEAD") -> list[str]:
    """Every file Git tracks at this ref (a branch, tag or commit), sorted."""
    return sorted(
        git(
            repo_dir, "ls-tree", "-r", "--name-only", ref
        ).splitlines()
    )


# Read the list of repositories from corpus.toml.
def load_manifest(manifest_path: Path) -> list[dict]:
    """Read the [[repository]] blocks from corpus.toml."""
    with open(manifest_path, "rb") as f:
        return tomllib.load(f)["repository"]


# For each repo, keep tracked files that match include and not exclude.
def list_corpus_paths(manifest_path: Path) -> list[tuple[str, str]]:
    """Apply the manifest: every included, not excluded, tracked path of every repository."""
    paths = []
    for repo in load_manifest(manifest_path):
        repo_dir = (manifest_path.parent / repo["path"]).resolve()
        if not (repo_dir / ".git").exists():
            raise FileNotFoundError(
                f"{repo['name']}: no Git repository at {repo_dir}"
            )
        for path in tracked_files(repo_dir):
            excluded = matches_any(path, repo.get("exclude", []))
            if matches_any(path, repo["include"]) and not excluded:
                paths.append((repo["name"], path))
    return paths


LANGUAGES = {
    ".py": "python",
    ".md": "markdown",
    ".sql": "sql",
    ".json": "json",
    ".toml": "toml",
}


@dataclass
class CorpusFile:
    """One file to index, and where it came from."""

    # the repository's name in corpus.toml, e.g. "shoplite"
    repo: str
    # the path inside the repository, e.g.
    # "shoplite/services/stock.py"
    path: str
    language: str  # python, markdown, sql, json, toml or text
    # the last commit that changed the file (short hash)
    commit: str
    text: str  # the file's contents at that version
    version: str = ""  # the release it belongs to, e.g. "2.0"
    # True for the newest version listed for its repository
    latest: bool = True


# Get the short hash of the last commit, up to that version, that changed a file.
def last_commit(repo_dir: Path, path: str, ref: str = "HEAD") -> str:
    """The short hash of the last commit up to ref that changed this file."""
    return git(
        repo_dir, "log", "-1", "--format=%h", ref, "--", path
    ).strip()


# Turn the selected paths of every listed version into files.
def list_corpus_files(manifest_path: Path) -> list[CorpusFile]:
    """Apply the manifest: every included, not excluded file of every repository and version."""
    files = []
    for repo in load_manifest(manifest_path):
        repo_dir = (manifest_path.parent / repo["path"]).resolve()
        if not (repo_dir / ".git").exists():
            raise FileNotFoundError(
                f"{repo['name']}: no Git repository at {repo_dir}"
            )
        # The first version listed is the newest. No list means the
        # checked-out commit.
        versions = repo.get("versions", [{"ref": "HEAD", "version": ""}])
        for n, release in enumerate(versions):
            ref = release["ref"]
            for path in tracked_files(repo_dir, ref):
                excluded = matches_any(path, repo.get("exclude", []))
                if matches_any(path, repo["include"]) and not excluded:
                    files.append(
                        CorpusFile(
                            repo["name"],
                            path,
                            LANGUAGES.get(Path(path).suffix, "text"),
                            last_commit(repo_dir, path, ref),
                            git(repo_dir, "show", f"{ref}:{path}"),
                            release["version"],
                            latest=(n == 0),
                        )
                    )
    return files
