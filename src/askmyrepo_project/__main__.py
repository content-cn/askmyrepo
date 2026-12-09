# __main__.py
"""The command line: python -m askmyrepo_project <command>."""

import argparse
from pathlib import Path

from askmyrepo_project import baseline
from askmyrepo_project.config import API_KEY, MODEL_NAME, PROJECT_ROOT
from askmyrepo_project.llm import GeminiClient, cost_usd
from askmyrepo_project.manifest import list_corpus_files


# Build the Gemini client, or say clearly that the key is missing.
def gemini_client(model: str) -> GeminiClient:
    """A GeminiClient for the model, or a clear error if there is no key."""
    if not API_KEY:
        raise SystemExit("GEMINI_API_KEY is missing: put it in .env")
    return GeminiClient(API_KEY, model)


# Command 'files': print every file the manifest picks, then the totals.
def run_files(args) -> None:
    """List what the manifest reads, and how much of it there is."""
    files = list_corpus_files(Path(args.corpus))
    for f in files:
        print(f"{f.repo}/{f.path}")
    print(
        f"\n{len(files)} files, {sum(len(f.text) for f in files):,}"
        " characters"
    )


# Command 'baseline': send the whole repo and the question to Gemini.
def run_baseline(args) -> None:
    """The whole repository in one prompt: tokens, the answer, the cost and the time."""
    client = gemini_client(args.model)
    files = list_corpus_files(Path(args.corpus))
    tokens = baseline.count_repository_tokens(client, files)
    print(
        f"{len(files)} files, {tokens:,} tokens by the counting"
        " call\n"
    )
    text, usage, seconds = baseline.ask_whole_repository(
        client, files, args.question
    )
    print(text)
    print(
        f"\n({usage.input_tokens:,} tokens in,"
        f" {usage.output_tokens:,} out, {seconds:.1f} s,"
        f" ${cost_usd(client.model, usage):.4f})"
    )


# Read the command typed at the terminal, then run it.
def main() -> None:
    """Parse the command line and call the command."""
    parser = argparse.ArgumentParser(prog="askmyrepo_project")
    parser.add_argument(
        "--corpus", default=str(PROJECT_ROOT / "corpus.toml")
    )
    parser.add_argument("--model", default=MODEL_NAME)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("files").set_defaults(run=run_files)
    ask = commands.add_parser("baseline")
    ask.add_argument("question")
    ask.set_defaults(run=run_baseline)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
