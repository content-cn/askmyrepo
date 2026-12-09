# baseline.py
"""The baseline: the whole repository in one prompt, measured."""

import time

from askmyrepo_project.llm import Message, ModelClient, Usage
from askmyrepo_project.manifest import CorpusFile

SYSTEM_PROMPT = (
    "Answer the question using only the repository below. Name the"
    " file you used."
)


# Glue all files into one big text, each under a '=== repo/path ===' line.
def repository_text(files: list[CorpusFile]) -> str:
    """Every file in the manifest, one after another, each under its repository and path."""
    return "\n\n".join(
        f"=== {f.repo}/{f.path} ===\n{f.text}" for f in files
    )


# Ask Gemini how many tokens that big text is (no answer, just a count).
def count_repository_tokens(
    client: ModelClient, files: list[CorpusFile]
) -> int:
    """Ask the provider how many input tokens the whole repository is (its own counting call)."""
    return client.count_tokens(
        [Message(role="user", text=repository_text(files))]
    )


# Send the big text and the question to Gemini; time it; return the answer.
def ask_whole_repository(
    client: ModelClient, files: list[CorpusFile], question: str
) -> tuple[str, Usage, float]:
    """Paste the whole repository and ask; return the answer, the usage and the seconds."""
    started = time.perf_counter()
    prompt = f"{repository_text(files)}\n\nQuestion: {question}"
    reply = client.reply(
        SYSTEM_PROMPT, [Message(role="user", text=prompt)], tools=[]
    )
    return (
        reply.text.strip(),
        reply.usage,
        time.perf_counter() - started,
    )
