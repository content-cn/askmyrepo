# answer.py
"""Version one's answer: question in, passages out, an answer with the file and line under it."""

from askmyrepo_project.llm import Message, ModelClient
from askmyrepo_project.vector_index import Hit

SYSTEM_PROMPT = """You answer questions about a codebase (ShopLite and its warehouse service).
Use only the numbered passages you are given. After each statement, give the number of the
passage it comes from in square brackets, for example [2]. Keep the answer short."""


# Number each passage, e.g. [1], [2], and say which version it is from.
def label_passages(hits: list[Hit]) -> str:
    """Number each passage and say where it comes from, so a claim can point at it."""
    return "\n\n".join(
        f"[{n}] {hit.location}"
        + (f" (version {hit.version})" if hit.version else "")
        + f"\n{hit.text}"
        for n, hit in enumerate(hits, start=1)
    )


# Put the passages first and the question last, in one prompt.
def build_prompt(question: str, hits: list[Hit]) -> str:
    """The passages first, then the question."""
    return (
        f"Passages:\n\n{label_passages(hits)}\n\nQuestion:"
        f" {question}"
    )


# Ask Gemini once to answer from the passages (no tools, no loop).
def answer_question(
    client: ModelClient, question: str, hits: list[Hit]
) -> str:
    """Ask the model to answer from the passages."""
    reply = client.reply(
        SYSTEM_PROMPT,
        [Message(role="user", text=build_prompt(question, hits))],
        tools=[],
    )
    return reply.text.strip()


# List where each numbered passage came from (all of them, cited or not).
def render_sources(hits: list[Hit]) -> str:
    """The file and lines of every passage that was given to the model."""
    return "\n".join(
        f"[{n}] {hit.location}"
        + (f"  ({hit.symbol})" if hit.symbol else "")
        + (f"  [version {hit.version}]" if hit.version else "")
        for n, hit in enumerate(hits, start=1)
    )
