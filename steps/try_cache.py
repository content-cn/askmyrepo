# try_cache.py
"""Demo for step 3.1: send the same request twice through CachedClient, with a stand-in for Gemini."""

import tempfile
from pathlib import Path

from askmyrepo_project.llm import Message, ModelReply, Usage
from evaluate import CachedClient


class StandIn:
    """A stand-in for Gemini that counts its calls (no key needed)."""

    model = "stand-in"

    def reply(self, system, history, tools, output_schema=None):
        return ModelReply(
            "ok", [], Usage(120, 5), Message(role="model", text="ok")
        )


with tempfile.TemporaryDirectory() as folder:
    client = CachedClient(StandIn(), Path(folder))
    history = [Message(role="user", text="What does delivery cost?")]
    for number in (1, 2):
        reply = client.reply("Answer.", history, tools=[])
        print(
            f"request {number}: {reply.usage.input_tokens} tokens in;"
            f" real calls so far: {client.calls}"
        )
    print(f"saved replies: {len(list(Path(folder).glob('*.json')))}")
