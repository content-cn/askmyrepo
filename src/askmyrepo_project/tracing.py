"""Tracing to Langfuse: a span for a run, one entry per model call and tool call."""

import os
from contextlib import contextmanager, nullcontext

from dotenv import load_dotenv

load_dotenv()


class NoOp:
    """Stands in for a trace entry when tracing is off."""

    def update(self, **_) -> None:
        """Ignore the update."""


class Tracer:
    """Sends entries to Langfuse, or does nothing when no keys are set."""

    def __init__(self, enabled: bool | None = None):
        """Connect to Langfuse only if both keys are present."""
        if enabled is None:
            enabled = bool(
                os.environ.get("LANGFUSE_PUBLIC_KEY")
                and os.environ.get("LANGFUSE_SECRET_KEY")
            )
        self.client = None
        if enabled:
            from langfuse import Langfuse  # loaded only when tracing is on

            self.client = Langfuse()

    @contextmanager
    def run(self, name: str, goal: str):
        """Wrap a whole run; yields a function that records its outcome."""
        if self.client is None:
            yield lambda **_: None
            return
        with self.client.start_as_current_observation(
            name=name, as_type="span", input=goal
        ) as span:
            yield lambda **fields: span.update(**fields)

    def model_call(self, model: str, step: int):
        """Wrap one model call; call .update(...) on what it yields."""
        if self.client is None:
            return nullcontext(NoOp())
        return self.client.start_as_current_observation(
            name=f"step {step}", as_type="generation", model=model
        )

    def tool_call(self, name: str, args: dict, result: dict) -> None:
        """Record one finished tool call."""
        if self.client is None:
            return
        level = "ERROR" if "error" in result else "DEFAULT"
        with self.client.start_as_current_observation(
            name=name, as_type="tool", input=args, output=result, level=level
        ):
            pass

    def flush(self) -> None:
        """Send everything now, before a short program ends."""
        if self.client is not None:
            self.client.flush()


if __name__ == "__main__":
    tracer = Tracer(enabled=False)  # what you get without keys
    with tracer.run("demo", "document a branch") as finish:
        with tracer.model_call("gemini-3.5-flash-lite", 1) as entry:
            entry.update(output="read_diff()")
        tracer.tool_call("read_diff", {}, {"result": "..."})
        finish(output="done")
    tracer.flush()
    print("tracing on:", tracer.client is not None)
    print("the run finished without an account")
