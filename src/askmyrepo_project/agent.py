"""The agent loop, written by hand: it ends when the answer fits the contract."""

import time  # NEW
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from askmyrepo_project.llm import Message, ModelClient, ModelError, Usage, cost_usd  # CHANGED
from askmyrepo_project.tools import FailureInjector, Tool, run_tool
from askmyrepo_project.tracing import Tracer  # NEW

SYSTEM_PROMPT = """You are AutoDocs. You document a finished branch of a Python repository.
Work in this order: read the diff; open any file you need to understand code the diff uses
but does not show; fix docstrings that are missing or wrong with write_docstring; then answer.
Rules:
- `functions` lists every application function the diff adds OR modifies (any changed line
  inside it), not only new ones. Skip tests and migrations.
- Describe only behaviour you read in code. Never guess what an unread helper does.
- could_not_determine lists, one item each: helpers the diff calls that you did not open,
  functions with no body (`...` or `pass`), files that do not parse, and tools that failed.
- Copy names, paths and URLs exactly as they appear in the code.
- Ask for several tools at once when they do not depend on each other.
- A tool result marked "error" is information. Try another way once; if it fails again,
  record it in could_not_determine and carry on. Do not repeat a failing call.
- Watch the budget line below. When it is nearly spent, answer with what you have.
You are done when every changed function is in `functions` and every field is filled."""


FAILED_ROUNDS_BEFORE_NUDGE = 2  # NEW: then tell the model to answer
FAILED_ROUNDS_BEFORE_STOP = 4  # NEW: then give up for it


# NEW: the ceilings of one run.
@dataclass
class Limits:
    """How far one run may go."""

    max_steps: int = 12
    budget_tokens: int = 60_000
    max_seconds: float = 300


@dataclass
class RunResult:
    """How a run ended, what it produced and what it cost."""

    writeup: BaseModel | None
    stop_reason: str
    steps: int
    usage: Usage
    cost_usd: float
    tool_calls: int = 0
    tool_errors: int = 0  # NEW
    trace: list[str] = field(default_factory=list)
    usage_by_model: dict[str, Usage] = field(default_factory=dict)  # NEW


def short(value, limit: int = 80) -> str:
    """Shorten a value for the trace."""
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


# NEW: the token counts of one call, as text.
def token_text(used: Usage) -> str:
    """For example: 3,118 in / 550 out (200 thinking)."""
    return (f"{used.input_tokens:,} in / {used.output_tokens:,} out "
            f"({used.thinking_tokens:,} thinking)")


# NEW: a short copy of the conversation, for the trace.
def for_trace(history: list[Message], limit: int = 1500) -> list[dict]:
    """The conversation, with long texts cut."""
    return [
        {
            "role": m.role,
            "text": m.text[:limit],
            "tool_results": [str(r["result"])[:limit] for r in m.tool_results],
        }
        for m in history
    ]


# A note added to the instructions on every turn.
def budget_line(usage: Usage, limits: Limits, step: int, failed_rounds: int) -> str:
    """Tell the model what is left, and nudge it if tools keep failing."""
    used = usage.input_tokens + usage.output_tokens + usage.thinking_tokens  # CHANGED
    line = (f"\n\nBudget: {used:,} of {limits.budget_tokens:,} tokens used; "
            f"step {step} of {limits.max_steps}.")
    if failed_rounds >= FAILED_ROUNDS_BEFORE_NUDGE:
        line += (" Every recent tool call failed: stop calling tools and answer now,"
                 " listing what you could not do in could_not_determine.")
    return line


def run_agent(client: ModelClient, goal: str, tools: list[Tool],
              output_schema: type[BaseModel], limits: Limits | None = None,  # CHANGED
              failures: FailureInjector | None = None,  # NEW
              log: Callable[[str], None] = print,
              writer: ModelClient | None = None,  # NEW
              tracer: Tracer | None = None) -> RunResult:  # NEW
    """Run the loop until it answers, or a step, token or time ceiling is reached.

    With a writer, the first model reads and the writer writes the final answer.
    """
    # CHANGED: the run ends when the answer fits output_schema (done), when a
    # step, token or time ceiling is reached, or when the model call fails.
    limits = limits or Limits()
    failures = failures or FailureInjector()
    failed_rounds = 0  # rounds in a row in which every tool call failed
    started = time.monotonic()
    history = [Message(role="user", text=goal)]
    tools_by_name = {tool.name: tool for tool in tools}
    usage, trace, tool_calls = Usage(), [], 0
    tool_errors = 0
    tracer = tracer or Tracer(enabled=False)  # NEW
    by_model: dict[str, Usage] = {}  # NEW

    def note(line: str) -> None:
        """Record a trace line and show it."""
        trace.append(line)
        log(line)

    # NEW: add a call's tokens to the total and to its model.
    def count(model: str, used: Usage) -> None:
        """Keep a bill for each model."""
        usage.add(used)
        by_model.setdefault(model, Usage()).add(used)

    # NEW: every model call goes through here, so none is missed.
    def ask(model_client: ModelClient, system: str, offered: list, step: int):
        """One model call, recorded in the trace with its usage and cost."""
        with tracer.model_call(model_client.model, step) as entry:
            reply = model_client.reply(system, history, offered, output_schema)
            used = reply.usage
            entry.update(
                input=for_trace(history),
                output=reply.text or [c.name for c in reply.tool_calls],
                usage_details={"input": used.input_tokens,
                               "output": used.output_tokens + used.thinking_tokens},
                cost_details={"total": cost_usd(model_client.model, used)},
            )
        return reply

    def result(writeup, reason: str, step: int) -> RunResult:
        """Package the run's outcome."""
        cost = sum(cost_usd(m, u) for m, u in by_model.items())  # CHANGED
        return RunResult(writeup, reason, step, usage, cost,
                         tool_calls, tool_errors, trace, by_model)

    for step in range(1, limits.max_steps + 1):  # CHANGED
        # NEW: check the ceilings before spending anything more.
        spent = usage.input_tokens + usage.output_tokens + usage.thinking_tokens
        if spent >= limits.budget_tokens:  # CHANGED
            reason = f"token budget of {limits.budget_tokens:,} spent"
            return result(None, reason, step - 1)
        if time.monotonic() - started >= limits.max_seconds:
            reason = f"time limit of {limits.max_seconds:.0f} s reached"
            return result(None, reason, step - 1)
        if failed_rounds >= FAILED_ROUNDS_BEFORE_STOP:
            reason = f"gave up: every tool call failed {failed_rounds} rounds in a row"
            return result(None, reason, step - 1)
        # CHANGED: add the budget line; a failed model call ends the run.
        try:
            system = SYSTEM_PROMPT + budget_line(usage, limits, step, failed_rounds)
            reply = ask(client, system, tools, step)  # CHANGED
        except ModelError as exc:
            note(f"step {step} · model call failed: {exc}")
            return result(None, f"model error: {type(exc).__name__}", step)
        count(client.model, reply.usage)  # CHANGED
        tokens = token_text(reply.usage)  # CHANGED
        # NEW: reading is done; a stronger model writes the answer.
        if not reply.tool_calls and writer is not None:
            note(f"step {step} · reading done ({client.model}) · {tokens}")
            try:
                reply = ask(writer, SYSTEM_PROMPT, [], step)
            except ModelError as exc:
                note(f"step {step} · writer call failed: {exc}")
                return result(None, f"model error: {type(exc).__name__}", step)
            count(writer.model, reply.usage)
            tokens = token_text(reply.usage)
        history.append(reply.message)
        # NEW: half an answer is no answer.
        if reply.cut_off:
            note(f"step {step} · answer cut off at the output cap · {tokens}")
            return result(None, "output cap reached", step)
        if not reply.tool_calls:
            note(f"step {step} · final answer · {tokens}")
            try:
                return result(output_schema.model_validate_json(reply.text), "done", step)
            except ValidationError as exc:
                return result(None, f"answer did not match the schema: {short(exc, 200)}", step)
        results = []
        for call in reply.tool_calls:
            # NEW: the test switch can fail this call on purpose.
            if failures.should_fail():
                outcome = {"error": f"{call.name} failed: injected failure"}
            else:
                outcome = run_tool(tools_by_name, call.name, call.args)
            tool_calls += 1
            tool_errors += "error" in outcome
            tracer.tool_call(call.name, call.args, outcome)  # NEW
            note(f"step {step} · {call.name}({short(call.args, 60)}) → {short(outcome, 70)}")
            results.append({"id": call.id, "name": call.name, "result": outcome})
        # NEW: count the rounds in which nothing worked.
        all_failed = all("error" in r["result"] for r in results)
        failed_rounds = failed_rounds + 1 if all_failed else 0
        # All results for this turn go back in ONE message, each with its call's id.
        history.append(Message(role="tool", tool_results=results))
        note(f"step {step} · {len(results)} tool call(s) · {tokens}")
    reason = f"step cap of {limits.max_steps} reached"  # CHANGED
    return result(None, reason, limits.max_steps)
