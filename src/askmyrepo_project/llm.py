"""The model interface: every model call goes through ModelClient, so providers can be swapped."""

import time  # NEW
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx2  # NEW
from google import genai
from google.genai import errors, types  # CHANGED
from pydantic import BaseModel

# CHANGED: the retry settings come from config.py too.
from askmyrepo_project.config import (
    API_KEY,
    MAX_OUTPUT_TOKENS,
    MAX_RATE_LIMIT_WAIT_S,
    MODEL_NAME,
    PRICES_USD_PER_MILLION,
    REQUEST_TIMEOUT_S,
    RETRY_ATTEMPTS,
    RETRY_STATUS_CODES,
)


# NEW: one error type for each kind of failure.
class ModelError(Exception):
    """The model call failed in a way the agent cannot fix."""


class BadRequest(ModelError):
    """400: our request is wrong. It would fail the same way every time."""


class AuthError(ModelError):
    """401/403: the key is missing, wrong or not allowed."""


class RateLimited(ModelError):
    """429 that resets soon: worth waiting for."""

    retry_after: float = 0


class QuotaExceeded(ModelError):
    """429 that will not reset soon, such as a daily limit."""


class ModelUnavailable(ModelError):
    """5xx still failing after the retries."""


class ModelTimeout(ModelError):
    """No answer within the timeout, after the retries."""


@dataclass
class Usage:
    """Tokens used by one or more model calls."""

    input_tokens: int = 0  # includes cached_tokens
    output_tokens: int = 0  # CHANGED: the answer text only
    thinking_tokens: int = 0  # NEW
    cached_tokens: int = 0  # NEW

    # NEW: add the usage of another call to this total.
    def add(self, other: "Usage") -> None:
        """Add another call's tokens to this total."""
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.thinking_tokens += other.thinking_tokens  # NEW
        self.cached_tokens += other.cached_tokens  # NEW


# NEW: one call the model asks for. id ties a result to its call.
@dataclass
class ToolCall:
    """One tool the model asked us to run."""

    id: str | None
    name: str
    args: dict[str, Any]


# NEW: one entry in the conversation. Before this, a message was a
# dictionary with a role and some text.
@dataclass
class Message:
    """One entry in the conversation: the agent's whole memory is a list of these."""

    role: str  # "user", "model" or "tool"
    text: str = ""
    # field(default_factory=list) gives every new Message its
    # own empty list, instead of one list shared by all of them.
    tool_calls: list[ToolCall] = field(default_factory=list)
    # [{"id", "name", "result"}]
    tool_results: list[dict] = field(default_factory=list)
    # The provider's own copy of a model turn, sent back unchanged.
    raw: Any = None


# CHANGED: a reply now carries tool calls and its own message.
@dataclass
class ModelReply:
    """What came back from one model call."""

    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    message: Message
    cut_off: bool = False  # NEW: the answer hit the output cap


# NEW: the door. A Protocol describes a shape: any class with a
# model attribute and these two methods counts as a ModelClient,
# without inheriting from it. The loop will accept any of them:
# GeminiClient, another provider, or a fake one in a test.
class ModelClient(Protocol):
    """Anything that can answer a conversation. The agent loop only talks to this."""

    model: str

    # CHANGED: the history is Messages, and the tools on offer go in.
    def reply(
        self,
        system: str,
        history: list[Message],
        tools: list,
        output_schema: type[BaseModel] | None = None,  # NEW
    ) -> ModelReply:
        """Send the conversation and tools; with output_schema, the answer must fit it."""
        ...

    def count_tokens(self, history: list[Message]) -> int:
        """Ask the provider how many input tokens the conversation is."""
        ...


# NEW: the price of a usage, at the model's published rates.
def cost_usd(model: str, usage: Usage) -> float:
    """Cost of the usage at the published rates."""
    price = PRICES_USD_PER_MILLION[model]
    # CHANGED: each kind of token has its own price.
    fresh = usage.input_tokens - usage.cached_tokens
    output = usage.output_tokens + usage.thinking_tokens
    return (
        fresh * price["input"]
        + usage.cached_tokens * price["cached"]
        + output * price["output"]
    ) / 1e6


# NEW: a 429 can mean "wait a little" or "stop for today".
def classify_429(exc: errors.ClientError) -> ModelError:
    """Read the details Google sends with a 429 and pick the error type."""
    details = (exc.details or {}).get("error", {}).get("details", [])
    delay_s, per_day = None, False
    for item in details:
        if item.get("@type", "").endswith("RetryInfo"):
            delay_s = float(item.get("retryDelay", "0s").rstrip("s") or 0)
        for violation in item.get("violations", []):
            per_day = per_day or "PerDay" in violation.get("quotaId", "")
    if per_day or delay_s is None or delay_s > MAX_RATE_LIMIT_WAIT_S:
        wait = f"; resets in {delay_s / 3600:.1f} h" if delay_s else ""
        return QuotaExceeded(f"429, quota used up{wait}: {exc.message}")
    error = RateLimited(f"429, rate limit: retry in {delay_s:.0f} s")
    error.retry_after = delay_s
    return error


# The class every other file uses instead of the SDK.
class GeminiClient:
    """ModelClient for Google's Gemini API (google-genai, generate_content)."""

    def __init__(self, api_key: str, model: str, sleep=time.sleep):
        """Create the SDK client for one model."""
        # NEW: refuse a model whose price we don't know.
        if model not in PRICES_USD_PER_MILLION:
            raise ValueError(
                f"no price recorded for {model}; add it to PRICES_USD_PER_MILLION"
            )
        self.model = model
        self.sleep = sleep  # NEW
        # CHANGED: a timeout, and retries for the codes we name.
        retry = types.HttpRetryOptions(
            attempts=RETRY_ATTEMPTS,
            initial_delay=2.0,
            max_delay=20.0,
            http_status_codes=RETRY_STATUS_CODES,
        )
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_S * 1000, retry_options=retry
            ),
        )

    # CHANGED: model turns and tool results go back too.
    def to_contents(self, history: list[Message]) -> list[types.Content]:
        """Convert our messages into Gemini Content objects."""
        contents = []
        for message in history:
            if message.role == "model":
                # The raw turn keeps Gemini's thought signatures,
                # which it requires back.
                contents.append(message.raw)
            elif message.role == "tool":
                # Every result for one model turn goes back
                # together, in one message. The id ties each
                # result to the call that asked for it.
                parts = [
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=r["id"], name=r["name"], response=r["result"]
                        )
                    )
                    for r in message.tool_results
                ]
                contents.append(types.Content(role="user", parts=parts))
            else:
                contents.append(
                    types.Content(
                        role="user", parts=[types.Part(text=message.text)]
                    )
                )
        return contents

    # NEW: describe our tools in Gemini's format: a name, a
    # description and a JSON schema for each.
    def to_tools(self, tools: list) -> list[types.Tool]:
        """Describe our tools to Gemini: name, description and JSON schema."""
        if not tools:
            return []
        declarations = [
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.args_model.model_json_schema(),
            )
            for tool in tools
        ]
        return [types.Tool(function_declarations=declarations)]

    # CHANGED: send the tools; read back the calls.
    def reply(
        self,
        system: str,
        history: list[Message],
        tools: list,
        output_schema: type[BaseModel] | None = None,  # NEW
    ) -> ModelReply:
        """Send the conversation and tools to Gemini and return its next turn."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=self.to_tools(tools),
            # The SDK can run Python functions for us. We switch
            # that off: the loop that runs tools is exactly what
            # we are writing.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )
        # Ask for JSON in the shape of the pydantic class.
        if output_schema is not None:
            config.response_mime_type = "application/json"
            config.response_schema = output_schema
        config.max_output_tokens = MAX_OUTPUT_TOKENS  # NEW
        contents = self.to_contents(history)
        # NEW: wait out a short rate limit, at most twice.
        for _ in range(2):
            try:
                return self.call(contents, config)
            except RateLimited as exc:
                self.sleep(exc.retry_after)
        return self.call(contents, config)

    # NEW: one call, with the SDK's errors turned into ours.
    def call(self, contents: list, config) -> ModelReply:
        """Send one request and read the answer."""
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except errors.ClientError as exc:  # 4xx
            if exc.code == 429:
                raise classify_429(exc) from exc
            if exc.code in (401, 403):
                raise AuthError(f"key refused ({exc.code}): {exc.message}") from exc
            raise BadRequest(f"request rejected ({exc.code}): {exc.message}") from exc
        except errors.ServerError as exc:  # 5xx, already retried
            raise ModelUnavailable(f"server error ({exc.code}): {exc.message}") from exc
        except httpx2.TimeoutException as exc:
            raise ModelTimeout(f"no answer within {REQUEST_TIMEOUT_S} s") from exc
        if not response.candidates or response.candidates[0].content is None:
            raise ModelError("the model returned no answer")

        # A model turn is a list of parts: text, or function calls.
        content = response.candidates[0].content
        calls = [
            ToolCall(
                id=part.function_call.id,
                name=part.function_call.name,
                args=dict(part.function_call.args or {}),
            )
            for part in content.parts or []
            if part.function_call
        ]
        text = "".join(
            part.text
            for part in content.parts or []
            if part.text and not part.thought
        )

        # Read the token counts.
        meta = response.usage_metadata
        # CHANGED: keep the four kinds apart.
        usage = Usage(
            input_tokens=meta.prompt_token_count or 0,
            output_tokens=meta.candidates_token_count or 0,
            thinking_tokens=meta.thoughts_token_count or 0,
            cached_tokens=meta.cached_content_token_count or 0,
        )
        message = Message(
            role="model", text=text, tool_calls=calls, raw=content
        )
        # NEW: was the answer stopped by the output cap?
        finish = response.candidates[0].finish_reason
        cut_off = finish == types.FinishReason.MAX_TOKENS
        return ModelReply(text, calls, usage, message, cut_off)

    # Ask the provider to count tokens before sending. It
    # counts only the messages, not the system instruction.
    def count_tokens(self, history: list[Message]) -> int:
        """Ask Gemini how many input tokens the messages are (the system prompt isn't counted)."""
        return self.client.models.count_tokens(
            model=self.model, contents=self.to_contents(history)
        ).total_tokens


if __name__ == "__main__":
    # CHANGED: price one large answer three ways.
    model = "gemini-3.6-flash"
    cases = {
        "as recorded": Usage(4830, 152, thinking_tokens=3928),
        "if 4,000 were cached": Usage(4830, 152, 3928, cached_tokens=4000),
        "without thinking": Usage(4830, 152),
    }
    for label, usage in cases.items():
        print(f"{label:22} ${cost_usd(model, usage):.5f}")
