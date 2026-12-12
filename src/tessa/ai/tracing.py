"""Optional Langfuse tracing for agent runs.

Off unless :func:`enable` is called (``tessa-agent --trace``) or ``TESSA_TRACE=1``
is set. Credentials alone never switch it on: traces carry prompts, tool arguments
and tool results, and editors such as VS Code load ``.env`` into test runs.

Needs the ``observability`` extra and ``LANGFUSE_PUBLIC_KEY``,
``LANGFUSE_SECRET_KEY`` and ``LANGFUSE_BASE_URL``.
"""

from __future__ import annotations

import json
import os
import warnings
from contextlib import contextmanager
from typing import Any, Iterator

__all__ = [
    "assistant_message",
    "enable",
    "enabled",
    "failure_fields",
    "observe",
    "record_failure",
    "run_trace",
    "usage_fields",
]

_client: Any = None
_variable_read = False


class _Noop:
    """Stands in for an observation while tracing is off."""

    def update(self, **_: Any) -> None:
        return None

    def score_trace(self, **_: Any) -> None:
        return None


_NOOP = _Noop()


def enable() -> None:
    """Connect to Langfuse and start tracing.

    Raises
    ------
    RuntimeError
        If the SDK or the credentials are missing.
    """
    global _client
    missing = [k for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY") if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"Tracing needs {' and '.join(missing)} in the environment.")
    try:
        from langfuse import get_client
    except ImportError as exc:
        raise RuntimeError(
            "Tracing needs the `langfuse` package. Install it with:  "
            "uv sync --extra ai --extra observability"
        ) from exc
    _client = get_client()


def enabled() -> bool:
    """Whether runs are traced. Reads ``TESSA_TRACE`` once, on first use.

    This runs inside every tool call, and tools never raise: a variable set without
    its credentials leaves tracing off with one warning.
    """
    global _variable_read
    if _client is None and not _variable_read and os.environ.get("TESSA_TRACE") == "1":
        _variable_read = True
        try:
            enable()
        except RuntimeError as exc:
            warnings.warn(f"TESSA_TRACE=1 has no effect. {exc}", stacklevel=2)
    return _client is not None


@contextmanager
def observe(name: str, as_type: str = "span", **fields: Any) -> Iterator[Any]:
    """Record the enclosed block as one observation, nested under the active one."""
    if not enabled():
        yield _NOOP
        return
    with _client.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
        yield obs


def record_failure(name: str, arguments: Any, payload: dict[str, Any]) -> None:
    """Record a tool call that was rejected before the tool itself ran."""
    with observe(name, as_type="tool", input=arguments) as obs:
        obs.update(output=payload, **failure_fields(payload))


def failure_fields(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict) and "error" in payload:
        error = payload["error"]
        return {"level": "ERROR", "status_message": f"{error.get('type')}: {error.get('message')}"}
    return {}


@contextmanager
def run_trace(
    provider: str,
    model: str,
    goal: str,
    name: str = "explore-classes",
    tags: list[str] | None = None,
    metadata: dict[str, str] | None = None,
) -> Iterator[Any]:
    """The root of one agent run. Sends everything buffered when the run ends."""
    if not enabled():
        yield _NOOP
        return
    from langfuse import propagate_attributes

    try:
        with propagate_attributes(
            trace_name=name,
            tags=[provider, *(tags or [])],
            metadata={"model": model, **(metadata or {})},
        ):
            with observe(name, as_type="agent", input=goal) as root:
                yield root
    finally:
        _client.flush()


def _reasoning(turn: Any) -> str:
    """What the model thought before acting, where the provider returns it."""
    choices = getattr(turn.raw, "choices", None)
    if choices:
        message = choices[0].message
        # OpenRouter and Groq say `reasoning`; some local servers `reasoning_content`.
        return getattr(message, "reasoning", None) or (
            getattr(message, "reasoning_content", None) or ""
        )
    blocks = getattr(turn.raw, "content", None) or []
    return "\n".join(b.thinking for b in blocks if getattr(b, "type", "") == "thinking")


def assistant_message(turn: Any) -> dict[str, Any]:
    """A model turn as a chat message, the shape Langfuse's Messages view reads."""
    message: dict[str, Any] = {"role": "assistant", "content": turn.text}
    if reasoning := _reasoning(turn):
        message["reasoning"] = reasoning
    if turn.tool_calls:
        message["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": c.raw_arguments or json.dumps(c.arguments, default=str),
                },
            }
            for c in turn.tool_calls
        ]
    return message


def usage_fields(turn: Any) -> dict[str, Any]:
    """Token and cost fields for a generation, from either backend's usage.

    Langfuse sums its buckets, so each token must be counted once. The OpenAI
    protocol includes cached tokens in ``prompt_tokens``; Anthropic does not.
    """
    usage = turn.usage or {}
    raw = getattr(turn.raw, "usage", None)
    if "prompt_tokens" in usage:
        details = getattr(raw, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0
        tokens = {
            "input": usage["prompt_tokens"] - cached,
            "input_cached_tokens": cached,
            "output": usage.get("completion_tokens", 0),
        }
    else:
        tokens = {
            "input": usage.get("input_tokens", 0),
            "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(raw, "cache_creation_input_tokens", 0) or 0,
            "output": usage.get("output_tokens", 0),
        }
    fields: dict[str, Any] = {"usage_details": tokens}
    cost = getattr(raw, "cost", None)  # OpenRouter reports what it charged
    if cost is not None:
        fields["cost_details"] = {"total": float(cost)}
    return fields
