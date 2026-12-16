"""MCP server exposing the TESSA tools to any MCP client.

MCP is a protocol, not a vendor: Claude Desktop and Claude Code are two clients,
but so are Cline, Continue, Zed, LibreChat and anything else speaking the spec.
This matters practically — driving these tools from a Claude client uses that
client's own model, so it needs **no API key of your own**.

Every tool is registered from the same ``tessa.ai.tools`` functions the agent
drivers use, with the descriptions ``tessa.ai.schemas`` derives for them, so a
client sees the tool surface that ``tessa-agent`` and ``tessa-eval`` send.

The client runs the loop, so the playbook that ``tessa-agent`` puts in its system
prompt reaches the model in three ways:

* the server's **instructions**, which clients may add to the model's context: the
  rules a report must keep to and the rules of operation, within the 4,096
  characters Claude Code keeps of them;
* the full playbooks as **resources**, ``tessa://playbook/labelled`` and
  ``tessa://playbook/unlabelled``, which the instructions tell the model to read;
* the **prompt** ``explore``, which starts an exploration as ``tessa-agent --goal``
  does (``/mcp__tessa__explore`` in Claude Code).

Run it::

    tessa-mcp
    # or: python -m tessa.ai.mcp_server

Then point a client at it, e.g. in Claude Desktop's config::

    {"mcpServers": {"tessa": {"command": "tessa-mcp"}}}
"""

from __future__ import annotations

import functools
import inspect
import sys
import typing
from typing import Annotated, Any, Callable

from tessa.ai.prompts import PLAYBOOK_URIS, mcp_instructions, mcp_playbook, opening_message
from tessa.ai.schemas import tool_schema
from tessa.ai.tools import TOOL_FUNCTIONS

__all__ = ["build_server", "main"]


def _server_class():
    """Return the FastMCP/MCPServer class across mcp 1.x and 2.x.

    mcp 2.x renamed ``FastMCP`` to ``MCPServer`` and moved the module. The
    surface used here — ``instructions``, ``.tool()``, ``.resource()``,
    ``.prompt()`` and ``.run()`` — is the same in both.
    """
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2

        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x

        return FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "Could not load an MCP server class from the installed `mcp` package "
            f"({exc}). Install or repair it with:  uv sync --extra ai"
        ) from exc


def _described(fn: Callable[..., dict]) -> tuple[Callable[..., dict], str]:
    """``fn`` as MCP should list it, and its description, both as the agent drivers send them.

    The server builds a tool's input schema from its signature, and would take the raw
    docstring as its description. So each argument's schema from
    :func:`~tessa.ai.schemas.tool_schema` goes into an ``Annotated`` hint of a signature
    set on a wrapper. ``WithJsonSchema`` changes what is listed only: the server still
    checks the arguments against the type hints. The tool itself is called unchanged.
    """
    from pydantic import WithJsonSchema  # a dependency of mcp

    schema = tool_schema(fn)
    properties = schema["parameters"]["properties"]
    hints = typing.get_type_hints(fn)
    signature = inspect.signature(fn)
    parameters = []
    for param in signature.parameters.values():
        hint = Annotated[hints.get(param.name, Any), WithJsonSchema(properties[param.name])]
        parameters.append(param.replace(annotation=hint))
    returns = hints.get("return", dict)

    @functools.wraps(fn)
    def exposed(*args: Any, **kwargs: Any) -> dict:
        return fn(*args, **kwargs)

    exposed.__signature__ = signature.replace(parameters=parameters, return_annotation=returns)
    exposed.__annotations__ = {p.name: p.annotation for p in parameters} | {"return": returns}
    return exposed, schema["description"]


def _playbook(labelled: bool) -> Callable[[], str]:
    def playbook() -> str:
        return mcp_playbook(labelled)

    return playbook


def build_server(name: str = "tessa"):
    """Create an MCP server with every tool, both playbooks and the ``explore`` prompt.

    Raises
    ------
    RuntimeError
        If the ``mcp`` package is missing or its server API cannot be located,
        with the underlying reason preserved rather than masked.
    """
    try:
        import mcp  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "The `mcp` package is required to run the MCP server. Install it with:  "
            "uv sync --extra ai"
        ) from exc

    server = _server_class()(name, instructions=mcp_instructions())
    for fn in TOOL_FUNCTIONS:
        # Registered functionally rather than as a decorator, so the very same
        # objects back the MCP surface and the agent drivers.
        exposed, description = _described(fn)
        server.tool(description=description)(exposed)

    for labelled, uri in PLAYBOOK_URIS.items():
        kind = "labelled events" if labelled else "data without labels"
        server.resource(
            uri,
            name=f"playbook-{'labelled' if labelled else 'unlabelled'}",
            description=f"How to explore {kind} with these tools: the order of the calls, "
            "how to read the evidence, the analyses and the expression language.",
            mime_type="text/markdown",
        )(_playbook(labelled))

    @server.prompt(
        description="Explore a dataset with TESSA's playbook: what separates the classes, "
        "or, without a labels file, which asset changed, when and in what."
    )
    def explore(goal: str, data_root: str, labels_path: str | None = None) -> str:
        labelled = bool(labels_path)
        opening = opening_message(goal, data_root, labels_path or None)
        return f"{mcp_playbook(labelled)}\n\n{opening}"

    return server


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - a server loop
    try:
        server = build_server()
    except RuntimeError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2
    server.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
