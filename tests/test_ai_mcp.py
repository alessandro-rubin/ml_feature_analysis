"""The MCP server must expose exactly the same tools as the agent drivers, and the playbook."""

from __future__ import annotations

import asyncio
import re

import pytest

from tessa.ai.prompts import (
    MCP_INSTRUCTIONS_LIMIT,
    PLAYBOOK_URIS,
    mcp_instructions,
    mcp_playbook,
    system_prompt,
)
from tessa.ai.schemas import tool_schemas
from tessa.ai.tools import TOOLS_BY_NAME

pytest.importorskip("mcp")

from tessa.ai.mcp_server import build_server  # noqa: E402

# What only run_loop makes true. An MCP client runs its own loop.
LOOP_ONLY = ("Turns are limited", "run in the order you give them")


@pytest.fixture(scope="module")
def server():
    return build_server()


@pytest.fixture(scope="module")
def listed(server):
    return asyncio.run(server.list_tools())


def _input_schema(tool) -> dict:
    return getattr(tool, "input_schema", None) or tool.inputSchema


def _text(result) -> str:
    """The text of a read resource or a rendered prompt, across mcp versions."""
    if hasattr(result, "messages"):
        return result.messages[0].content.text
    return result[0].content


def test_mcp_exposes_the_whole_tool_surface(listed):
    assert sorted(t.name for t in listed) == sorted(TOOLS_BY_NAME)


def test_tools_are_described_as_the_agent_drivers_describe_them(listed):
    """tessa-eval measures the descriptions tessa-agent sends; MCP lists the same ones."""
    ours = {s["name"]: s for s in tool_schemas()}
    for tool in listed:
        assert tool.description == ours[tool.name]["description"], tool.name


def test_arguments_are_listed_as_the_agent_drivers_list_them(listed):
    """Same arguments, same required ones, and each with the same type and description.

    The server may add keys of its own (a title, the default), not change ours.
    """
    ours = {s["name"]: s["parameters"] for s in tool_schemas()}
    for tool in listed:
        mine, theirs = ours[tool.name], _input_schema(tool)
        assert set(theirs["properties"]) == set(mine["properties"]), tool.name
        assert set(theirs.get("required", [])) == set(mine["required"]), tool.name
        for arg, spec in mine["properties"].items():
            listed_spec = theirs["properties"][arg]
            assert {k: listed_spec.get(k) for k in spec} == spec, (tool.name, arg)


def test_arguments_are_still_checked_against_the_type_hints(server):
    """The listed schema comes from schemas.py; validation still from the signature."""
    # The exception class lives in another module in mcp 1.x and 2.x.
    with pytest.raises(Exception, match="points") as raised:
        asyncio.run(
            server.call_tool(
                "view_series", {"session_id": "nope", "channels": ["a"], "points": "many"}
            )
        )
    assert type(raised.value).__name__ == "ToolError"
    # A list sent as JSON text still reaches the tool, which reports the unknown session.
    result = asyncio.run(
        server.call_tool("profile_channels", {"session_id": "nope", "channels": '["a"]'})
    )
    assert "Unknown session" in str(result)


def test_every_client_is_told_the_rules_a_report_keeps_to(server):
    text = server.instructions
    assert text == mcp_instructions()
    assert "# Honesty requirements" in text and "# What a finding is, and is not" in text
    assert all(uri in text for uri in PLAYBOOK_URIS.values())
    assert not any(rule in text for rule in LOOP_ONLY)


def test_the_instructions_survive_being_cut():
    """Claude Code keeps the first 4,096 characters of a server's instructions."""
    assert len(mcp_instructions()) <= MCP_INSTRUCTIONS_LIMIT


def _sections(text: str) -> set[str]:
    return {chunk.strip() for chunk in re.split(r"^# ", text, flags=re.M)}


@pytest.mark.parametrize("labelled", [True, False])
def test_the_playbook_for_mcp_differs_only_in_the_operating_rules(labelled):
    """Everything else is the system prompt tessa-agent sends, so it cannot fall behind."""
    agent, mcp = _sections(system_prompt(labelled)), _sections(mcp_playbook(labelled))
    assert {s for s in agent ^ mcp if not s.startswith("Operating rules")} == set()
    assert not any(rule in mcp_playbook(labelled) for rule in LOOP_ONLY)


def test_the_playbooks_are_resources(server):
    listed = {str(r.uri) for r in asyncio.run(server.list_resources())}
    assert listed == set(PLAYBOOK_URIS.values())
    for labelled, uri in PLAYBOOK_URIS.items():
        assert _text(asyncio.run(server.read_resource(uri))) == mcp_playbook(labelled)


@pytest.mark.parametrize(
    ("labels_path", "expected"),
    [("labels.parquet", "WEAKEST CLASS PAIR"), (None, "not that it was faulty")],
)
def test_the_explore_prompt_follows_the_labels(server, labels_path, expected):
    arguments = {"goal": "What changed?", "data_root": "data"}
    if labels_path:
        arguments["labels_path"] = labels_path
    text = _text(asyncio.run(server.get_prompt("explore", arguments)))
    assert expected in text and "Goal: What changed?" in text
    assert text.startswith(mcp_playbook(labelled=labels_path is not None))


def test_server_class_lookup_spans_mcp_versions():
    """mcp 2.x renamed FastMCP to MCPServer; both must work."""
    from tessa.ai.mcp_server import _server_class

    cls = _server_class()
    assert cls.__name__ in {"FastMCP", "MCPServer"}
    assert hasattr(cls, "tool") and hasattr(cls, "run")
