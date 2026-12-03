"""Tests for tool packages that replace native Assist tools."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from custom_components.mcp_assist.const import (
    CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS,
    CUSTOM_TOOL_MANIFEST_FILENAME,
)
from custom_components.mcp_assist.mcp_server import MCPServer
from custom_components.mcp_assist.tools import CustomToolsLoader
from custom_components.mcp_assist.tools.external_loader import ExternalCustomToolLoader


def _write_manifest(tmp_path, **extra):
    tool_dir = tmp_path / "sample_tool"
    tool_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "id": "sample_tool",
        "name": "Sample Tool",
        "description": "Sample package.",
        "version": "1.0.0",
        "entrypoint": "tool:SampleTool",
        **extra,
    }
    (tool_dir / CUSTOM_TOOL_MANIFEST_FILENAME).write_text(json.dumps(manifest))
    return tool_dir


def test_manifest_reads_replaced_assist_tools(hass, tmp_path):
    loader = ExternalCustomToolLoader(hass)
    tool_dir = _write_manifest(
        tmp_path,
        replaces_assist_tools=["schedule_command", "intent__HassStartTimer", "schedule_command"],
    )
    manifest = loader._load_manifest_from_disk(tool_dir)
    assert manifest.replaces_assist_tools == ("schedule_command", "intent__HassStartTimer")


def test_manifest_without_replacements_replaces_nothing(hass, tmp_path):
    loader = ExternalCustomToolLoader(hass)
    manifest = loader._load_manifest_from_disk(_write_manifest(tmp_path))
    assert manifest.replaces_assist_tools == ()


@pytest.mark.parametrize(
    "value",
    ["schedule_command", ["bad name"], ["schedule_command\n"], [""], [3], {"a": 1}, None, "",
     False],
)
def test_manifest_rejects_invalid_replacements(hass, tmp_path, value):
    loader = ExternalCustomToolLoader(hass)
    tool_dir = _write_manifest(tmp_path, replaces_assist_tools=value)
    with pytest.raises(ValueError, match="replaces_assist_tools"):
        loader._load_manifest_from_disk(tool_dir)


def _package(name, replaces):
    manifest = SimpleNamespace(name=name, tool_id=name.lower(), replaces_assist_tools=replaces)
    return SimpleNamespace(manifest=manifest, instance=SimpleNamespace(), tool_definitions=[])


def _loader(hass, *, external_enabled=True):
    loader = CustomToolsLoader(hass)
    loader.external_tools_enabled = lambda: external_enabled
    loader.builtin_packages = [_package("Builtin", ("HassCancelTimer",))]
    loader.external_tools = [_package("Scheduler", ("schedule_command",))]
    loader._capture_assist_tool_replacements()
    return loader


def test_loader_reports_replacements_from_loaded_packages(hass):
    assert _loader(hass).get_replaced_assist_tools() == {
        "HassCancelTimer": "Builtin",
        "schedule_command": "Scheduler",
    }


def test_disabled_external_packages_replace_nothing(hass):
    loader = _loader(hass, external_enabled=False)
    assert loader.get_replaced_assist_tools() == {"HassCancelTimer": "Builtin"}


async def test_replacements_survive_the_reload_window(hass):
    loader = _loader(hass)
    async def shutdown():
        return None
    loader.external_tools[0].instance.async_shutdown = shutdown
    await loader._shutdown_external_tools()
    loader._refresh_tool_registry()
    assert loader.get_replaced_assist_tools()["schedule_command"] == "Scheduler"

    loader._capture_assist_tool_replacements()
    assert "schedule_command" not in loader.get_replaced_assist_tools()


def _native_tool(name, *schema_keys):
    return SimpleNamespace(
        name=name,
        description=f"{name} description",
        parameters=SimpleNamespace(schema=dict.fromkeys(schema_keys)),
    )


def _server(hass, profile_entry_factory, replaced, prompt="", tools=None):
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(get_replaced_assist_tools=lambda: dict(replaced))
    called = []
    llm_api = SimpleNamespace(
        api=SimpleNamespace(id="assist", name="Assist"),
        api_prompt=prompt,
        custom_serializer=None,
        tools=tools if tools is not None else [
            _native_tool("intent__HassTurnOn", "name"),
            _native_tool("intent__HassStartTimer", "minutes"),
            _native_tool("intent__schedule_command", "command", "minutes"),
        ],
    )

    async def get_api():
        return llm_api

    async def call(*args):
        called.append(args)
        return {"ok": True}, False

    server._get_assist_api_instance = get_api
    server._call_llm_api_tool = call
    server._format_llm_tool_input_schema = lambda tool, serializer: {"type": "object"}
    return server, called


def _payload(result):
    text = result["content"][0]["text"]
    return json.loads(text[text.index("{"):])


async def test_list_assist_tools_hides_replaced_tools(hass, profile_entry_factory):
    server, _ = _server(hass, profile_entry_factory, {"schedule_command": "Scheduler"})
    payload = _payload(await server.tool_list_assist_tools({}))
    names = [tool["name"] for tool in payload["tools"]]
    assert names == ["intent__HassTurnOn", "intent__HassStartTimer"]
    assert payload["tool_count"] == 2
    assert payload["replaced_tools"] == {"intent__schedule_command": "Scheduler"}


async def test_list_assist_tools_is_unchanged_without_replacements(
    hass, profile_entry_factory
):
    server, _ = _server(hass, profile_entry_factory, {})
    payload = _payload(await server.tool_list_assist_tools({}))
    assert len(payload["tools"]) == 3
    assert "replaced_tools" not in payload


@pytest.mark.parametrize(
    ("replaced", "tool_name"),
    [
        ({"schedule_command": "Scheduler"}, "schedule_command"),
        ({"schedule_command": "Scheduler"}, "intent__schedule_command"),
        ({"intent__schedule_command": "Scheduler"}, "schedule_command"),
    ],
)
async def test_call_assist_tool_refuses_replaced_tools(
    hass, profile_entry_factory, replaced, tool_name
):
    server, called = _server(hass, profile_entry_factory, replaced)
    result = await server.tool_call_assist_tool(
        {"tool_name": tool_name, "arguments": {"command": "Turn off the lamp", "minutes": 5}}
    )
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "Scheduler" in text and "Nothing was called" in text
    assert called == []


async def test_call_assist_tool_still_calls_other_tools(hass, profile_entry_factory):
    server, called = _server(hass, profile_entry_factory, {"schedule_command": "Scheduler"})
    result = await server.tool_call_assist_tool(
        {"tool_name": "HassTurnOn", "arguments": {"name": "Lamp"}}
    )
    assert result["isError"] is False
    assert len(called) == 1


@pytest.mark.parametrize("replaced_name", ["schedule_command", "intent__schedule_command"])
@pytest.mark.parametrize("offers_scheduler", [True, False])
async def test_hidden_timer_command_points_to_the_replacement(
    hass, profile_entry_factory, replaced_name, offers_scheduler
):
    tools = [_native_tool("intent__HassStartTimer", "minutes")]
    if offers_scheduler:
        tools.append(_native_tool("intent__schedule_command", "command", "minutes"))
    server, called = _server(
        hass, profile_entry_factory, {replaced_name: "Scheduler"}, tools=tools
    )
    result = await server.tool_call_assist_tool({
        "tool_name": "HassStartTimer",
        "arguments": {"minutes": 5, "conversation_command": "turn off the light"},
    })
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "Scheduler tool package" in text
    assert "schedule_command" not in text
    assert called == []


async def test_assist_prompt_notes_replaced_tools(hass, profile_entry_factory):
    prompt = "It can still run a command later with intent__schedule_command."
    server, _ = _server(
        hass, profile_entry_factory, {"schedule_command": "Scheduler"}, prompt=prompt
    )
    text = (await server.tool_get_assist_prompt({}))["content"][0]["text"]
    assert prompt in text
    assert "intent__schedule_command is replaced by the Scheduler tool package" in text

    server, _ = _server(hass, profile_entry_factory, {}, prompt=prompt)
    text = (await server.tool_get_assist_prompt({}))["content"][0]["text"]
    assert "replaced" not in text


async def test_broken_replacement_lookup_never_blocks_native_tools(
    hass, profile_entry_factory
):
    server, called = _server(hass, profile_entry_factory, {})

    def broken():
        raise RuntimeError("registry unavailable")

    server.tools = SimpleNamespace(get_replaced_assist_tools=broken)
    result = await server.tool_call_assist_tool(
        {"tool_name": "schedule_command", "arguments": {"command": "x", "minutes": 1}}
    )
    assert result["isError"] is False
    assert len(called) == 1


def _context(entry):
    return {"profile_entry_id": entry.entry_id}


async def test_profile_without_custom_tools_keeps_native_tools(hass, profile_entry_factory):
    server, called = _server(hass, profile_entry_factory, {"schedule_command": "Scheduler"})
    no_tools = profile_entry_factory(
        unique_id="mcp_assist_no_custom_tools",
        options={CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS: False},
    )
    context = _context(no_tools)

    payload = _payload(await server.tool_list_assist_tools({}, context=context))
    assert len(payload["tools"]) == 3
    assert "replaced_tools" not in payload

    result = await server.tool_call_assist_tool(
        {"tool_name": "schedule_command", "arguments": {"command": "x", "minutes": 1}},
        context=context,
    )
    assert result["isError"] is False
    assert len(called) == 1

    with_tools = profile_entry_factory(unique_id="mcp_assist_with_custom_tools")
    result = await server.tool_call_assist_tool(
        {"tool_name": "schedule_command", "arguments": {"command": "x", "minutes": 1}},
        context=_context(with_tools),
    )
    assert result["isError"] is True
    assert len(called) == 1


async def test_dispatch_passes_profile_context_to_bridge(hass, profile_entry_factory):
    server, called = _server(hass, profile_entry_factory, {"schedule_command": "Scheduler"})
    no_tools = profile_entry_factory(
        unique_id="mcp_assist_no_custom_tools",
        options={CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS: False},
    )
    server._is_tool_enabled = lambda name: True
    result = await server._handle_tool_call({
        "name": "call_assist_tool",
        "arguments": {"tool_name": "schedule_command", "arguments": {"command": "x"}},
        "context": _context(no_tools),
    })
    assert result["isError"] is False, result
    assert len(called) == 1


async def test_timer_command_goes_to_the_replacement_when_core_still_offers_it(
    hass, profile_entry_factory
):
    tools = [_native_tool("intent__HassStartTimer", "minutes", "conversation_command")]
    server, called = _server(
        hass, profile_entry_factory, {"schedule_command": "Scheduler"}, tools=tools
    )
    result = await server.tool_call_assist_tool({
        "tool_name": "HassStartTimer",
        "arguments": {"minutes": 5, "conversation_command": "turn off the light"},
    })
    assert result["isError"] is True
    assert "Scheduler tool package" in result["content"][0]["text"]
    assert called == []

    result = await server.tool_call_assist_tool(
        {"tool_name": "HassStartTimer", "arguments": {"minutes": 5}}
    )
    assert result["isError"] is False
    assert len(called) == 1


async def test_assist_prompt_notes_bare_tool_names(hass, profile_entry_factory):
    prompt = "Use schedule_command to run a command later."
    server, _ = _server(
        hass, profile_entry_factory, {"schedule_command": "Scheduler"}, prompt=prompt
    )
    text = (await server.tool_get_assist_prompt({}))["content"][0]["text"]
    assert "intent__schedule_command is replaced by the Scheduler tool package" in text


async def test_replaced_live_context_is_not_called(hass, profile_entry_factory):
    tools = [_native_tool("GetLiveContext")]
    server, called = _server(
        hass, profile_entry_factory, {"GetLiveContext": "Context"}, tools=tools
    )
    result = await server.tool_get_assist_context_snapshot({})
    assert result["isError"] is True
    assert "Context tool package" in result["content"][0]["text"]
    assert called == []

    payload = _payload(await server.tool_list_assist_tools({}))
    assert payload["has_live_context_tool"] is False
