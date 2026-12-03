"""Coverage for capabilities introduced by Home Assistant 2026.12."""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest
from homeassistant.core import Context
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.setup import async_setup_component
from tests.ha_test_compat import MockConfigEntry

from custom_components.mcp_assist.agent import MCPAssistConversationEntity
from custom_components.mcp_assist.const import CONF_ENABLE_ASSIST_BRIDGE
from custom_components.mcp_assist.domain_registry import (
    validate_domain_action,
    validate_service_parameters,
)
from custom_components.mcp_assist.mcp_server import MCPServer
from custom_components.mcp_assist.request_context import (
    REQUEST_HA_CONTEXT,
    HAContextScope,
    create_native_llm_context,
)

HAS_AGENT_ID = "agent_id" in inspect.signature(llm.LLMContext).parameters
try:
    from homeassistant.components.intent.llm import ScheduleCommandTool  # noqa: F401
except ImportError:
    HAS_SCHEDULE_COMMAND = False
else:
    HAS_SCHEDULE_COMMAND = True


@pytest.mark.parametrize(
    ("action", "service"),
    [
        ("create_timer", "create_timer"),
        ("start", "create_timer"),
        ("stop", "cancel_timer"),
        ("resume", "unpause_timer"),
        ("list", "get_timers"),
        ("add_time", "add_time"),
    ],
)
def test_timer_list_actions_resolve(action, service):
    assert validate_domain_action("timer_list", action) == (True, service)


def test_timer_helper_aliases_are_unchanged():
    assert validate_domain_action("timer", "stop") == (True, "cancel")
    assert validate_domain_action("timer", "change") == (True, "change")


@pytest.mark.parametrize(
    ("service", "data", "valid"),
    [
        ("create_timer", {"duration": "00:05:00"}, True),
        ("create_timer", {"name": "Tea"}, False),
        ("add_time", {"timer_id": "abc", "duration": 60}, True),
        ("add_time", {"duration": 60}, False),
        ("pause_timer", {}, False),
        ("get_timers", {}, True),
    ],
)
def test_timer_list_required_parameters(service, data, valid):
    assert validate_service_parameters("timer_list", service, data)[0] is valid


def test_native_context_without_a_dispatch_has_no_device_or_agent():
    llm_context = create_native_llm_context("mcp_assist")
    assert llm_context.device_id is None
    assert llm_context.language == "*"
    assert llm_context.context.user_id is None
    if HAS_AGENT_ID:
        assert llm_context.agent_id is None


def test_native_context_uses_only_an_active_dispatch_scope():
    scope = HAContextScope(
        Context(user_id="user-a"), "call_assist_tool",
        device_id="satellite", agent_id="conversation.example", language="en",
    )
    token = REQUEST_HA_CONTEXT.set(scope)
    try:
        llm_context = create_native_llm_context("mcp_assist")
        assert (llm_context.device_id, llm_context.language) == ("satellite", "en")
        assert llm_context.context.user_id == "user-a"
        if HAS_AGENT_ID:
            assert llm_context.agent_id == "conversation.example"
        scope.active = False
        revoked = create_native_llm_context("mcp_assist")
        assert revoked.device_id is None
        assert revoked.context.user_id is None
    finally:
        REQUEST_HA_CONTEXT.reset(token)


async def test_assist_bridge_dispatch_carries_the_conversation_device(
    hass, profile_entry_factory, system_entry_factory,
):
    system_entry_factory(data={CONF_ENABLE_ASSIST_BRIDGE: True})
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())
    agent.entity_id = "conversation.example"
    captured = []

    async def handle(params):
        await asyncio.sleep(0)
        llm_context = create_native_llm_context("mcp_assist")
        captured.append((llm_context.device_id, getattr(llm_context, "agent_id", None)))
        return {"content": [{"type": "text", "text": "ok"}]}

    hass.data.setdefault("mcp_assist", {})["shared_mcp_server"] = SimpleNamespace(
        handle_tool_call=handle
    )
    user_input = SimpleNamespace(
        context=Context(), device_id="satellite", agent_id=None, language="en",
    )
    await agent._call_mcp_tool("list_assist_tools", {}, user_input)
    assert captured == [("satellite", "conversation.example" if HAS_AGENT_ID else None)]
    assert REQUEST_HA_CONTEXT.get() is None


@pytest.mark.skipif(not HAS_AGENT_ID, reason="Home Assistant before 2026.12")
async def test_native_timer_and_delayed_command_tools_follow_the_satellite(
    hass, profile_entry_factory, system_entry_factory,
):
    from homeassistant.components.intent import async_register_timer_handler

    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "intent", {})
    assert await async_setup_component(hass, "llm", {})
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    config_entry = MockConfigEntry(domain="test")
    config_entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=config_entry.entry_id, identifiers={("test", "satellite")},
    )
    unregister = async_register_timer_handler(hass, device.id, lambda *args: None)

    async def native_tool_names(**scope_fields):
        token = REQUEST_HA_CONTEXT.set(
            HAContextScope(Context(), "list_assist_tools", **scope_fields)
            if scope_fields else None
        )
        try:
            llm_api = await server._get_assist_api_instance()
        finally:
            REQUEST_HA_CONTEXT.reset(token)
        return {tool.name.rsplit("__", 1)[-1] for tool in llm_api.tools}

    try:
        external = await native_tool_names()
        assert "HassStartTimer" not in external
        assert "schedule_command" not in external

        satellite = await native_tool_names(
            device_id=device.id, agent_id="conversation.example", language="en",
        )
        assert "HassStartTimer" in satellite
        assert ("schedule_command" in satellite) is HAS_SCHEDULE_COMMAND

        text_chat = await native_tool_names(agent_id="conversation.example", language="en")
        assert "HassStartTimer" not in text_chat
        assert ("schedule_command" in text_chat) is HAS_SCHEDULE_COMMAND
    finally:
        unregister()


def _timer_tool(*keys):
    return SimpleNamespace(
        name="HassStartTimer", parameters=SimpleNamespace(schema=dict.fromkeys(keys))
    )


def test_hidden_timer_conversation_command_is_dropped():
    from custom_components.mcp_assist.mcp_server import _without_hidden_timer_command

    args = {"minutes": 5, "conversation_command": "turn off the light"}
    hidden = SimpleNamespace(tools=[_timer_tool("minutes")])
    assert _without_hidden_timer_command(hidden, "HassStartTimer", args) == {"minutes": 5}
    advertised = SimpleNamespace(tools=[_timer_tool("minutes", "conversation_command")])
    assert _without_hidden_timer_command(advertised, "HassStartTimer", args) == args
