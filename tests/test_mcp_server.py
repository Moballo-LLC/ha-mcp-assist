"""Tests for MCP server configuration-sensitive behavior."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
import socket
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

from aiohttp import ClientSession, WSCloseCode, WSMsgType
from aiohttp.test_utils import make_mocked_request
import yarl
from homeassistant.components.weather import WeatherEntityFeature
from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.util import dt as dt_util
import pytest
import voluptuous as vol

import custom_components.mcp_assist.mcp_server as mcp_server_module
from custom_components.mcp_assist.tools.packages.recorder import (
    history as recorder_history_module,
)
from custom_components.mcp_assist.tools.builtin_catalog import (
    load_builtin_tool_toggle_specs,
)
from custom_components.mcp_assist.tools.packages.llm_api_bridge.llm_api_bridge import (
    LLM_API_BRIDGE_TOOL_DEFINITIONS,
    LLMApiBridgeTool,
)
from custom_components.mcp_assist.tools.packages.memory.memory import MemoryTool
from custom_components.mcp_assist.tools.packages.recorder.recorder import RECORDER_TOOL_DEFINITIONS
from custom_components.mcp_assist.tools.packages.response_service.response_services import (
    RESPONSE_SERVICE_TOOL_DEFINITIONS,
)
from custom_components.mcp_assist.tools.packages.weather_forecast.weather import WEATHER_TOOL_DEFINITIONS
from custom_components.mcp_assist.const import (
    CONF_API_KEY,
    CONF_ALLOWED_IPS,
    CONF_ALLOW_QUERY_TOKEN_AUTH,
    CONF_MCP_BEARER_TOKEN,
    CONF_ENABLE_ASSIST_BRIDGE,
    CONF_ENABLE_CALCULATOR_TOOLS,
    CONF_ENABLE_DEVICE_TOOLS,
    CONF_ENABLE_LLM_API_BRIDGE,
    CONF_ENABLE_MEMORY_TOOLS,
    CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT,
    CONF_ENABLE_RECORDER_TOOLS,
    CONF_ENABLE_RESPONSE_SERVICE_TOOLS,
    CONF_ENABLE_UNIT_CONVERSION_TOOLS,
    CONF_ENABLE_WEB_SEARCH,
    CONF_ENABLE_WEATHER_FORECAST_TOOL,
    CONF_LMSTUDIO_URL,
    CONF_LLM_API_ALLOWLIST,
    CONF_MODEL_NAME,
    CONF_OPENAI_API_TRANSPORT,
    CONF_OPENAI_IMAGE_MODEL,
    CONF_SERVER_TYPE,
    DOMAIN,
    OPENAI_API_TRANSPORT_RESPONSES,
    OPENAI_API_TRANSPORT_AUTO,
    OPENAI_BASE_URL,
    SERVER_TYPE_OPENAI,
    SERVER_TYPE_ANTHROPIC,
)
from custom_components.mcp_assist.mcp_server import MCPServer
from custom_components.mcp_assist.llm_tool_result import normalize_llm_tool_result
from custom_components.mcp_assist.registry_compat import iter_registry_items

BUILTIN_SPECS = load_builtin_tool_toggle_specs()
SECRET_CANARY = "not-a-real-secret-canary-12345"


class _EchoLLMTool(llm.Tool):
    """Small fake Home Assistant LLM tool for bridge tests."""

    name = "EchoIntent"
    description = "Echo a value through a fake third-party LLM API."
    parameters = vol.Schema({vol.Required("value"): str})

    async def async_call(
        self,
        hass,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> dict[str, Any]:
        """Return the provided value and basic context metadata."""
        return {
            "echo": tool_input.tool_args["value"],
            "external": tool_input.external,
            "platform": llm_context.platform,
        }


class _FakeLLMAPI(llm.API):
    """Small fake third-party Home Assistant LLM API for bridge tests."""

    async def async_get_api_instance(
        self,
        llm_context: llm.LLMContext,
    ) -> llm.APIInstance:
        """Return a fake API instance with one tool."""
        return llm.APIInstance(
            api=self,
            api_prompt="Use EchoIntent for fake LLM intent testing.",
            llm_context=llm_context,
            tools=[_EchoLLMTool()],
        )


def test_create_assist_llm_context_supports_legacy_user_prompt(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Older HA LLMContext constructors should receive a blank user prompt."""

    class _LegacyLLMContext:
        def __init__(
            self,
            *,
            platform: str,
            context: Any,
            language: str,
            assistant: str,
            device_id: str | None,
            user_prompt: str,
        ) -> None:
            self.platform = platform
            self.context = context
            self.language = language
            self.assistant = assistant
            self.device_id = device_id
            self.user_prompt = user_prompt

    monkeypatch.setattr(mcp_server_module.llm, "LLMContext", _LegacyLLMContext)
    server = MCPServer(hass, 8099, profile_entry_factory())

    context = server._create_assist_llm_context()

    assert context.platform == DOMAIN
    assert context.language == "*"
    assert context.assistant == "conversation"
    assert context.device_id is None
    assert context.user_prompt == ""


def test_create_llm_tool_input_supports_legacy_external_keyword(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Older HA ToolInput constructors should not reject bridge calls."""

    class _LegacyToolInput:
        def __init__(self, *, tool_name, tool_args) -> None:
            self.tool_name = tool_name
            self.tool_args = tool_args

    monkeypatch.setattr(mcp_server_module.llm, "ToolInput", _LegacyToolInput)
    server = MCPServer(hass, 8099, profile_entry_factory())

    tool_input = server._create_llm_tool_input(
        "EchoIntent",
        {"value": "hello"},
        external=True,
    )

    assert tool_input.tool_name == "EchoIntent"
    assert tool_input.tool_args == {"value": "hello"}
    assert not hasattr(tool_input, "external")


def _json_payload_from_text_result(result: dict[str, Any]) -> dict[str, Any]:
    """Extract the JSON payload appended after a text header."""
    return json.loads(result["content"][0]["text"].split("\n\n", 1)[1])


def test_sanitize_log_value_escapes_line_breaks() -> None:
    """User-controlled log values should not be able to add log lines."""
    assert mcp_server_module._sanitize_log_value("one\ntwo\rthree") == (
        "one\\ntwo\\rthree"
    )


@pytest.mark.parametrize(
    ("legacy_value", "expected_kelvin"),
    [(250, 4000), (3200, 3200), ("500", 2000)],
)
def test_migrate_deprecated_light_color_temp(
    legacy_value: object,
    expected_kelvin: int,
) -> None:
    """Legacy mired and mislabeled Kelvin values should migrate in one turn."""
    data = {"color_temp": legacy_value}

    error = mcp_server_module._migrate_deprecated_light_color_temp(data)

    assert error is None
    assert data == {"color_temp_kelvin": expected_kelvin}


def test_migrate_deprecated_light_color_temp_preserves_explicit_kelvin() -> None:
    """An explicit modern value should win when both keys are supplied."""
    data = {"color_temp": "invalid", "color_temp_kelvin": 2700}

    error = mcp_server_module._migrate_deprecated_light_color_temp(data)

    assert error is None
    assert data == {"color_temp_kelvin": 2700}


def test_sanitize_log_value_redacts_common_secret_markers() -> None:
    """User-controlled log values should not expose common secret markers."""
    sanitized = mcp_server_module._sanitize_log_value(
        "Authorization: Bearer abc123 api_key=secret-token password=hunter2 "
        '{"api_key":"quoted-secret","token":"quoted-token"} '
        "{'secret': 'dict-secret'}"
    )

    assert "Authorization" not in sanitized
    assert "Bearer" not in sanitized
    assert "api_key" not in sanitized
    assert "password" not in sanitized
    assert "abc123" not in sanitized
    assert "secret-token" not in sanitized
    assert "hunter2" not in sanitized
    assert "quoted-secret" not in sanitized
    assert "quoted-token" not in sanitized
    assert "dict-secret" not in sanitized
    assert "[redacted]" in sanitized


def _builtin_spec(tool_name: str):
    """Return the built-in packaged-tool spec for a tool name."""
    for spec in BUILTIN_SPECS:
        if tool_name in spec.tool_names:
            return spec
    raise AssertionError(f"Missing built-in spec for {tool_name}")


def _domain_package_tool_stub() -> SimpleNamespace:
    """Return a custom-tool stub exposing the built-in domain package definitions."""
    tool_definitions = [
        *RECORDER_TOOL_DEFINITIONS,
        *RESPONSE_SERVICE_TOOL_DEFINITIONS,
        *WEATHER_TOOL_DEFINITIONS,
    ]
    tool_names = {tool["name"] for tool in tool_definitions}
    return SimpleNamespace(
        get_tool_definitions=lambda: list(tool_definitions),
        is_custom_tool=lambda tool_name: tool_name in tool_names,
        get_cache_signature=lambda: tuple(sorted(tool_names)),
    )


def _llm_api_bridge_tool_stub() -> SimpleNamespace:
    """Return a custom-tool stub exposing the built-in LLM API Bridge package."""
    tool_definitions = list(LLM_API_BRIDGE_TOOL_DEFINITIONS)
    tool_names = {tool["name"] for tool in tool_definitions}
    return SimpleNamespace(
        get_tool_definitions=lambda: list(tool_definitions),
        is_custom_tool=lambda tool_name: tool_name in tool_names,
        get_builtin_toggle_spec=lambda name: _builtin_spec(name),
        get_builtin_toggle_specs=lambda: BUILTIN_SPECS,
        get_cache_signature=lambda: tuple(sorted(tool_names)),
    )


def _is_exact_http_origin(url: object, *, scheme: str, host: str, port: int) -> bool:
    """Return whether a URL matches an exact origin."""
    parsed_url = yarl.URL(str(url))
    parsed_port = parsed_url.explicit_port
    if parsed_port is None and parsed_url.scheme == "http":
        parsed_port = 80
    if parsed_port is None and parsed_url.scheme == "https":
        parsed_port = 443
    return (
        parsed_url.scheme == scheme
        and parsed_url.host == host
        and parsed_port == port
        and parsed_url.user is None
        and parsed_url.password is None
    )


def _is_allowlisted_external_image_url(url: object) -> bool:
    """Return whether a URL is under the exact allowlisted external image base."""
    parsed_url = yarl.URL(str(url))
    if not _is_exact_http_origin(
        parsed_url,
        scheme="https",
        host="images.example.com",
        port=443,
    ):
        return False
    return parsed_url.path == "/weather" or parsed_url.path.startswith("/weather/")


def test_server_collects_allowed_ips_from_url_and_shared_settings(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The MCP server should whitelist localhost, LM Studio host, and configured networks."""
    system_entry_factory(data={CONF_ALLOWED_IPS: "10.0.0.0/24,192.168.1.25"})
    entry = profile_entry_factory(
        data={CONF_LMSTUDIO_URL: "http://192.168.50.12:11434"}
    )

    server = MCPServer(hass, 8099, entry)

    assert "127.0.0.1" in server.allowed_ips
    assert "::1" in server.allowed_ips
    assert "192.168.50.12" in server.allowed_ips
    assert "10.0.0.0/24" in server.allowed_ips
    assert "192.168.1.25" in server.allowed_ips


def test_server_bearer_auth_uses_shared_token(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Bearer-token auth should come from shared MCP server settings."""
    system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "test-token-123456"})
    server = MCPServer(hass, 8099, profile_entry_factory())

    assert server.bearer_auth_required is True
    assert server._is_request_authenticated(
        SimpleNamespace(
            headers={"Authorization": "Bearer test-token-123456"},
            query={},
        )
    )
    assert not server._is_request_authenticated(
        SimpleNamespace(headers={}, query={"access_token": "test-token-123456"})
    )
    assert not server._is_request_authenticated(
        SimpleNamespace(
            headers={"Authorization": "Bearer wrong-token"},
            query={},
        )
    )


def test_server_allows_query_token_auth_only_when_explicitly_enabled(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Legacy URL-token authentication must require an explicit compatibility opt-in."""
    system_entry_factory(
        data={
            CONF_MCP_BEARER_TOKEN: "test-token-123456",
            CONF_ALLOW_QUERY_TOKEN_AUTH: True,
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())

    assert server._is_request_authenticated(
        SimpleNamespace(headers={}, query={"access_token": "test-token-123456"})
    )


@pytest.mark.asyncio
async def test_mcp_results_are_redacted_before_serialization(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Nested secret canaries must not cross the JSON-RPC response boundary."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.handle_tool_call = AsyncMock(
        return_value={
            "content": [
                {
                    "type": "text",
                    "text": f"api_key={SECRET_CANARY}",
                }
            ],
            "structuredContent": {
                "headers": {"Authorization": f"Bearer {SECRET_CANARY}"},
                "access_token": SECRET_CANARY,
                "safe": "kept",
                "signature": "detached-signature",
                "token": "page-123456",
                "instructions": "Press key: Enter",
                "next_url": "https://example.com/items?token=page-123456",
                "opaque": {"token": "0123456789abcdef0123456789abcdef"},
            },
        }
    )

    response = await server.process_mcp_message(
        {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "external_status", "arguments": {}},
            "id": "canary-result",
        }
    )
    serialized = json.dumps(response)

    assert SECRET_CANARY not in serialized
    structured = response["result"]["structuredContent"]
    assert structured["safe"] == "kept"
    assert structured["signature"] == "detached-signature"
    assert structured["token"] == "page-123456"
    assert structured["instructions"] == "Press key: Enter"
    assert structured["next_url"].endswith("?token=page-123456")
    assert structured["opaque"]["token"] == "[redacted]"
    assert "[redacted]" in serialized


@pytest.mark.asyncio
async def test_tools_list_preserves_credential_named_schema_properties(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Schema property names must not be rewritten as if they were result values."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    schema = {
        "type": "object",
        "properties": {
            "password": {"type": "string"},
            "token": {"type": "string"},
        },
    }
    server.handle_tools_list = AsyncMock(
        return_value={
            "tools": [
                {
                    "name": "schema_tool",
                    "inputSchema": schema,
                }
            ]
        }
    )

    response = await server.process_mcp_message(
        {
            "jsonrpc": "2.0",
            "method": "tools/list",
            "id": "schema-list-1",
        }
    )

    assert response["id"] == "schema-list-1"
    assert response["result"]["tools"][0]["inputSchema"] == schema


@pytest.mark.asyncio
async def test_process_mcp_message_echoes_safe_id_exactly(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Safe JSON-RPC IDs must retain their exact value for client correlation."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.handle_initialize = AsyncMock(return_value={"ok": True})
    request_id = "token=page-123456"

    response = await server.process_mcp_message(
        {
            "jsonrpc": "2.0",
            "method": "initialize",
            "id": request_id,
        }
    )

    assert response["id"] == request_id
    assert response["result"] == {"ok": True}


@pytest.mark.asyncio
async def test_process_mcp_message_echoes_opaque_id_exactly(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Valid string IDs remain opaque even when their content looks sensitive."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.handle_tools_list = AsyncMock(return_value={"tools": []})
    request_id = "api_key=build-123"

    response = await server.process_mcp_message(
        {
            "jsonrpc": "2.0",
            "method": "tools/list",
            "id": request_id,
        }
    )

    assert response == {
        "jsonrpc": "2.0",
        "result": {"tools": []},
        "id": request_id,
    }
    server.handle_tools_list.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_mcp_exception_is_redacted_in_response_and_logs(
    hass, profile_entry_factory, system_entry_factory, caplog
) -> None:
    """Exception canaries must not cross response or Home Assistant log boundaries."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.handle_tool_call = AsyncMock(
        side_effect=RuntimeError(f"Authorization: Bearer {SECRET_CANARY}")
    )

    with caplog.at_level(logging.ERROR, logger=mcp_server_module._LOGGER.name):
        response = await server.process_mcp_message(
            {
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "external_status", "arguments": {}},
                "id": "canary-error",
            }
        )

    assert SECRET_CANARY not in json.dumps(response)
    assert SECRET_CANARY not in caplog.text
    assert "[redacted]" in json.dumps(response)


@pytest.mark.asyncio
async def test_external_diagnostics_are_redacted_before_serialization(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """External package diagnostics must not serialize credential canaries."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_external_diagnostics=lambda: {
            "enabled": True,
            "load_errors": [
                f"Failed https://user:{SECRET_CANARY}@example.com/package"
            ],
            "credentials": {"access_token": SECRET_CANARY},
        }
    )

    response = await server.handle_external_tool_diagnostics(
        SimpleNamespace(remote="127.0.0.1", headers={}, query={})
    )

    assert SECRET_CANARY not in response.text
    assert "[redacted]" in response.text


@pytest.mark.asyncio
async def test_health_and_json_rpc_require_bearer_token_when_configured(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Configured bearer auth should protect diagnostics and JSON-RPC endpoints."""
    system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "test-token-123456"})
    server = MCPServer(hass, 8099, profile_entry_factory())
    server._get_tools_list = AsyncMock(return_value=[])

    missing_health = await server.handle_health(
        SimpleNamespace(remote="127.0.0.1", headers={}, query={})
    )
    assert missing_health.status == 401
    assert missing_health.headers["WWW-Authenticate"] == 'Bearer realm="ha-mcp-assist"'

    authenticated_health = await server.handle_health(
        SimpleNamespace(
            remote="127.0.0.1",
            headers={"Authorization": "Bearer test-token-123456"},
            query={},
        )
    )
    assert authenticated_health.status == 200

    missing_rpc = await server.handle_mcp_request(
        SimpleNamespace(remote="127.0.0.1", headers={}, query={})
    )
    assert missing_rpc.status == 401
    payload = json.loads(missing_rpc.text)
    assert payload["error"]["message"] == "Unauthorized: bearer token required"


@pytest.mark.asyncio
async def test_missing_bearer_token_rejections_do_not_warn(
    hass, profile_entry_factory, system_entry_factory, caplog
) -> None:
    """Expected missing-token rejects should not create warning-level HA alerts."""
    system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "test-token-123456"})
    server = MCPServer(hass, 8099, profile_entry_factory())

    with caplog.at_level(logging.WARNING, logger=mcp_server_module._LOGGER.name):
        response = await server.handle_mcp_request(
            SimpleNamespace(remote="127.0.0.1", headers={}, query={})
        )

    assert response.status == 401
    assert "missing bearer token" not in caplog.text
    assert "unauthenticated client" not in caplog.text


@pytest.mark.asyncio
async def test_invalid_bearer_token_rejections_still_warn(
    hass, profile_entry_factory, system_entry_factory, caplog
) -> None:
    """Wrong bearer tokens should remain visible as warning-level security signals."""
    system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "test-token-123456"})
    server = MCPServer(hass, 8099, profile_entry_factory())

    with caplog.at_level(logging.WARNING, logger=mcp_server_module._LOGGER.name):
        response = await server.handle_health(
            SimpleNamespace(
                remote="127.0.0.1",
                headers={"Authorization": "Bearer wrong-token"},
                query={},
            )
        )

    assert response.status == 401
    assert "invalid bearer token" in caplog.text


@pytest.mark.asyncio
async def test_server_applies_shared_allowed_ips_and_reloads_tools(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Running servers should refresh shared allowlists and package tools."""
    system_entry = system_entry_factory(
        data={CONF_ALLOWED_IPS: "10.0.0.0/24"}
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        reload_tool_packages=AsyncMock(
            return_value={
                "external_custom_tools_enabled": False,
                "external_packages": [],
                "built_in_packages": [],
            }
        )
    )
    server.broadcast_notification = AsyncMock()
    removed_ws = Mock()
    removed_ws.close = AsyncMock()
    kept_ws = Mock()
    kept_ws.close = AsyncMock()
    server._websocket_clients = {
        removed_ws: "10.0.0.10",
        kept_ws: "192.168.1.25",
    }
    removed_sse = Mock()
    removed_sse.write_eof = AsyncMock()
    kept_sse = Mock()
    kept_sse.write_eof = AsyncMock()
    server.sse_clients = [removed_sse, kept_sse]
    server._sse_client_ips = {
        removed_sse: "10.0.0.10",
        kept_sse: "192.168.1.25",
    }
    removed_progress = asyncio.Queue()
    kept_progress = asyncio.Queue()
    server.progress_queues = {removed_progress, kept_progress}
    server._progress_queue_ips = {
        removed_progress: "10.0.0.10",
        kept_progress: "192.168.1.25",
    }

    assert "10.0.0.0/24" in server.allowed_ips

    hass.config_entries.async_update_entry(
        system_entry,
        data={**system_entry.data, CONF_ALLOWED_IPS: "192.168.1.25"},
    )

    result = await server.async_apply_shared_settings()

    assert "192.168.1.25" in server.allowed_ips
    assert "10.0.0.0/24" not in server.allowed_ips
    assert result["allowed_ips"] == server.allowed_ips
    removed_ws.close.assert_awaited_once_with(
        code=WSCloseCode.POLICY_VIOLATION,
        message=b"IP no longer authorized",
    )
    kept_ws.close.assert_not_awaited()
    assert removed_ws not in server._websocket_clients
    assert kept_ws in server._websocket_clients
    removed_sse.write_eof.assert_awaited_once()
    kept_sse.write_eof.assert_not_awaited()
    assert removed_sse not in server.sse_clients
    assert kept_sse in server.sse_clients
    assert removed_progress not in server.progress_queues
    assert removed_progress.get_nowait() is None
    assert kept_progress in server.progress_queues
    assert kept_progress.empty()
    server.tools.reload_tool_packages.assert_awaited_once()
    server.broadcast_notification.assert_awaited_once_with(
        "notifications/tools/list_changed"
    )


@pytest.mark.asyncio
async def test_server_keeps_previous_auth_when_shared_apply_reload_fails(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Failed shared applies should not leave the running server on a rolled-back token."""
    system_entry = system_entry_factory(
        data={
            CONF_ALLOWED_IPS: "10.0.0.0/24",
            CONF_MCP_BEARER_TOKEN: "old-token-123456",
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        reload_tool_packages=AsyncMock(side_effect=RuntimeError("reload failed"))
    )
    server.broadcast_notification = AsyncMock()
    ws = Mock()
    ws.close = AsyncMock()
    server._websocket_clients = {ws: "127.0.0.1"}

    hass.config_entries.async_update_entry(
        system_entry,
        data={
            **system_entry.data,
            CONF_ALLOWED_IPS: "192.168.1.25",
            CONF_MCP_BEARER_TOKEN: "new-token-123456",
        },
    )

    with pytest.raises(RuntimeError, match="reload failed"):
        await server.async_apply_shared_settings()

    assert server._mcp_bearer_token == "old-token-123456"
    assert "10.0.0.0/24" in server.allowed_ips
    assert "192.168.1.25" not in server.allowed_ips
    ws.close.assert_not_awaited()
    server.broadcast_notification.assert_not_awaited()


@pytest.mark.asyncio
async def test_server_closes_live_clients_when_bearer_token_changes(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Token rotation should force long-lived MCP clients to reconnect."""
    system_entry = system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "old-token-123456"})
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        reload_tool_packages=AsyncMock(
            return_value={
                "external_custom_tools_enabled": False,
                "external_packages": [],
                "built_in_packages": [],
            }
        )
    )
    server.broadcast_notification = AsyncMock()
    ws = Mock()
    ws.close = AsyncMock()
    server._websocket_clients = {ws: "127.0.0.1"}
    sse = Mock()
    sse.write_eof = AsyncMock()
    server.sse_clients = [sse]
    server._sse_client_ips = {sse: "127.0.0.1"}
    progress = asyncio.Queue()
    server.progress_queues = {progress}
    server._progress_queue_ips = {progress: "127.0.0.1"}

    hass.config_entries.async_update_entry(
        system_entry,
        data={**system_entry.data, CONF_MCP_BEARER_TOKEN: "new-token-123456"},
    )

    result = await server.async_apply_shared_settings()

    assert result["auth_required"] is True
    ws.close.assert_awaited_once_with(
        code=WSCloseCode.POLICY_VIOLATION,
        message=b"Authentication settings changed",
    )
    assert ws not in server._websocket_clients
    sse.write_eof.assert_awaited_once()
    assert sse not in server.sse_clients
    assert progress not in server.progress_queues
    assert progress.get_nowait() is None


@pytest.mark.asyncio
async def test_detail_tools_skip_non_json_serializable_values(
    hass,
    profile_entry_factory,
    system_entry_factory,
) -> None:
    """Detail tools should return usable JSON even with custom attribute objects."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    unserializable = object()
    invalid_key = object()
    server.discovery = SimpleNamespace(
        get_entity_details=AsyncMock(
            return_value={
                "sensor.custom": {
                    "state": "on",
                    "raw_object": unserializable,
                    "nested": {"keep": 1, "drop": unserializable},
                    "bad_float": float("nan"),
                    "items": ["ok", unserializable, float("inf")],
                    math.inf: "drop non-finite float key",
                    invalid_key: "drop invalid key",
                }
            }
        ),
        get_device_details=AsyncMock(
            return_value={
                "device-id": {
                    "name": "Device",
                    "identifiers": {"ok", unserializable},
                }
            }
        ),
    )

    entity_result = await server.tool_get_entity_details(
        {"entity_ids": ["sensor.custom"]}
    )
    device_result = await server.tool_get_device_details(
        {"device_ids": ["device-id"]}
    )

    entity_payload = json.loads(entity_result["content"][0]["text"])
    device_payload = json.loads(device_result["content"][0]["text"])
    entity_details = entity_payload["sensor.custom"]

    assert entity_details["state"] == "on"
    assert entity_details["nested"] == {"keep": 1}
    assert entity_details["items"] == ["ok"]
    assert "bad_float" not in entity_details
    assert "Infinity" not in entity_result["content"][0]["text"]
    assert "NaN" not in entity_result["content"][0]["text"]
    assert "raw_object" not in entity_details
    assert device_payload["device-id"]["identifiers"] == ["ok"]


@pytest.mark.asyncio
async def test_entity_details_use_home_assistant_local_time(
    hass,
    profile_entry_factory,
    system_entry_factory,
) -> None:
    """Entity timestamps should be explicit and localized for the model."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    original_time_zone = hass.config.time_zone
    first_update = datetime(2026, 8, 31, 6, 15, tzinfo=timezone.utc)
    second_update = datetime(2026, 8, 31, 6, 45, tzinfo=timezone.utc)

    try:
        await hass.config.async_set_time_zone("Asia/Shanghai")
        hass.states.async_set(
            "sensor.office_temperature",
            "23",
            {"recorded_at": first_update},
            timestamp=first_update.timestamp(),
        )
        hass.states.async_set(
            "sensor.office_temperature",
            "23",
            {"recorded_at": second_update},
            timestamp=second_update.timestamp(),
        )

        with patch(
            "custom_components.mcp_assist.discovery.async_should_expose",
            return_value=True,
        ):
            result = await server.tool_get_entity_details(
                {"entity_ids": ["sensor.office_temperature"]}
            )
    finally:
        await hass.config.async_set_time_zone(original_time_zone)

    payload = json.loads(result["content"][0]["text"])
    details = payload["sensor.office_temperature"]

    assert payload["_metadata"] == {
        "home_assistant_time_zone": "Asia/Shanghai",
        "timestamp_format": "ISO 8601 (Asia/Shanghai)",
        "note": (
            "last_changed, last_updated, and datetime-valued attributes "
            "are in Home Assistant local time."
        ),
    }
    assert details["last_changed"] == "2026-08-31T14:15:00+08:00"
    assert details["last_updated"] == "2026-08-31T14:45:00+08:00"
    assert details["attributes"]["recorded_at"] == "2026-08-31T14:45:00+08:00"


@pytest.mark.asyncio
async def test_server_registers_health_route(hass, profile_entry_factory, system_entry_factory):
    system_entry_factory()
    server = MCPServer(hass, 0, profile_entry_factory())

    with patch.object(mcp_server_module.web, "TCPSite", return_value=AsyncMock()) as site:
        await server.start()
        try:
            site.assert_called_once_with(server.runner, "0.0.0.0", server.port)
            site.return_value.start.assert_awaited_once()
            request = make_mocked_request("GET", "/health").clone(remote="127.0.0.1")
            route = await server.app.router.resolve(request)
            response = await route.handler(request)
            assert response.status == 200
            payload = json.loads(response.text)
            assert payload["status"] == "healthy"
            assert payload["server"] == "ha-entity-discovery"
            assert payload["tools_available"] > 0
        finally:
            await server.stop()


@pytest.mark.asyncio
async def test_server_start_serves_health_endpoint(
    hass, profile_entry_factory, system_entry_factory, socket_enabled
) -> None:
    """Starting the MCP server should expose a working health endpoint."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        with socket.socket() as probe:
            try:
                probe.bind(("0.0.0.0", 0))
            except PermissionError:
                pytest.skip("This runner prohibits binding a TCP listener")
    system_entry_factory()
    server = MCPServer(hass, 0, profile_entry_factory())

    await server.start()
    try:
        assert server.site is not None
        sockets = server.site._server.sockets  # type: ignore[attr-defined]
        assert sockets
        bound_port = sockets[0].getsockname()[1]

        async with ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{bound_port}/health") as response:
                assert response.status == 200
                payload = await response.json()

        assert payload["status"] == "healthy"
        assert payload["server"] == "ha-entity-discovery"
        assert payload["tools_available"] > 0
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_health_endpoint_rejects_unauthorized_ip(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Health diagnostics should use the same IP whitelist as other handlers."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    response = await server.handle_health(SimpleNamespace(remote="192.168.1.50"))

    assert response.status == 403
    assert response.text == "Forbidden: IP not authorized"


@pytest.mark.asyncio
async def test_prompt_overhead_endpoint_rejects_unauthorized_ip(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Prompt overhead diagnostics should use the same IP whitelist."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    response = await server.handle_prompt_overhead_diagnostics(
        SimpleNamespace(remote="192.168.1.50", query={})
    )

    assert response.status == 403
    assert response.text == "Forbidden: IP not authorized"


@pytest.mark.asyncio
async def test_prompt_overhead_endpoint_requires_bearer_token_when_configured(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Prompt overhead diagnostics should use shared bearer-token auth."""
    system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "test-token-123456"})
    server = MCPServer(hass, 8099, profile_entry_factory())
    server._get_tools_list = AsyncMock(return_value=[])

    missing_token = await server.handle_prompt_overhead_diagnostics(
        SimpleNamespace(remote="127.0.0.1", headers={}, query={})
    )
    assert missing_token.status == 401
    assert (
        missing_token.headers["WWW-Authenticate"]
        == 'Bearer realm="ha-mcp-assist"'
    )

    authenticated = await server.handle_prompt_overhead_diagnostics(
        SimpleNamespace(
            remote="127.0.0.1",
            headers={"Authorization": "Bearer test-token-123456"},
            query={},
        )
    )
    payload = json.loads(authenticated.text)

    assert authenticated.status == 200
    assert payload["status"] == "ok"


@pytest.mark.asyncio
async def test_external_tool_diagnostics_prefers_external_loader_payload(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """External diagnostics should expose the external-focused loaded tool shape."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_package_diagnostics=lambda: {
            "built_in_packages": [{"id": "calculator"}],
            "external_packages": [{"id": "sample_package"}],
        },
        get_external_diagnostics=lambda: {
            "enabled": True,
            "loaded_tools": [{"id": "sample_package"}],
            "load_errors": [],
        },
    )

    response = await server.handle_external_tool_diagnostics(
        SimpleNamespace(remote="127.0.0.1", headers={}, query={})
    )
    payload = json.loads(response.text)

    assert response.status == 200
    assert payload == {
        "enabled": True,
        "loaded_tools": [{"id": "sample_package"}],
        "load_errors": [],
    }


def test_adaptive_query_projection_prioritizes_exact_names_with_limit(
    hass, profile_entry_factory
) -> None:
    """Diagnostics mirror initial preload ranking for exact names and caps results."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    multiply_tool = {
        "name": "multiply",
        "llmDescription": "Multiply two numbers.",
        "routingHints": {"keywords": ["multiplication", "product"]},
    }
    calculate_tool = {
        "name": "calculate_expression",
        "llmDescription": "Calculate arithmetic expressions and products.",
        "routingHints": {
            "keywords": ["calculate", "times", "multiply", "arithmetic", "product"]
        },
    }
    numeric_tool = {
        "name": "numeric_summary",
        "llmDescription": "Summarize numeric calculations and results.",
        "routingHints": {"keywords": ["calculate", "number", "result"]},
    }
    query = (
        "Use multiply to calculate 247 times 83. Reply with the number only. "
        "Do not change any state."
    )
    multiply_preloads = server._select_adaptive_query_preloads(
        [calculate_tool, multiply_tool, numeric_tool],
        query=query,
        preload_limit=2,
    )

    assert multiply_preloads[0]["name"] == "multiply"
    assert len(multiply_preloads) == 2
    assert isinstance(multiply_preloads[0]["score"], int)

    named_preloads = server._select_adaptive_query_preloads(
        [
            {
                "name": "sample_maintenance_status",
                "llmDescription": "Handle a generic maintenance request.",
            },
            calculate_tool,
            numeric_tool,
        ],
        query=(
            "Call sample_maintenance_status with only category assist_readiness. "
            "Do not change any state."
        ),
        preload_limit=2,
    )

    assert named_preloads[0]["name"] == "sample_maintenance_status"
    assert len(named_preloads) <= 2


@pytest.mark.asyncio
async def test_prompt_overhead_diagnostics_reports_metadata_only(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Prompt overhead diagnostics should summarize size without raw schemas."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    tools = [
        {
            "name": "sample_status",
            "description": "private-schema-marker external status tool",
            "llmDescription": "Get sample status.",
            "inputSchema": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "properties": {
                    "value": {
                        "type": "string",
                        "description": "private-schema-marker should not leak",
                    }
                },
            },
        },
        {
            "name": "run_script",
            "description": "Run a script.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]

    async def fake_handle_tools_list() -> dict[str, Any]:
        return {"tools": tools}

    def get_tool_source_info(tool_name: str) -> dict[str, str] | None:
        if tool_name != "sample_status":
            return None
        return {
            "source": "external_custom",
            "package_id": "sample_package",
            "package_name": "Sample Package",
        }

    server.handle_tools_list = fake_handle_tools_list
    server.tools = SimpleNamespace(get_tool_source_info=get_tool_source_info)

    response = await server.handle_prompt_overhead_diagnostics(
        SimpleNamespace(
            remote="127.0.0.1",
            query={"top": "5", "query": "sample status"},
        )
    )
    payload = json.loads(response.text)

    assert response.status == 200
    assert payload["status"] == "ok"
    assert payload["standard_context"]["tool_count"] == 2
    assert payload["standard_context"]["compact_llm_tool_schema_bytes"] > 0
    assert payload["standard_context"]["approx_llm_tool_schema_tokens"] > 0
    assert payload["adaptive_context"]["tool_count"] == 3
    assert payload["adaptive_context"]["compact_llm_tool_schema_fingerprint"]
    assert payload["adaptive_context"]["compact_llm_tool_schema_bytes"] > 0
    assert any(
        group["source"] == "adaptive_meta"
        for group in payload["adaptive_context"]["top_tool_groups_by_schema_bytes"]
    )
    preloaded_tools = payload["adaptive_query_projection"]["preloaded_tools"]
    assert preloaded_tools[0]["name"] == "sample_status"
    assert preloaded_tools[0]["score"] >= 18
    assert payload["adaptive_query_projection"]["context"]["tool_count"] == 4
    assert payload["light_context"]["tool_count"] == 1
    assert payload["light_context"]["top_tools_by_schema_bytes"][0]["name"] == "run_script"
    assert payload["standard_context"]["top_tool_groups_by_schema_bytes"][0][
        "package_id"
    ] in {"sample_package", "core"}
    assert "private-schema-marker" not in response.text
    assert "inputSchema" not in response.text


def test_tool_enablement_follows_shared_settings(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Optional tool families should respect their shared enable/disable toggles."""
    system_entry_factory(
        data={
            CONF_ENABLE_DEVICE_TOOLS: False,
            CONF_ENABLE_ASSIST_BRIDGE: False,
            CONF_ENABLE_LLM_API_BRIDGE: False,
            CONF_ENABLE_RESPONSE_SERVICE_TOOLS: False,
            CONF_ENABLE_WEATHER_FORECAST_TOOL: False,
            CONF_ENABLE_RECORDER_TOOLS: False,
            CONF_ENABLE_MEMORY_TOOLS: False,
            CONF_ENABLE_CALCULATOR_TOOLS: False,
            CONF_ENABLE_UNIT_CONVERSION_TOOLS: False,
            CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: False,
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())

    assert server._is_tool_enabled("discover_entities") is True
    assert server._is_tool_enabled("discover_devices") is False
    assert server._is_tool_enabled("list_assist_tools") is False
    assert server._is_tool_enabled("list_llm_apis") is False
    assert server._is_tool_enabled("get_calendar_events") is False
    assert server._is_tool_enabled("call_service_with_response") is False
    assert server._is_tool_enabled("get_weather_forecast") is False
    assert server._is_tool_enabled("analyze_entity_history") is False
    assert server._is_tool_enabled("list_memory_categories") is False
    assert server._is_tool_enabled("remember_memory") is False
    assert server._is_tool_enabled("add") is False
    assert server._is_tool_enabled("convert_unit") is False
    assert server._is_tool_enabled("play_music_assistant") is False
    assert server._is_tool_enabled("control_music_assistant_player") is False


def test_unit_conversion_can_stay_enabled_when_calculator_is_disabled(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Unit conversion should be independently gateable from calculator math tools."""
    system_entry_factory(
        data={
            CONF_ENABLE_CALCULATOR_TOOLS: False,
            CONF_ENABLE_UNIT_CONVERSION_TOOLS: True,
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())

    assert server._is_tool_enabled("add") is False
    assert server._is_tool_enabled("convert_unit") is True


def test_weather_forecast_tool_and_weather_services_can_be_disabled_independently(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Weather forecast capability should be hideable without disabling all response services."""
    system_entry_factory(
        data={
            CONF_ENABLE_RESPONSE_SERVICE_TOOLS: True,
            CONF_ENABLE_WEATHER_FORECAST_TOOL: False,
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())

    assert server._is_tool_enabled("call_service_with_response") is True
    assert server._is_tool_enabled("get_weather_forecast") is False
    assert "Weather forecast support is disabled" in (
        server._get_domain_capability_error("weather") or ""
    )


@pytest.mark.asyncio
async def test_handle_tools_list_filters_disabled_tool_families(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Disabled optional tools should not be advertised in the MCP tool list."""
    system_entry_factory(
        data={
            CONF_ENABLE_DEVICE_TOOLS: False,
            CONF_ENABLE_ASSIST_BRIDGE: False,
            CONF_ENABLE_LLM_API_BRIDGE: False,
            CONF_ENABLE_RESPONSE_SERVICE_TOOLS: False,
            CONF_ENABLE_WEATHER_FORECAST_TOOL: False,
            CONF_ENABLE_RECORDER_TOOLS: False,
            CONF_ENABLE_MEMORY_TOOLS: False,
            CONF_ENABLE_CALCULATOR_TOOLS: False,
            CONF_ENABLE_UNIT_CONVERSION_TOOLS: False,
            CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: False,
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_tool_definitions=lambda: [
            {"name": "add", "description": "calc", "inputSchema": {}},
            {"name": "convert_unit", "description": "convert", "inputSchema": {}},
        ],
        is_custom_tool=lambda tool_name: tool_name in {"add", "convert_unit"},
    )

    result = await server.handle_tools_list()
    tool_names = {tool["name"] for tool in result["tools"]}

    assert "discover_entities" in tool_names
    assert "discover_devices" not in tool_names
    assert "list_assist_tools" not in tool_names
    assert "list_llm_apis" not in tool_names
    assert "get_calendar_events" not in tool_names
    assert "call_service_with_response" not in tool_names
    assert "get_weather_forecast" not in tool_names
    assert "get_entity_history" not in tool_names
    assert "list_memory_categories" not in tool_names
    assert "remember_memory" not in tool_names
    assert "play_music_assistant" not in tool_names
    assert "add" not in tool_names
    assert "convert_unit" not in tool_names


@pytest.mark.asyncio
async def test_handle_tools_list_adds_explicit_effect_annotations(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The MCP schema should expose effect hints and default unknown tools to high risk."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_tool_definitions=lambda: [
            {
                "name": "sample_read_status",
                "description": "Read sample status",
                "inputSchema": {"type": "object", "properties": {}},
                "annotations": {"readOnlyHint": True},
            },
            {
                "name": "sample_command",
                "description": "Change sample state",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "sample_non_destructive_write",
                "description": "Change non-sensitive sample state",
                "inputSchema": {"type": "object", "properties": {}},
                "annotations": {
                    "readOnlyHint": False,
                    "destructiveHint": False,
                },
            },
        ]
    )

    result = await server.handle_tools_list()
    tool_map = {tool["name"]: tool for tool in result["tools"]}

    assert tool_map["discover_entities"]["annotations"] == {
        "readOnlyHint": True,
        "destructiveHint": False,
    }
    assert tool_map["perform_action"]["annotations"] == {
        "readOnlyHint": False,
        "destructiveHint": True,
    }
    assert tool_map["sample_read_status"]["annotations"] == {
        "readOnlyHint": True,
        "destructiveHint": False,
    }
    assert tool_map["sample_command"]["annotations"] == {
        "readOnlyHint": False,
        "destructiveHint": True,
    }
    assert tool_map["sample_non_destructive_write"]["annotations"] == {
        "readOnlyHint": False,
        "destructiveHint": False,
    }


@pytest.mark.asyncio
async def test_handle_tools_list_includes_music_assistant_package_tools(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Built-in packaged Music Assistant tools should surface through the custom tool loader."""
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: True})
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_tool_definitions=lambda: [
            {
                "name": "play_music_assistant",
                "description": "play",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "get_music_assistant_queue",
                "description": "queue",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "control_music_assistant_player",
                "description": "control",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ],
        is_custom_tool=lambda tool_name: tool_name
        in {
            "play_music_assistant",
            "get_music_assistant_queue",
            "control_music_assistant_player",
        },
    )

    result = await server.handle_tools_list()
    tool_names = {tool["name"] for tool in result["tools"]}

    assert "play_music_assistant" in tool_names
    assert "get_music_assistant_queue" in tool_names
    assert "control_music_assistant_player" in tool_names


@pytest.mark.asyncio
async def test_handle_tool_call_routes_music_assistant_to_custom_tool_loader(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Music Assistant calls should be dispatched through the packaged custom tool loader."""
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: True})
    server = MCPServer(hass, 8099, profile_entry_factory())
    calls = []

    async def handle_tool_call(tool_name, arguments, *, context=None):
        calls.append((tool_name, arguments, context))
        return {"content": [{"type": "text", "text": "called package"}]}

    server.tools = SimpleNamespace(
        is_custom_tool=lambda tool_name: tool_name == "play_music_assistant",
        handle_tool_call=handle_tool_call,
    )

    result = await server.handle_tool_call(
        {
            "name": "play_music_assistant",
            "arguments": {"media_type": "track", "media_id": "song"},
            "context": {"profile_entry_id": "profile-1"},
        }
    )

    assert result["content"][0]["text"] == "called package"
    assert calls == [
        (
            "play_music_assistant",
            {"media_type": "track", "media_id": "song"},
            {"profile_entry_id": "profile-1"},
        )
    ]


@pytest.mark.asyncio
async def test_handle_tool_call_routes_domain_packages_to_custom_tool_loader(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Domain package tool calls should be dispatched through the custom tool loader."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    calls = []

    async def handle_tool_call(tool_name, arguments, *, context=None):
        calls.append((tool_name, arguments, context))
        return {"content": [{"type": "text", "text": f"called {tool_name}"}]}

    server.tools = SimpleNamespace(
        is_custom_tool=lambda tool_name: tool_name
        in {"get_calendar_events", "get_entity_history"},
        handle_tool_call=handle_tool_call,
    )

    calendar_result = await server.handle_tool_call(
        {
            "name": "get_calendar_events",
            "arguments": {"query": "Mariners"},
            "context": {"profile_entry_id": "profile-1"},
        }
    )
    history_result = await server.handle_tool_call(
        {
            "name": "get_entity_history",
            "arguments": {"entity_id": "binary_sensor.front_door"},
        }
    )

    assert calendar_result["content"][0]["text"] == "called get_calendar_events"
    assert history_result["content"][0]["text"] == "called get_entity_history"
    assert calls == [
        (
            "get_calendar_events",
            {"query": "Mariners"},
            {"profile_entry_id": "profile-1"},
        ),
        (
            "get_entity_history",
            {"entity_id": "binary_sensor.front_door"},
            {},
        ),
    ]


@pytest.mark.asyncio
async def test_handle_tool_call_logs_metadata_without_arguments_or_results(
    hass, profile_entry_factory, system_entry_factory, caplog
) -> None:
    """Tool dispatch logs should describe argument shape without raw values."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    async def handle_tool_call(tool_name, arguments, *, context=None):
        return {"content": [{"type": "text", "text": "tool-result-secret"}]}

    server.tools = SimpleNamespace(
        is_custom_tool=lambda tool_name: tool_name == "private_tool_status",
        handle_tool_call=handle_tool_call,
    )

    with caplog.at_level(logging.DEBUG, logger=mcp_server_module._LOGGER.name):
        result = await server.handle_tool_call(
            {
                "name": "private_tool_status",
                "arguments": {"entity_id": "light.private", "password": "super-secret"},
                "context": {"profile_entry_id": "profile-private"},
            }
        )

    assert result["content"][0]["text"] == "tool-result-secret"
    assert "private_tool_status" in caplog.text
    assert "argument_count=2" in caplog.text
    assert "context_count=1" in caplog.text
    assert "argument_bytes=" in caplog.text
    assert "entity_id" not in caplog.text
    assert "password" not in caplog.text
    assert "profile_entry_id" not in caplog.text
    assert "light.private" not in caplog.text
    assert "super-secret" not in caplog.text
    assert "profile-private" not in caplog.text
    assert "tool-result-secret" not in caplog.text


@pytest.mark.asyncio
async def test_handle_tools_list_can_keep_unit_conversion_when_calculator_math_is_disabled(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Package-based built-ins should still honor the separate global math/unit toggles."""
    system_entry_factory(
        data={
            CONF_ENABLE_CALCULATOR_TOOLS: False,
            CONF_ENABLE_UNIT_CONVERSION_TOOLS: True,
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_tool_definitions=lambda: [
            {"name": "add", "description": "calc", "inputSchema": {}},
            {"name": "convert_unit", "description": "convert", "inputSchema": {}},
        ],
        is_custom_tool=lambda tool_name: tool_name in {"add", "convert_unit"},
    )

    result = await server.handle_tools_list()
    tool_names = {tool["name"] for tool in result["tools"]}

    assert "add" not in tool_names
    assert "convert_unit" in tool_names


@pytest.mark.asyncio
async def test_handle_tools_list_hides_web_search_tools_when_shared_toggle_is_off(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The shared web-search toggle should still hide search and read_url together."""
    system_entry_factory(
        data={
            CONF_ENABLE_WEB_SEARCH: False,
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_tool_definitions=lambda: [
            {"name": "search", "description": "search", "inputSchema": {}},
            {"name": "read_url", "description": "read", "inputSchema": {}},
        ],
        is_custom_tool=lambda tool_name: tool_name in {"search", "read_url"},
    )

    result = await server.handle_tools_list()
    tool_names = {tool["name"] for tool in result["tools"]}

    assert "search" not in tool_names
    assert "read_url" not in tool_names


def test_package_based_search_and_read_url_can_be_toggled_independently(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Shared built-in package toggles should not force search and read_url together."""
    system_entry_factory(
        data={
            "enable_search_tool": True,
            "enable_read_url_tool": False,
            CONF_ENABLE_WEB_SEARCH: False,
            "search_provider": "brave",
        }
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = SimpleNamespace(
        get_builtin_toggle_spec=lambda name: _builtin_spec(name),
        get_builtin_toggle_specs=lambda: BUILTIN_SPECS,
    )

    assert server._is_tool_enabled("search") is True
    assert server._is_tool_enabled("read_url") is False


@pytest.mark.asyncio
async def test_default_tool_list_stays_streamlined(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Compatibility aliases and optional bridge tools should stay out of the default list."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = _domain_package_tool_stub()

    result = await server.handle_tools_list()
    tool_names = {tool["name"] for tool in result["tools"]}

    assert "get_entity_history" in tool_names
    assert "get_calendar_events" in tool_names
    assert "list_memory_categories" not in tool_names
    assert "remember_memory" not in tool_names
    assert "get_last_entity_event" not in tool_names
    assert "list_assist_tools" not in tool_names
    assert "list_llm_apis" not in tool_names

    get_index_tool = next(
        tool for tool in result["tools"] if tool["name"] == "get_index"
    )
    assert "start of a conversation" not in get_index_tool["description"]
    assert "do not call by default" in get_index_tool["description"]


@pytest.mark.asyncio
async def test_llm_api_bridge_lists_allowlisted_registered_apis(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The optional LLM API bridge should list registered non-Assist APIs."""
    unregister = llm.async_register_api(
        hass,
        _FakeLLMAPI(hass=hass, id="llm_intents", name="LLM Intents"),
    )
    try:
        system_entry_factory(
            data={
                CONF_ENABLE_LLM_API_BRIDGE: True,
                CONF_LLM_API_ALLOWLIST: "llm_intents\nmissing_api",
            }
        )
        server = MCPServer(hass, 8099, profile_entry_factory())
        server.tools = _llm_api_bridge_tool_stub()
        bridge_tool = LLMApiBridgeTool(hass)

        tools_result = await server.handle_tools_list()
        tool_names = {tool["name"] for tool in tools_result["tools"]}
        list_result = await bridge_tool.handle_call("list_llm_apis", {})
        payload = _json_payload_from_text_result(list_result)

        assert {
            "list_llm_apis",
            "list_llm_api_tools",
            "call_llm_api_tool",
            "get_llm_api_prompt",
        } <= tool_names
        assert payload["enabled"] is True
        assert payload["allowed_api_ids"] == ["llm_intents", "missing_api"]
        assert payload["missing_allowed_api_ids"] == ["missing_api"]
        assert payload["apis"] == [
            {"id": "llm_intents", "name": "LLM Intents", "allowed": True, "requires_admin": False}
        ]
    finally:
        unregister()


@pytest.mark.asyncio
async def test_llm_api_bridge_can_inspect_call_and_read_prompt(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Allowlisted third-party LLM API tools should be inspectable and callable."""
    unregister = llm.async_register_api(
        hass,
        _FakeLLMAPI(hass=hass, id="llm_intents", name="LLM Intents"),
    )
    try:
        system_entry_factory(
            data={
                CONF_ENABLE_LLM_API_BRIDGE: True,
                CONF_LLM_API_ALLOWLIST: "llm_intents",
            }
        )
        bridge_tool = LLMApiBridgeTool(hass)

        tools_result = await bridge_tool.handle_call(
            "list_llm_api_tools", {"api_id": "llm_intents"}
        )
        tools_payload = _json_payload_from_text_result(tools_result)
        call_result = await bridge_tool.handle_call(
            "call_llm_api_tool",
            {
                "api_id": "llm_intents",
                "tool_name": "EchoIntent",
                "arguments": {"value": "hello"},
            },
        )
        prompt_result = await bridge_tool.handle_call(
            "get_llm_api_prompt", {"api_id": "llm_intents"}
        )

        assert tools_payload["api_id"] == "llm_intents"
        assert tools_payload["tools"][0]["name"] == "EchoIntent"
        assert tools_payload["tools"][0]["input_schema"]["required"] == ["value"]
        assert '"echo": "hello"' in call_result["content"][0]["text"]
        assert '"external": true' in call_result["content"][0]["text"]
        assert '"platform": "mcp_assist"' in call_result["content"][0]["text"]
        assert "Use EchoIntent for fake LLM intent testing." in (
            prompt_result["content"][0]["text"]
        )
    finally:
        unregister()


def test_normalize_llm_tool_result_supports_toolresult_and_legacy_dict() -> None:
    """Normalize the new HA result while retaining legacy JSON-object results."""
    data = {"items": [{"name": "Example"}]}

    assert normalize_llm_tool_result(data) == (data, False)
    if hasattr(llm, "ToolResult"):
        assert normalize_llm_tool_result(llm.ToolResult(data=data, error=True)) == (
            data,
            True,
        )


def test_iter_registry_items_supports_mapping_and_collection() -> None:
    """Registry iteration avoids deprecated mapping calls on new collections."""
    entry = object()

    class Collection:
        def __iter__(self):
            return iter([entry])

        def values(self):
            raise AssertionError("collection API must be iterated directly")

    assert list(iter_registry_items({"entry": entry})) == [entry]
    assert list(iter_registry_items(Collection())) == [entry]


@pytest.mark.asyncio
async def test_llm_api_bridge_preserves_toolresult_data_and_error(
    hass, profile_entry_factory
) -> None:
    """Native ToolResult data and errors survive both MCP bridge paths."""
    if not hasattr(llm, "ToolResult"):
        pytest.skip("Home Assistant has not added llm.ToolResult yet")

    server = MCPServer(hass, 8099, profile_entry_factory())
    api = _FakeLLMAPI(hass=hass, id="llm_intents", name="LLM Intents")
    api_instance = await api.async_get_api_instance(
        server._create_assist_llm_context()
    )
    api_instance.async_call_tool = AsyncMock(
        return_value=llm.ToolResult(data={"items": ["kept"]}, error=True)
    )
    data, is_error = await server._call_llm_api_tool(
        api_instance, "EchoIntent", {"value": "hello"}
    )

    assert data == {"items": ["kept"]}
    assert is_error is True

    bridge = LLMApiBridgeTool(hass)
    bridge._get_llm_api_bridge_api_instance = AsyncMock(return_value=api_instance)
    bridge_result = await bridge.tool_call_llm_api_tool(
        {"api_id": "llm_intents", "tool_name": "EchoIntent", "arguments": {}}
    )
    assert bridge_result["isError"] is True
    assert "✅ Called" not in bridge_result["content"][0]["text"]
    assert '"items": [\n    "kept"\n  ]' in bridge_result["content"][0]["text"]

    assist_api = _FakeLLMAPI(hass=hass, id="assist", name="Home Assistant")
    assist_instance = await assist_api.async_get_api_instance(api_instance.llm_context)
    assist_instance.async_call_tool = AsyncMock(
        return_value=llm.ToolResult(data={"items": ["kept"]}, error=True)
    )
    server._get_assist_api_instance = AsyncMock(return_value=assist_instance)
    assist_result = await server.tool_call_assist_tool(
        {"tool_name": "EchoIntent", "arguments": {}}
    )
    assert assist_result["isError"] is True
    assert "✅ Called" not in assist_result["content"][0]["text"]
    assert '"items": [\n    "kept"\n  ]' in assist_result["content"][0]["text"]


@pytest.mark.asyncio
async def test_llm_api_bridge_rejects_unallowlisted_and_assist_api(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The bridge should fail closed for untrusted API ids and the built-in Assist API."""
    system_entry_factory(
        data={
            CONF_ENABLE_LLM_API_BRIDGE: True,
            CONF_LLM_API_ALLOWLIST: "llm_intents",
        }
    )
    bridge_tool = LLMApiBridgeTool(hass)

    with pytest.raises(HomeAssistantError, match="not allowlisted"):
        await bridge_tool.handle_call("list_llm_api_tools", {"api_id": "other_api"})

    with pytest.raises(HomeAssistantError, match="Assist API"):
        await bridge_tool.handle_call(
            "list_llm_api_tools", {"api_id": llm.LLM_API_ASSIST}
        )


@pytest.mark.asyncio
async def test_handle_tools_list_uses_cache_for_stable_signature(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Repeated tools/list requests should reuse the cached tool surface when settings are unchanged."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    custom_tools = SimpleNamespace(
        tools={},
        get_cache_signature=lambda: ("stable",),
        get_tool_definitions=lambda: [
            {"name": "search", "description": "search", "inputSchema": {"type": "object", "properties": {}}},
        ],
    )
    server.tools = custom_tools

    result_one = await server.handle_tools_list()
    custom_tools.get_tool_definitions = lambda: (_ for _ in ()).throw(
        AssertionError("tools/list should have been served from cache")
    )
    result_two = await server.handle_tools_list()

    assert result_one == result_two


@pytest.mark.asyncio
async def test_handle_tools_list_invalidates_cache_when_custom_tool_surface_changes(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """A changed external custom-tool surface should invalidate the cached tools/list response."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    state = {
        "signature": ("v1",),
        "definitions": [
            {
                "name": "sample_tool_status",
                "description": "sample status",
                "inputSchema": {"type": "object", "properties": {}},
            }
        ],
    }
    server.tools = SimpleNamespace(
        tools={},
        get_cache_signature=lambda: state["signature"],
        get_tool_definitions=lambda: state["definitions"],
    )

    first = await server.handle_tools_list()

    state["signature"] = ("v2",)
    state["definitions"] = [
        {
            "name": "sample_tool_history",
            "description": "sample history",
            "inputSchema": {"type": "object", "properties": {}},
        }
    ]

    second = await server.handle_tools_list()

    first_names = {tool["name"] for tool in first["tools"]}
    second_names = {tool["name"] for tool in second["tools"]}

    assert "sample_tool_status" in first_names
    assert "sample_tool_history" not in first_names
    assert "sample_tool_history" in second_names
    assert "sample_tool_status" not in second_names


@pytest.mark.asyncio
async def test_handle_tool_call_rejects_disabled_tools(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Disabled tools should fail closed with a tool error, not a raised exception."""
    system_entry_factory(data={CONF_ENABLE_DEVICE_TOOLS: False})
    server = MCPServer(hass, 8099, profile_entry_factory())

    result = await server.handle_tool_call(
        {"name": "discover_devices", "arguments": {}}
    )

    assert result["isError"] is True
    assert "disabled" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_unknown_tool_call_returns_tool_error_without_server_exception(
    hass, profile_entry_factory, system_entry_factory, caplog
) -> None:
    """Unknown tool names should not be logged as JSON-RPC internal errors."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    with caplog.at_level(logging.ERROR, logger=mcp_server_module._LOGGER.name):
        response = await server.process_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {"name": "list_available_tools", "arguments": {}},
            }
        )

    assert response["id"] == 42
    assert "error" not in response
    assert response["result"]["isError"] is True
    assert "adaptive agent meta tool" in response["result"]["content"][0]["text"]
    assert "Error in MCP method tools/call" not in caplog.text


@pytest.mark.asyncio
async def test_memory_tools_store_recall_and_forget(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Memory tools should store, search, and delete persisted memories."""
    system_entry_factory(data={CONF_ENABLE_MEMORY_TOOLS: True})
    memory_tool = MemoryTool(hass)
    await memory_tool.initialize()
    try:
        remembered = await memory_tool.handle_call(
            "remember_memory",
            {"memory": "Front door code is changing next week", "category": "household"},
        )
        recalled = await memory_tool.handle_call(
            "recall_memories", {"query": "front door code"}
        )
        memory_id = recalled["memories"][0]["id"]
        forgotten = await memory_tool.handle_call(
            "forget_memory", {"memory_id": memory_id}
        )
        recalled_again = await memory_tool.handle_call(
            "recall_memories", {"query": "front door code"}
        )
    finally:
        await memory_tool.async_shutdown()

    assert "Stored memory" in remembered["content"][0]["text"]
    assert recalled["result_count"] == 1
    assert forgotten["deleted_count"] == 1
    assert recalled_again["result_count"] == 0


@pytest.mark.asyncio
async def test_list_memory_categories_reports_suggestions_and_counts(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Memory category discovery should report suggestions and active counts."""
    system_entry_factory(data={CONF_ENABLE_MEMORY_TOOLS: True})
    memory_tool = MemoryTool(hass)
    await memory_tool.initialize()
    try:
        await memory_tool.handle_call(
            "remember_memory",
            {"memory": "The den lamp is called the reading light", "category": "alias"},
        )
        await memory_tool.handle_call(
            "remember_memory",
            {
                "memory": "The office is usually 69 degrees overnight",
                "category": "normal",
            },
        )

        result = await memory_tool.handle_call("list_memory_categories", {})
    finally:
        await memory_tool.async_shutdown()
    category_counts = {item["category"]: item["count"] for item in result["categories"]}

    assert "Suggested memory categories" in result["content"][0]["text"]
    assert category_counts["device_alias"] == 1
    assert category_counts["baseline"] == 1
    assert result["total_count"] == 2


@pytest.mark.asyncio
async def test_tool_discover_entities_reports_paging_metadata(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Entity discovery responses should tell callers when more results are available."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.discovery.discover_entities_page = AsyncMock(
        return_value={
            "items": [
                {
                    "entity_id": "light.kitchen",
                    "name": "Kitchen Light",
                    "state": "on",
                    "area": "Kitchen",
                },
                {
                    "entity_id": "light.pantry",
                    "name": "Pantry Light",
                    "state": "on",
                    "area": "Kitchen",
                },
            ],
            "total_found": 5,
            "returned_count": 2,
            "remaining_count": 3,
            "offset": 0,
            "limit": 2,
            "has_more": True,
            "next_offset": 2,
        }
    )

    result = await server.tool_discover_entities({"domain": "light", "limit": 2})

    assert "Showing 1-2 of 5 entities; 3 more available (next_offset=2):" in (
        result["content"][0]["text"]
    )
    assert result["pagination"]["next_offset"] == 2
    assert len(result["entities"]) == 2


@pytest.mark.asyncio
async def test_tool_discover_devices_reports_paging_metadata(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Device discovery responses should include paging metadata too."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.discovery.discover_devices_page = AsyncMock(
        return_value={
            "items": [
                {
                    "device_id": "abc123",
                    "name": "Kitchen Speaker",
                    "entity_count": 3,
                    "domains": ["media_player"],
                    "entities_preview": [{"entity_id": "media_player.kitchen"}],
                }
            ],
            "total_found": 4,
            "returned_count": 1,
            "remaining_count": 3,
            "offset": 1,
            "limit": 1,
            "has_more": True,
            "next_offset": 2,
        }
    )

    result = await server.tool_discover_devices({"domain": "media_player", "limit": 1, "offset": 1})

    assert "Showing 2-2 of 4 devices; 2 more available (next_offset=2)" in (
        result["content"][0]["text"]
    )
    assert result["pagination"]["offset"] == 1
    assert result["pagination"]["next_offset"] == 2


def test_validate_service_blocks_music_assistant_when_disabled(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Generic service actions should also respect the Music Assistant toggle."""
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: False})
    server = MCPServer(hass, 8099, profile_entry_factory())

    with pytest.raises(ValueError, match="Music Assistant support is disabled"):
        server.validate_service("music_assistant", "play_media")


@pytest.mark.asyncio
async def test_list_domains_hides_disabled_music_assistant_domain(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Domain summaries should not advertise disabled optional domains."""
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: False})
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.discovery.list_domains = AsyncMock(
        return_value=[
            {"domain": "light", "count": 1},
            {"domain": "music_assistant", "count": 2},
        ]
    )

    result = await server.tool_list_domains()
    text = result["content"][0]["text"]

    assert "light: 1 entities" in text
    assert "music_assistant" not in text


def test_general_discovery_results_group_by_area_and_sort_names(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """General discovery output should be grouped by area and sorted predictably."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    text = server._format_general_discovery_results(
        [
            {
                "entity_id": "light.primary_bedroom_bedside_right",
                "name": "Primary Bedroom Bedside Lamp: Right",
                "state": "on",
                "area": "Primary Bedroom",
                "floor": "Downstairs",
            },
            {
                "entity_id": "light.office_desk_strip",
                "name": "Office Desk Light Strip",
                "state": "on",
                "area": "Office",
                "floor": "Downstairs",
            },
            {
                "entity_id": "light.primary_bedroom_bedside_left",
                "name": "Primary Bedroom Bedside Lamp: Left",
                "state": "on",
                "area": "Primary Bedroom",
                "floor": "Downstairs",
            },
            {
                "entity_id": "light.office_cans",
                "name": "Office Cans",
                "state": "on",
                "area": "Office",
                "floor": "Downstairs",
            },
            {
                "entity_id": "light.primary_bathroom_vanity",
                "name": "Primary Bathroom Vanity",
                "state": "on",
                "area": "Primary Bathroom",
                "floor": "Downstairs",
            },
        ]
    )

    assert "Found 5 entities across 3 groups:" in text
    assert text.index("Office (2):") < text.index("Primary Bathroom (1):")
    assert text.index("Primary Bathroom (1):") < text.index("Primary Bedroom (2):")
    assert text.index("Office Cans") < text.index("Office Desk Light Strip")
    assert text.index("Primary Bedroom Bedside Lamp: Left") < text.index(
        "Primary Bedroom Bedside Lamp: Right"
    )


def test_general_discovery_results_keep_no_area_bucket_last(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Ungrouped entities should appear after named rooms."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    text = server._format_general_discovery_results(
        [
            {
                "entity_id": "light.loft_lamp",
                "name": "Loft Lamp",
                "state": "on",
                "floor": "Upstairs",
            },
            {
                "entity_id": "light.kitchen_pendants",
                "name": "Kitchen Pendants",
                "state": "on",
                "area": "Kitchen",
                "floor": "Downstairs",
            },
        ]
    )

    assert text.index("Kitchen (Downstairs) (1):") < text.index(
        "No area (Upstairs) (1):"
    )


def test_prepare_response_service_data_uses_supported_weather_forecast_type(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Weather response calls should default to a supported forecast type."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "weather.home",
        "sunny",
        {
            "supported_features": int(
                WeatherEntityFeature.FORECAST_HOURLY
                | WeatherEntityFeature.FORECAST_TWICE_DAILY
            )
        },
    )

    prepared = server._prepare_response_service_data(
        "weather",
        "get_forecasts",
        {},
        resolved_target={"entity_id": ["weather.home"]},
    )

    assert prepared["type"] == "twice_daily"


def test_prepare_response_service_data_adjusts_unsupported_weather_forecast_type(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Weather response calls should correct unsupported forecast types."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "weather.home",
        "sunny",
        {
            "supported_features": int(
                WeatherEntityFeature.FORECAST_HOURLY
                | WeatherEntityFeature.FORECAST_TWICE_DAILY
            )
        },
    )

    prepared = server._prepare_response_service_data(
        "weather",
        "get_forecasts",
        {"type": "daily"},
        resolved_target={"entity_id": ["weather.home"]},
    )

    assert prepared["type"] == "twice_daily"


@pytest.mark.asyncio
async def test_call_service_with_response_uses_supported_weather_forecast_type(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Weather response-service calls should use the entity's supported type."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "weather.home",
        "sunny",
        {
            "supported_features": int(
                WeatherEntityFeature.FORECAST_HOURLY
                | WeatherEntityFeature.FORECAST_TWICE_DAILY
            )
        },
    )

    server._get_response_service_info = AsyncMock(
        return_value=(
            {
                "fields": {"type": {"required": True}},
                "target": {"entity": {"domain": "weather"}},
            },
            None,
        )
    )
    server.resolve_target = AsyncMock(return_value={"entity_id": ["weather.home"]})
    async_call_mock = AsyncMock(
        return_value={
            "weather.home": {
                "forecast": [
                    {
                        "datetime": "2026-04-13T08:00:00-07:00",
                        "condition": "sunny",
                        "temperature": 72,
                    }
                ]
            }
        }
    )
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)

    result = await server.tool_call_service_with_response(
        {
            "domain": "weather",
            "service": "get_forecasts",
            "target": {"entity_id": "weather.home"},
            "data": {},
        }
    )

    async_call_mock.assert_awaited_once()
    service_data = async_call_mock.await_args.kwargs["service_data"]
    assert service_data["type"] == "twice_daily"
    assert "Forecast type used: twice_daily." in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_get_weather_forecast_discovers_entity_and_summarizes_tomorrow(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Weather forecast helper should use an HA weather entity instead of acting source-less."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "weather.home",
        "sunny",
        {
            "friendly_name": "Weather",
            "supported_features": int(WeatherEntityFeature.FORECAST_TWICE_DAILY),
        },
    )
    server.discovery.discover_entities = AsyncMock(
        return_value=[
            {
                "entity_id": "weather.home",
                "name": "Weather",
                "forecast_service_supported": True,
            }
        ]
    )
    server.tool_call_service_with_response = AsyncMock(
        return_value={
            "content": [{"type": "text", "text": "ok"}],
            "response": {
                "weather.home": {
                    "forecast": [
                        {
                            "datetime": (
                                dt_util.now().replace(hour=9, minute=0, second=0, microsecond=0)
                                + timedelta(days=1)
                            ).isoformat(),
                            "condition": "sunny",
                            "temperature": 72,
                            "is_daytime": True,
                        },
                        {
                            "datetime": (
                                dt_util.now().replace(hour=21, minute=0, second=0, microsecond=0)
                                + timedelta(days=1)
                            ).isoformat(),
                            "condition": "cloudy",
                            "temperature": 61,
                            "is_daytime": False,
                        },
                    ]
                }
            },
        }
    )

    result = await server.tool_get_weather_forecast({"when": "tomorrow"})

    server.tool_call_service_with_response.assert_awaited_once()
    request_args = server.tool_call_service_with_response.await_args.args[0]
    assert request_args["domain"] == "weather"
    assert request_args["service"] == "get_forecasts"
    assert request_args["target"] == {"entity_id": ["weather.home"]}
    assert request_args["data"]["type"] == "twice_daily"
    assert "Tomorrow for Weather:" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_get_calendar_events_discovers_calendar_and_summarizes_next_event(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Calendar helper should discover a relevant calendar and summarize the next event."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "calendar.mariners_baseball",
        "off",
        {"friendly_name": "Mariners Baseball"},
    )
    server.discovery.discover_entities = AsyncMock(
        return_value=[
            {
                "entity_id": "calendar.mariners_baseball",
                "name": "Mariners Baseball",
            }
        ]
    )
    server.tool_call_service_with_response = AsyncMock(
        return_value={
            "content": [{"type": "text", "text": "ok"}],
            "response": {
                "calendar.mariners_baseball": {
                    "events": [
                        {
                            "summary": "Rangers at Mariners",
                            "start": "2026-04-14T18:40:00-07:00",
                            "end": "2026-04-14T21:40:00-07:00",
                            "location": "T-Mobile Park",
                        }
                    ]
                }
            },
        }
    )

    result = await server.tool_get_calendar_events({"query": "Mariners", "limit": 1})

    server.tool_call_service_with_response.assert_awaited_once()
    request_args = server.tool_call_service_with_response.await_args.args[0]
    assert request_args["domain"] == "calendar"
    assert request_args["service"] == "get_events"
    assert request_args["target"] == {"entity_id": ["calendar.mariners_baseball"]}
    assert "start_date_time" in request_args["data"]
    assert "end_date_time" in request_args["data"]
    assert "Next matching calendar event:" in result["content"][0]["text"]
    assert "Rangers at Mariners" in result["content"][0]["text"]
    assert result["structuredContent"]["selected_calendars"] == [
        {
            "entity_id": "calendar.mariners_baseball",
            "name": "Mariners Baseball",
        }
    ]


@pytest.mark.asyncio
async def test_get_calendar_events_falls_back_to_event_text_search(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """General query text should fall back to event-text matching across calendars."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "calendar.ash_jason",
        "off",
        {"friendly_name": "Ash & Jason"},
    )
    server.discovery.discover_entities = AsyncMock(
        side_effect=[
            [],
            [
                {
                    "entity_id": "calendar.ash_jason",
                    "name": "Ash & Jason",
                }
            ],
        ]
    )
    server.tool_call_service_with_response = AsyncMock(
        return_value={
            "content": [{"type": "text", "text": "ok"}],
            "response": {
                "calendar.ash_jason": {
                    "events": [
                        {
                            "summary": "Dentist cleaning",
                            "description": "Downtown appointment",
                            "start": "2026-04-18T09:00:00-07:00",
                            "end": "2026-04-18T10:00:00-07:00",
                        },
                        {
                            "summary": "Birthday party",
                            "start": "2026-04-19T14:00:00-07:00",
                            "end": "2026-04-19T16:00:00-07:00",
                        },
                    ]
                }
            },
        }
    )

    result = await server.tool_get_calendar_events({"query": "dentist", "limit": 1})

    assert server.discovery.discover_entities.await_count == 2
    first_call = server.discovery.discover_entities.await_args_list[0]
    second_call = server.discovery.discover_entities.await_args_list[1]
    assert first_call.kwargs["name_contains"] == "dentist"
    assert "name_contains" not in second_call.kwargs or second_call.kwargs["name_contains"] is None
    assert "Dentist cleaning" in result["content"][0]["text"]
    assert result["structuredContent"]["event_text"] == "dentist"


@pytest.mark.asyncio
async def test_get_calendar_events_prefers_named_sports_calendar_over_personal_event_match(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Generic words like 'game' should not force a fallback to personal calendar events."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "calendar.mariners_baseball",
        "off",
        {"friendly_name": "Mariners Baseball"},
    )
    hass.states.async_set(
        "calendar.ash_jason",
        "off",
        {"friendly_name": "Ash & Jason"},
    )
    server.discovery.discover_entities = AsyncMock(
        side_effect=[
            [],
            [
                {
                    "entity_id": "calendar.mariners_baseball",
                    "name": "Mariners Baseball",
                }
            ],
        ]
    )
    server.tool_call_service_with_response = AsyncMock(
        return_value={
            "content": [{"type": "text", "text": "ok"}],
            "response": {
                "calendar.mariners_baseball": {
                    "events": [
                        {
                            "summary": "Astros @ Mariners",
                            "start": "2026-04-12T13:10:00-07:00",
                            "end": "2026-04-12T16:10:00-07:00",
                            "location": "T-Mobile Park",
                        }
                    ]
                },
                "calendar.ash_jason": {
                    "events": [
                        {
                            "summary": "Mariners Game <3",
                            "start": "2026-04-18T15:00:00-07:00",
                            "end": "2026-04-18T20:00:00-07:00",
                        }
                    ]
                },
            },
        }
    )

    result = await server.tool_get_calendar_events({"query": "Mariners game", "limit": 1})

    assert server.discovery.discover_entities.await_count == 2
    first_call = server.discovery.discover_entities.await_args_list[0]
    second_call = server.discovery.discover_entities.await_args_list[1]
    assert first_call.kwargs["name_contains"] == "Mariners game"
    assert second_call.kwargs["name_contains"] == "mariners"

    request_args = server.tool_call_service_with_response.await_args.args[0]
    assert request_args["target"] == {"entity_id": ["calendar.mariners_baseball"]}
    assert "Astros @ Mariners" in result["content"][0]["text"]
    assert "Mariners Game <3" not in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_resolve_weather_forecast_target_uses_generic_ranking(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Weather target resolution should not rely on install-specific entity names."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.discovery.discover_entities = AsyncMock(
        return_value=[
            {
                "entity_id": "weather.weather",
                "name": "Weather",
                "forecast_service_supported": False,
                "forecast_available": False,
            },
            {
                "entity_id": "weather.acme_sky",
                "name": "Acme Sky",
                "forecast_service_supported": True,
                "forecast_available": True,
            },
            {
                "entity_id": "weather.zeta_forecast",
                "name": "Zeta Forecast",
                "forecast_service_supported": True,
                "forecast_available": True,
            },
        ]
    )

    resolved_target, entity_info = await server._resolve_weather_forecast_target()

    assert resolved_target == {"entity_id": ["weather.acme_sky"]}
    assert entity_info == {
        "entity_id": "weather.acme_sky",
        "name": "Acme Sky",
    }


@pytest.mark.asyncio
async def test_observe_action_outcome_confirms_expected_lock_state(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Mechanical actions should confirm completion once the expected state is reached."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "lock.front_door_deadbolt",
        "locked",
        {"friendly_name": "Front Door Deadbolt"},
    )

    result = await server._observe_action_outcome(
        domain="lock",
        service="lock",
        entity_ids=["lock.front_door_deadbolt"],
    )

    assert result["status"] == "confirmed"
    assert result["progress_phrase"] == "locking"
    assert result["state_lines"] == ["  • Front Door Deadbolt: locked"]


@pytest.mark.asyncio
async def test_tool_perform_action_reports_pending_lock_transition(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Slow lock transitions should be reported as pending, not as failures."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(
        return_value={"entity_id": ["lock.front_door_deadbolt"]}
    )
    server._observe_action_outcome = AsyncMock(
        return_value={
            "status": "pending",
            "progress_phrase": "locking",
            "state_lines": ["  • Front Door Deadbolt: unlocked"],
        }
    )
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)

    result = await server.tool_perform_action(
        {
            "domain": "lock",
            "action": "lock",
            "target": {"entity_id": "lock.front_door_deadbolt"},
            "data": {},
        }
    )

    text = result["content"][0]["text"]
    async_call_mock.assert_awaited_once()
    assert text.startswith("✅ Sent lock.lock")
    assert "may still be locking" in text
    assert "Current states right now:" in text
    assert "Front Door Deadbolt: unlocked" in text
    assert "Successfully executed lock.lock" not in text


@pytest.mark.asyncio
async def test_tool_perform_action_converts_legacy_light_color_temperature(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """perform_action should send converted Kelvin data to Home Assistant."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(
        return_value={"entity_id": ["light.example_lamp"]}
    )
    hass.states.async_set("light.example_lamp", "off")
    received_data: dict[str, Any] = {}

    async def turn_on_service(call) -> None:
        received_data.update(call.data)

    hass.services.async_register("light", "turn_on", turn_on_service)

    result = await server.tool_perform_action(
        {
            "domain": "light",
            "action": "turn_on",
            "target": {},
            "data": {"color_temp": 250},
        }
    )

    assert received_data == {
        "entity_id": ["light.example_lamp"],
        "color_temp_kelvin": 4000,
    }
    assert result["content"][0]["text"].startswith(
        "✅ Successfully executed light.turn_on"
    )


@pytest.mark.parametrize("domain", ["media_player", "music_assistant"])
@pytest.mark.parametrize("shape", ["flat", "nested", "aliases"])
async def test_play_media_normalizes_for_selected_service(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, domain, shape
):
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: True})
    server = MCPServer(hass, 8099, profile_entry_factory())
    player = er.async_get(hass).async_get_or_create("media_player", "music_assistant", "speaker")
    hass.states.async_set(player.entity_id, "idle")
    monkeypatch.setattr(mcp_server_module, "async_should_expose", lambda *args: True)
    flat = {"media_content_id": "library://album/109", "media_content_type": "album"}
    aliases = {"media_id": "library://album/109", "media_type": "album"}
    shapes = {"flat": flat, "aliases": aliases, "nested": {"media": {**flat, "metadata": {}}}}
    calls = []

    async def play(call):
        calls.append(dict(call.data))

    hass.services.async_register(domain, "play_media", play)
    result = await server.tool_perform_action({
        "domain": domain, "action": "play_media", "entity_id": player.entity_id,
        "data": {**shapes[shape], "enqueue": "next"},
    })
    assert not result.get("isError")
    expected = aliases if domain == "music_assistant" else flat
    assert calls == [{**expected, "enqueue": "next", "entity_id": [player.entity_id]}]


@pytest.mark.parametrize(("data", "message"), [
    ({"media": "library://album/1"}, "media object"),
    ({"media": {"radio_mode": True}}, "alongside the media object"),
    ({"media_id": "one", "media": {"media_content_id": "two"}}, "Conflicting playback"),
    ({"media_id": ["one", "two"], "media_type": "album"}, "single media ID"),
    ({"media_id": "one"}, "media_content_type"),
    ({"username": "example", "media_id": "one"}, "music_assistant.play_media"),
    ({"radio_mode": True, "media_id": "one", "media_type": "album"}, "music_assistant.play_media"),
])
async def test_invalid_play_media_returns_tool_error(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, data, message
):
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set("media_player.speaker", "idle")
    monkeypatch.setattr(mcp_server_module, "async_should_expose", lambda *args: True)
    service = AsyncMock()
    hass.services.async_register("media_player", "play_media", service)
    result = await server.tool_perform_action({
        "domain": "media_player", "action": "play_media",
        "entity_id": "media_player.speaker", "data": data,
    })
    assert result["isError"] is True
    assert message in result["content"][0]["text"]
    service.assert_not_called()


@pytest.mark.parametrize(("enabled", "platform", "exposed", "error"), [
    (False, "music_assistant", True, "disabled"),
    (True, "other", True, "Music Assistant media player"),
    (True, "music_assistant", False, "not exposed"),
    (True, "music_assistant", True, None),
])
async def test_music_assistant_play_media_list_respects_target_and_toggle(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, enabled, platform, exposed, error
):
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: enabled})
    server = MCPServer(hass, 8099, profile_entry_factory())
    player = er.async_get(hass).async_get_or_create("media_player", platform, "speaker")
    hass.states.async_set(player.entity_id, "idle")
    monkeypatch.setattr(mcp_server_module, "async_should_expose", lambda *args: exposed)
    data = {"media_id": ["library://album/1", "library://album/2"], "radio_mode": True}
    calls = []

    async def play(call):
        calls.append(dict(call.data))

    hass.services.async_register("music_assistant", "play_media", play)
    result = await server.tool_perform_action({
        "domain": "music_assistant", "action": "play_media", "entity_id": player.entity_id,
        "data": data,
    })
    if error:
        assert result["isError"] is True
        assert error in result["content"][0]["text"]
        assert calls == []
    else:
        assert calls == [{**data, "entity_id": [player.entity_id]}]


async def test_music_assistant_play_media_filters_area_and_rejects_mixed_explicit_players(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
):
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: True})
    server = MCPServer(hass, 8099, profile_entry_factory())
    registry = er.async_get(hass)
    player = registry.async_get_or_create("media_player", "music_assistant", "speaker")
    other = registry.async_get_or_create("media_player", "other", "tv")
    entities = [player.entity_id, other.entity_id]
    for entity_id in entities:
        hass.states.async_set(entity_id, "idle")
    monkeypatch.setattr(mcp_server_module, "async_should_expose", lambda *args: True)
    server._find_exposed_entities_for_target = Mock(return_value={"area_id": set(entities)})
    calls = []

    async def play(call):
        calls.append(call.data["entity_id"])

    hass.services.async_register("music_assistant", "play_media", play)
    args = {"domain": "music_assistant", "action": "play_media", "data": {"media_id": "album"}}
    result = await server.tool_perform_action({**args, "target": {"area_id": "lounge"}})
    assert not result.get("isError")
    result = await server.tool_perform_action({**args, "entity_id": entities})
    assert result["isError"] is True
    assert calls == [[player.entity_id]]


async def test_music_assistant_play_media_excludes_explicit_player(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
):
    from custom_components.mcp_assist.targeting import async_extract_excluded_entity_ids

    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: True})
    server = MCPServer(hass, 8099, profile_entry_factory())
    registry = er.async_get(hass)
    players = [
        registry.async_get_or_create("media_player", "music_assistant", name).entity_id
        for name in ("lounge", "office")
    ]
    for player in players:
        hass.states.async_set(player, "idle")
    monkeypatch.setattr(mcp_server_module, "async_should_expose", lambda *args: True)
    monkeypatch.setattr("custom_components.mcp_assist.targeting.async_should_expose", lambda *a: True)
    calls = []

    async def play(call):
        calls.append(call.data["entity_id"])

    hass.services.async_register("music_assistant", "play_media", play)
    result = await server.tool_perform_action({
        "domain": "music_assistant", "action": "play_media",
        "target": {"entity_id": players, "exclude": {"entity_id": players[1]}},
        "data": {"media_id": "library://album/1"},
    })
    if async_extract_excluded_entity_ids is None:
        assert result["isError"] is True
        assert calls == []
    else:
        assert not result.get("isError")
        assert calls == [[players[0]]]


@pytest.mark.asyncio
async def test_tool_perform_action_returns_response_capable_service_payload(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Response-only services should be called with return_response enabled."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(
        return_value={"entity_id": ["media_player.example_player"]}
    )
    server._observe_action_outcome = AsyncMock(
        return_value={
            "status": "unverified",
            "progress_phrase": "working",
            "state_lines": [],
        }
    )
    hass.states.async_set("media_player.example_player", "idle")

    async def browse_media_service(call) -> dict[str, Any]:
        return {
            "title": "Example Library",
            "items": [{"title": "Morning Mix", "media_class": "playlist"}],
        }

    hass.services.async_register(
        "media_player",
        "browse_media",
        browse_media_service,
        supports_response=SupportsResponse.ONLY,
    )

    result = await server.tool_perform_action(
        {
            "domain": "media_player",
            "action": "browse_media",
            "target": {},
            "data": {},
        }
    )

    assert result["response"] == {
        "title": "Example Library",
        "items": [{"title": "Morning Mix", "media_class": "playlist"}],
    }
    assert '"Morning Mix"' in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_tool_perform_action_bounds_response_preview(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Large service responses should not fill the model-visible tool content."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(
        return_value={"entity_id": ["media_player.example_player"]}
    )
    server._observe_action_outcome = AsyncMock(
        return_value={
            "status": "unverified",
            "progress_phrase": "working",
            "state_lines": [],
        }
    )
    hass.states.async_set("media_player.example_player", "idle")
    large_response = {"items": ["x" * 200 for _ in range(100)]}

    async def catalog_service(call) -> dict[str, Any]:
        return large_response

    hass.services.async_register(
        "media_player",
        "browse_media",
        catalog_service,
        supports_response=SupportsResponse.ONLY,
    )

    result = await server.tool_perform_action(
        {
            "domain": "media_player",
            "action": "browse_media",
            "target": {},
            "data": {},
        }
    )

    response_text = result["content"][0]["text"]
    assert result["response"] == large_response
    assert "Response preview truncated" in response_text
    assert len(response_text) < 6500


@pytest.mark.asyncio
async def test_fetch_entity_history_uses_recorder_executor(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Recorder queries should run on the recorder-owned executor."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    recorder_jobs: list[object] = []
    query_kwargs: dict[str, Any] = {}

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            recorder_jobs.append(job)
            return job()

    def state_changes_during_period(*args, **kwargs):
        query_kwargs.update(kwargs)
        return {"sensor.example": ["newest", "oldest"]}

    monkeypatch.setattr(
        recorder_history_module,
        "get_recorder_instance",
        lambda configured_hass: RecorderInstance(),
    )
    monkeypatch.setattr(
        recorder_history_module.history,
        "state_changes_during_period",
        state_changes_during_period,
    )
    generic_executor = AsyncMock(
        side_effect=AssertionError("generic Home Assistant executor was used")
    )
    monkeypatch.setattr(hass, "async_add_executor_job", generic_executor)

    states = await server._fetch_entity_history_states(
        "sensor.example",
        hours=24,
        descending=True,
        limit=2,
    )

    assert states == ["newest", "oldest"]
    assert len(recorder_jobs) == 1
    assert query_kwargs["descending"] is True
    assert query_kwargs["limit"] == 2
    generic_executor.assert_not_awaited()


@pytest.mark.asyncio
async def test_entity_statistics_uses_exposure_guard_and_recorder_executor(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Statistics use exposed entity IDs and the recorder-owned executor."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    recorder_jobs: list[object] = []
    calls: list[str] = []

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            recorder_jobs.append(job)
            return job()

    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: (calls.append("metadata") or {
            "sensor.example": (1, {
                "has_sum": True,
                "mean_type": "arithmetic",
                "unit_of_measurement": "kWh",
                "name": "Example energy",
            })
        }),
    )
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        lambda *args: (calls.append("statistics") or {
            "sensor.example": [
                {"start": datetime(2026, 1, 1, 0, tzinfo=timezone.utc), "sum": 0},
                {"start": datetime(2026, 1, 1, 1, tzinfo=timezone.utc), "sum": 1, "change": 1, "mean": 4, "min": 2, "max": 5},
                {"start": datetime(2026, 1, 1, 2, tzinfo=timezone.utc), "sum": 4, "change": 3, "mean": 6, "min": 4, "max": 8},
            ]
        }),
    )

    result = await server.tool_get_entity_statistics({
        "entity_id": "sensor.example",
        "period": "custom",
        "start_datetime": "2026-01-01T00:30:00+00:00",
        "end_datetime": "2026-01-01T03:00:00+00:00",
        "bucket": "hour",
    })

    text = result["content"][0]["text"]
    assert calls == ["metadata", "statistics"]
    assert len(recorder_jobs) == 3
    assert "Observed change subtotal: 4 kWh across 2 of 2 expected hourly buckets" in text
    assert "Observed buckets: 2 of 2 expected hourly buckets; missing: 0" in text
    assert "Effective hourly interval: 2026-01-01T01:00:00+00:00 to 2026-01-01T03:00:00+00:00" in text


@pytest.mark.asyncio
async def test_entity_statistics_denies_unexposed_entity_before_recorder_query(
    hass, profile_entry_factory, monkeypatch
) -> None:
    server = MCPServer(hass, 8099, profile_entry_factory())
    metadata_query = Mock(side_effect=AssertionError("metadata queried before exposure check"))
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: False)
    monkeypatch.setattr(recorder_history_module.recorder_statistics, "get_metadata", metadata_query)

    result = await server.tool_get_entity_statistics({
        "entity_id": "sensor.private_example",
        "period": "today",
    })

    assert result["isError"] is True
    metadata_query.assert_not_called()


def test_statistics_windows_use_local_calendar_months_leap_year_and_dst(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Statistic period bounds follow HA local calendar boundaries across DST."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    original_tz = dt_util.DEFAULT_TIME_ZONE
    zone = ZoneInfo("America/Los_Angeles")
    try:
        dt_util.set_default_time_zone(zone)
        monkeypatch.setattr(
            recorder_history_module.dt_util,
            "now",
            lambda: datetime(2025, 4, 15, 12, tzinfo=zone),
        )
        last_month = server._statistics_window({}, "last_month")
        assert dt_util.as_local(last_month[0]) == datetime(2025, 3, 1, tzinfo=zone)
        assert dt_util.as_local(last_month[1]) == datetime(2025, 4, 1, tzinfo=zone)
        assert dt_util.as_local(last_month[0]).utcoffset() != dt_util.as_local(last_month[1]).utcoffset()
        assert (last_month[1] - last_month[0]).total_seconds() == 31 * 86400 - 3600

        monkeypatch.setattr(
            recorder_history_module.dt_util,
            "now",
            lambda: datetime(2025, 2, 15, 12, tzinfo=zone),
        )
        last_12_months = server._statistics_window({}, "last_12_months")
        assert dt_util.as_local(last_12_months[0]) == datetime(2024, 2, 1, tzinfo=zone)
        assert dt_util.as_local(last_12_months[1]) == datetime(2025, 2, 1, tzinfo=zone)
        assert (last_12_months[1] - last_12_months[0]).total_seconds() == 366 * 86400

        monkeypatch.setattr(
            recorder_history_module.dt_util,
            "now",
            lambda: datetime(2025, 3, 10, 12, tzinfo=zone),
        )
        last_7_days = server._statistics_window({}, "last_7_days")
        assert (last_7_days[1] - last_7_days[0]).total_seconds() == 167 * 3600
    finally:
        dt_util.set_default_time_zone(original_tz)


def test_complete_statistic_averages_require_full_dst_day_and_month_coverage(
    hass, profile_entry_factory
) -> None:
    """Complete calendar buckets account for 23/25-hour DST days and reject gaps."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    original_tz = dt_util.DEFAULT_TIME_ZONE
    zone = ZoneInfo("America/Los_Angeles")

    def _utc_midnight(year, month, day):
        return dt_util.as_utc(datetime(year, month, day, tzinfo=zone))

    def _hourly_values(start, end):
        values = {}
        when = start
        while when < end:
            values[when] = 1.0
            when += timedelta(hours=1)
        return values

    try:
        dt_util.set_default_time_zone(zone)
        spring_start, spring_end = _utc_midnight(2025, 3, 9), _utc_midnight(2025, 3, 10)
        spring_values = _hourly_values(spring_start, spring_end)
        assert len(spring_values) == 23
        assert server._complete_statistic_period_totals(
            spring_values, spring_start, spring_end, "day"
        ) == [23.0]
        assert server._complete_statistic_period_totals(
            spring_values, spring_start + timedelta(hours=1), spring_end, "day"
        ) == []
        del spring_values[spring_start]
        assert server._complete_statistic_period_totals(
            spring_values, spring_start, spring_end, "day"
        ) == []

        fall_start, fall_end = _utc_midnight(2025, 11, 2), _utc_midnight(2025, 11, 3)
        fall_values = _hourly_values(fall_start, fall_end)
        assert len(fall_values) == 25
        assert server._complete_statistic_period_totals(
            fall_values, fall_start, fall_end, "day"
        ) == [25.0]

        month_start, month_end = _utc_midnight(2025, 1, 15), _utc_midnight(2025, 4, 1)
        month_values = _hourly_values(month_start, month_end)
        missing_february_hour = _utc_midnight(2025, 2, 15) + timedelta(hours=1)
        del month_values[missing_february_hour]
        assert server._complete_statistic_period_totals(
            month_values, month_start, month_end, "month"
        ) == [743.0]
    finally:
        dt_util.set_default_time_zone(original_tz)


@pytest.mark.asyncio
async def test_statistics_reports_unsupported_metrics_and_unavailable_recorder(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Unsupported metadata and recorder lookup failures do not imply zeroes."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            return job()

    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    statistics_query = Mock(side_effect=AssertionError("unsupported metric queried statistics"))
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        statistics_query,
    )
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {
            "sensor.example": (1, {"has_sum": False, "mean_type": "none"})
        },
    )

    for metric in ("change", "mean"):
        result = await server.tool_get_entity_statistics(
            {"entity_id": "sensor.example", "period": "yesterday", "metric": metric}
        )
        assert metric in result["content"][0]["text"].casefold()
        assert "not supported" in result["content"][0]["text"].casefold()
    statistics_query.assert_not_called()

    metadata_query = Mock(side_effect=AssertionError("metadata queried after recorder lookup failed"))
    monkeypatch.setattr(recorder_history_module.recorder_statistics, "get_metadata", metadata_query)
    monkeypatch.setattr(
        recorder_history_module,
        "get_recorder_instance",
        Mock(side_effect=RuntimeError("database details must not be shown")),
    )
    unavailable = await server.tool_get_entity_statistics(
        {"entity_id": "sensor.example", "period": "yesterday"}
    )
    assert unavailable["isError"] is True
    assert "could not read recorder statistics" in unavailable["content"][0]["text"]
    assert "database details" not in unavailable["content"][0]["text"]
    metadata_query.assert_not_called()


@pytest.mark.asyncio
async def test_statistics_rejects_nonfinite_booleans_and_preserves_full_summary(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Bad numeric rows are excluded while display limits leave summaries whole."""
    server = MCPServer(hass, 8099, profile_entry_factory())

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            return job()

    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {
            "sensor.example": (1, {
                "has_sum": True,
                "mean_type": "arithmetic",
                "unit_of_measurement": "kWh",
                "name": "Example energy",
            })
        },
    )
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_display_unit",
        lambda *args: "kWh",
    )
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        lambda *args: {
            "sensor.example": [
                {"start": datetime(2025, 12, 31, 23, tzinfo=timezone.utc), "sum": 0},
                {"start": datetime(2026, 1, 1, 0, tzinfo=timezone.utc), "sum": 1, "change": 1},
                {"start": datetime(2026, 1, 1, 1, tzinfo=timezone.utc), "sum": 2, "change": float("nan")},
                {"start": datetime(2026, 1, 1, 2, tzinfo=timezone.utc), "sum": 3, "change": True},
                {"start": True, "change": 100},
                {"start": datetime(2026, 1, 1, 4, tzinfo=timezone.utc), "sum": 6, "change": 3},
            ]
        },
    )

    result = await server.tool_get_entity_statistics({
        "entity_id": "sensor.example",
        "period": "custom",
        "start_datetime": "2026-01-01T00:00:00+00:00",
        "end_datetime": "2026-01-01T05:00:00+00:00",
        "metric": "change",
        "bucket": "hour",
        "limit": 1,
    })

    text = result["content"][0]["text"]
    assert "Observed change subtotal: 1 kWh across 1 of 5 expected hourly buckets" in text
    assert "Observed buckets: 4 of 5 expected hourly buckets; missing: 1" in text
    assert "Displayed 1 of 4 hour buckets" in text
    assert "change 1 kWh" in text


@pytest.mark.asyncio
async def test_statistics_shortened_half_hour_zone_boundary_is_partial_subtotal(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """UTC hour alignment in a half-hour local zone never claims a full total."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    original_tz = dt_util.DEFAULT_TIME_ZONE
    dt_util.set_default_time_zone(ZoneInfo("Asia/Kolkata"))

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            return job()

    requested_start = datetime.fromisoformat("2026-01-01T00:00:00+05:30").astimezone(timezone.utc)
    effective_start = requested_start + timedelta(minutes=30)
    rows = [
        {"start": effective_start + timedelta(hours=index), "sum": index + 1.0, "change": 1.0}
        for index in range(23)
    ]
    rows.insert(0, {"start": effective_start - timedelta(hours=1), "sum": 0.0})
    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {
            "sensor.example": (1, {
                "has_sum": True,
                "mean_type": "none",
                "unit_of_measurement": "kWh",
                "name": "Example energy",
            })
        },
    )
    monkeypatch.setattr(recorder_history_module.recorder_statistics, "get_display_unit", lambda *args: "kWh")
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        lambda *args: {"sensor.example": rows},
    )

    try:
        result = await server.tool_get_entity_statistics({
            "entity_id": "sensor.example",
            "period": "custom",
            "start_datetime": "2026-01-01T00:00:00+05:30",
            "end_datetime": "2026-01-02T00:00:00+05:30",
            "metric": "change",
        })
    finally:
        dt_util.set_default_time_zone(original_tz)

    text = result["content"][0]["text"]
    assert "Observed change subtotal: 23 kWh across 23 of 23 expected hourly buckets" in text
    assert "Change total:" not in text
    assert "Requested interval:" in text and "Effective hourly interval:" in text


@pytest.mark.asyncio
async def test_circular_statistics_never_report_arithmetic_mean(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Circular means such as 359° and 1° are not averaged to a false 180°."""
    server = MCPServer(hass, 8099, profile_entry_factory())

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            return job()

    requested_types: list[set[str]] = []
    statistics_calls = 0

    def statistics_during_period(*args):
        nonlocal statistics_calls
        statistics_calls += 1
        requested_types.append(args[-1])
        return {
            "sensor.wind_direction": [
                {"start": datetime(2026, 1, 1, 0, tzinfo=timezone.utc), "mean": 359.0, "min": 359.0, "max": 359.0},
                {"start": datetime(2026, 1, 1, 1, tzinfo=timezone.utc), "mean": 1.0, "min": 1.0, "max": 1.0},
            ]
        }

    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {
            "sensor.wind_direction": (1, {
                "has_sum": False,
                "mean_type": recorder_history_module.recorder_statistics.StatisticMeanType.CIRCULAR,
                "unit_of_measurement": "°",
                "name": "Wind direction",
            })
        },
    )
    monkeypatch.setattr(recorder_history_module.recorder_statistics, "get_display_unit", lambda *args: "°")
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        statistics_during_period,
    )
    arguments = {
        "entity_id": "sensor.wind_direction",
        "period": "custom",
        "start_datetime": "2026-01-01T00:00:00+00:00",
        "end_datetime": "2026-01-01T02:00:00+00:00",
    }

    all_metrics = await server.tool_get_entity_statistics(arguments)
    all_text = all_metrics["content"][0]["text"]
    assert "Mean unavailable: circular values are not averaged arithmetically." in all_text
    assert "Mean of observed hourly means" not in all_text
    assert " 180" not in all_text
    assert requested_types == [{"min", "max"}]

    explicit_mean = await server.tool_get_entity_statistics({**arguments, "metric": "mean"})
    assert "circular statistics" in explicit_mean["content"][0]["text"]
    assert statistics_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_metadata", [False, True], ids=["unit-class", "legacy-unit-class"])
async def test_statistics_values_match_selected_display_unit(
    hass, profile_entry_factory, monkeypatch, legacy_metadata
) -> None:
    """Recorder conversions apply consistently to summaries and displayed buckets."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    entity_id = "sensor.example_energy"
    converter = recorder_history_module.recorder_statistics.STATISTIC_UNIT_TO_UNIT_CONVERTER[
        "Wh"
    ]
    assert converter.UNIT_CLASS == "energy"

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            return job()

    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)
    if legacy_metadata:
        monkeypatch.delattr(
            recorder_history_module.recorder_statistics,
            "StatisticMeanType",
            raising=False,
        )
    metadata = {
        "has_sum": True,
        "unit_of_measurement": "Wh",
        "name": "Example energy",
    }
    if legacy_metadata:
        metadata["has_mean"] = True
    else:
        metadata.update({"has_mean": True, "mean_type": "arithmetic", "unit_class": "energy"})
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {entity_id: (1, metadata)},
    )

    def change_state_unit_and_select_display_unit():
        # A concurrent state-unit change must not change the Recorder query unit.
        hass.states.async_set(entity_id, "1", {"unit_of_measurement": "MWh"})
        return "kWh"

    if legacy_metadata:
        def select_display_unit(hass_arg, statistic_id, statistic_unit):
            assert hass_arg is hass and statistic_id == entity_id
            assert statistic_unit == "Wh"
            return change_state_unit_and_select_display_unit()
    else:
        def select_display_unit(hass_arg, statistic_id, unit_class, statistic_unit):
            assert hass_arg is hass and statistic_id == entity_id
            assert unit_class == "energy" and statistic_unit == "Wh"
            return change_state_unit_and_select_display_unit()

    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_display_unit",
        select_display_unit,
    )
    requested_units: list[dict[str, str] | None] = []

    def statistics_during_period(*args):
        units = args[-2]
        requested_units.append(units)
        assert units == {"energy": "kWh"}
        rows = []
        for index in range(49):
            rows.append({
                "start": args[1] + timedelta(hours=index),
                "sum": converter.convert(index * 1000, "Wh", units["energy"]),
                "change": converter.convert(1000, "Wh", units["energy"]),
                "mean": converter.convert(1000, "Wh", units["energy"]),
                "min": converter.convert(500, "Wh", units["energy"]),
                "max": converter.convert(1500, "Wh", units["energy"]),
            })
        return {entity_id: rows}

    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        statistics_during_period,
    )
    original_tz = dt_util.DEFAULT_TIME_ZONE
    dt_util.set_default_time_zone(ZoneInfo("America/Los_Angeles"))
    try:
        result = await server.tool_get_entity_statistics({
            "entity_id": entity_id,
            "period": "custom",
            "start_datetime": "2026-01-01T00:00:00-08:00",
            "end_datetime": "2026-01-03T00:00:00-08:00",
            "bucket": "day",
        })
    finally:
        dt_util.set_default_time_zone(original_tz)

    text = result["content"][0]["text"]
    assert requested_units == [{"energy": "kWh"}]
    assert "Change total: 48 kWh" in text
    assert "Average per observed complete local day: 24 kWh (2 complete-day buckets)" in text
    assert "Mean of observed hourly means: 1 kWh (48 buckets)" in text
    assert "Minimum: 0.5 kWh" in text
    assert "Maximum: 1.5 kWh" in text
    assert "2026-01-01: 24 observed hour(s), change 24 kWh, mean 1 kWh, min 0.5 kWh, max 1.5 kWh" in text
    assert "2026-01-02: 24 observed hour(s), change 24 kWh, mean 1 kWh, min 0.5 kWh, max 1.5 kWh" in text


@pytest.mark.asyncio
async def test_statistics_support_legacy_mean_metadata_without_mean_type(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Older Recorder metadata uses has_mean and a three-argument unit helper."""
    server = MCPServer(hass, 8099, profile_entry_factory())

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            return job()

    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)
    monkeypatch.delattr(recorder_history_module.recorder_statistics, "StatisticMeanType", raising=False)
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {
            "sensor.legacy": (1, {
                "has_sum": True,
                "has_mean": True,
                "unit_of_measurement": "kWh",
            })
        },
    )
    display_calls: list[tuple[object, ...]] = []

    def legacy_get_display_unit(hass_arg, statistic_id, statistic_unit):
        display_calls.append((hass_arg, statistic_id, statistic_unit))
        return statistic_unit

    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_display_unit",
        legacy_get_display_unit,
    )
    requested_types: list[set[str]] = []

    def statistics_during_period(*args):
        requested_types.append(args[-1])
        return {
            "sensor.legacy": [
                {"start": datetime(2025, 12, 31, 23, tzinfo=timezone.utc), "sum": 0.0},
                {"start": datetime(2026, 1, 1, 0, tzinfo=timezone.utc), "sum": 2.0, "change": 2.0, "mean": 4.0},
                {"start": datetime(2026, 1, 1, 1, tzinfo=timezone.utc), "sum": 5.0, "change": 3.0, "mean": 6.0},
            ]
        }

    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        statistics_during_period,
    )
    arguments = {
        "entity_id": "sensor.legacy",
        "period": "custom",
        "start_datetime": "2026-01-01T00:00:00+00:00",
        "end_datetime": "2026-01-01T02:00:00+00:00",
    }

    result = await server.tool_get_entity_statistics(arguments)
    text = result["content"][0]["text"]
    assert "change 5 kWh" in text
    assert "mean 5 kWh" in text
    assert requested_types == [{"change", "sum", "mean", "min", "max"}]
    assert display_calls == [(hass, "sensor.legacy", "kWh")]

    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {
            "sensor.legacy": (1, {"has_sum": True, "has_mean": False})
        },
    )
    unsupported = await server.tool_get_entity_statistics({**arguments, "metric": "mean"})
    assert "mean is not supported" in unsupported["content"][0]["text"].casefold()
    assert len(requested_types) == 1


@pytest.mark.asyncio
async def test_statistics_none_mean_type_overrides_legacy_has_mean(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Modern NONE metadata remains authoritative over a legacy compatibility flag."""
    server = MCPServer(hass, 8099, profile_entry_factory())

    class RecorderInstance:
        async def async_add_executor_job(self, job):
            return job()

    monkeypatch.setattr(recorder_history_module, "get_recorder_instance", lambda _: RecorderInstance())
    monkeypatch.setattr(recorder_history_module, "async_should_expose", lambda *_: True)
    mean_none = recorder_history_module.recorder_statistics.StatisticMeanType.NONE
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_metadata",
        lambda *args, **kwargs: {
            "sensor.none_mean": (1, {
                "has_sum": True,
                "has_mean": True,
                "mean_type": mean_none,
            })
        },
    )
    statistics_query = Mock(return_value={"sensor.none_mean": []})
    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "statistics_during_period",
        statistics_query,
    )
    display_calls: list[tuple[object, ...]] = []

    def modern_get_display_unit(hass_arg, statistic_id, unit_class, statistic_unit):
        display_calls.append((hass_arg, statistic_id, unit_class, statistic_unit))
        return statistic_unit

    monkeypatch.setattr(
        recorder_history_module.recorder_statistics,
        "get_display_unit",
        modern_get_display_unit,
    )
    arguments = {
        "entity_id": "sensor.none_mean",
        "period": "custom",
        "start_datetime": "2026-01-01T00:00:00+00:00",
        "end_datetime": "2026-01-01T02:00:00+00:00",
    }

    unsupported = await server.tool_get_entity_statistics({**arguments, "metric": "mean"})
    assert "mean is not supported" in unsupported["content"][0]["text"].casefold()
    statistics_query.assert_not_called()

    result = await server.tool_get_entity_statistics({**arguments, "metric": "all"})
    assert "No long-term statistic buckets were returned" in result["content"][0]["text"]
    assert statistics_query.call_args.args[-1] == {"change", "sum"}
    assert display_calls == [(hass, "sensor.none_mean", None, None)]


def test_history_resolution_prefers_related_contact_sensor_for_open_requests(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Open-history requests should prefer a strongly matching door sensor over a lock."""
    system_entry_factory()
    entry = profile_entry_factory()
    server = MCPServer(hass, 8099, entry)

    device_registry = dr.async_get(hass)
    entity_registry = er.async_get(hass)

    lock_device = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test", "front_door_lock")},
        name="Front Door Deadbolt",
    )
    contact_device = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test", "front_door_contact")},
        name="Front Door",
    )

    entity_registry.async_get_or_create(
        "lock",
        "test",
        "front_door_deadbolt",
        suggested_object_id="front_door_deadbolt",
        device_id=lock_device.id,
    )
    entity_registry.async_get_or_create(
        "binary_sensor",
        "test",
        "front_door_contact",
        suggested_object_id="front_door",
        device_id=contact_device.id,
    )

    hass.states.async_set(
        "lock.front_door_deadbolt",
        "locked",
        {"friendly_name": "Front Door Deadbolt"},
    )
    hass.states.async_set(
        "binary_sensor.front_door",
        "off",
        {"friendly_name": "Front Door", "device_class": "door"},
    )

    with patch(
        "custom_components.mcp_assist.tools.packages.recorder.history.async_should_expose",
        return_value=True,
    ):
        history_entity_id, resolution_note = server._resolve_history_entity_for_request(
            "lock.front_door_deadbolt",
            None,
            "opened",
        )

    assert history_entity_id == "binary_sensor.front_door"
    assert resolution_note is not None
    assert "binary_sensor.front_door" in resolution_note


@pytest.mark.asyncio
async def test_analyze_history_falls_back_to_related_contact_sensor_when_primary_has_no_matches(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Count analysis should try strong related entities before returning zero matches."""
    system_entry_factory()
    entry = profile_entry_factory()
    server = MCPServer(hass, 8099, entry)

    device_registry = dr.async_get(hass)
    entity_registry = er.async_get(hass)

    lock_device = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test", "front_door_lock_count")},
        name="Front Door Deadbolt",
    )
    contact_device = device_registry.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test", "front_door_contact_count")},
        name="Front Door",
    )

    entity_registry.async_get_or_create(
        "lock",
        "test",
        "front_door_deadbolt_count",
        suggested_object_id="front_door_deadbolt",
        device_id=lock_device.id,
    )
    entity_registry.async_get_or_create(
        "binary_sensor",
        "test",
        "front_door_contact_count",
        suggested_object_id="front_door",
        device_id=contact_device.id,
    )

    hass.states.async_set(
        "lock.front_door_deadbolt",
        "locked",
        {"friendly_name": "Front Door Deadbolt"},
    )
    hass.states.async_set(
        "binary_sensor.front_door",
        "off",
        {"friendly_name": "Front Door", "device_class": "door"},
    )

    now = dt_util.utcnow()

    async def fake_fetch(entity_id, *args, **kwargs):
        if entity_id == "lock.front_door_deadbolt":
            return [
                SimpleNamespace(
                    state="locked",
                    last_changed=now - timedelta(hours=12),
                    last_updated=now - timedelta(hours=12),
                )
            ]
        if entity_id == "binary_sensor.front_door":
            return [
                SimpleNamespace(
                    state="off",
                    last_changed=now - timedelta(hours=24),
                    last_updated=now - timedelta(hours=24),
                ),
                SimpleNamespace(
                    state="on",
                    last_changed=now - timedelta(hours=18),
                    last_updated=now - timedelta(hours=18),
                ),
                SimpleNamespace(
                    state="off",
                    last_changed=now - timedelta(hours=17, minutes=55),
                    last_updated=now - timedelta(hours=17, minutes=55),
                ),
            ]
        raise AssertionError(f"Unexpected entity history fetch for {entity_id}")

    server._fetch_entity_history_states = AsyncMock(side_effect=fake_fetch)

    with patch(
        "custom_components.mcp_assist.tools.packages.recorder.history.async_should_expose",
        return_value=True,
    ):
        result = await server.tool_analyze_entity_history(
            {
                "entity_id": "lock.front_door_deadbolt",
                "event": "opened",
                "analysis": "count",
                "hours": 24,
            }
        )

    text = result["content"][0]["text"]

    assert "Using related entity binary_sensor.front_door" in text
    assert "Front Door (binary_sensor.front_door)" in text
    assert "Recorded opened event during the last 24 hours: 1" in text


@pytest.mark.asyncio
async def test_analyze_history_counts_calendar_yesterday_transitions(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Calendar-day count questions should query the exact local day window."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "binary_sensor.front_door",
        "off",
        {"friendly_name": "Front Door", "device_class": "door"},
    )

    fixed_now = datetime(2026, 4, 20, 21, 0, tzinfo=timezone.utc)
    expected_start = datetime(2026, 4, 19, 0, 0, tzinfo=timezone.utc)
    expected_end = datetime(2026, 4, 20, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "custom_components.mcp_assist.tools.packages.recorder.history.dt_util.now",
        lambda: fixed_now,
    )
    monkeypatch.setattr(
        "custom_components.mcp_assist.tools.packages.recorder.history.dt_util.utcnow",
        lambda: fixed_now,
    )

    history_rows = []
    for index in range(35):
        history_rows.append(
            SimpleNamespace(
                state="on",
                last_changed=expected_start + timedelta(minutes=index * 10 + 1),
                last_updated=expected_start + timedelta(minutes=index * 10 + 1),
            )
        )
        history_rows.append(
            SimpleNamespace(
                state="off",
                last_changed=expected_start + timedelta(minutes=index * 10 + 2),
                last_updated=expected_start + timedelta(minutes=index * 10 + 2),
            )
        )

    async def fake_fetch(entity_id, *args, **kwargs):
        assert entity_id == "binary_sensor.front_door"
        assert kwargs["start_time"] == expected_start
        assert kwargs["end_time"] == expected_end
        assert kwargs["include_start_time_state"] is True
        return history_rows

    server._fetch_entity_history_states = AsyncMock(side_effect=fake_fetch)

    result = await server.tool_analyze_entity_history(
        {
            "entity_id": "binary_sensor.front_door",
            "event": "opened",
            "analysis": "count",
            "period": "yesterday",
        }
    )

    text = result["content"][0]["text"]
    assert "Recorded opened events during yesterday: 35" in text
    assert "Counted transitions into recorder state: on" in text


@pytest.mark.asyncio
async def test_analyze_history_counts_target_transitions_not_matching_rows(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Opened counts should count transitions, not every matching recorder row."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "binary_sensor.front_door",
        "off",
        {"friendly_name": "Front Door", "device_class": "door"},
    )

    fixed_now = datetime(2026, 4, 20, 21, 0, tzinfo=timezone.utc)
    expected_start = datetime(2026, 4, 20, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "custom_components.mcp_assist.tools.packages.recorder.history.dt_util.now",
        lambda: fixed_now,
    )
    monkeypatch.setattr(
        "custom_components.mcp_assist.tools.packages.recorder.history.dt_util.utcnow",
        lambda: fixed_now,
    )

    history_rows = [
        SimpleNamespace(
            state="on",
            last_changed=expected_start - timedelta(minutes=5),
            last_updated=expected_start - timedelta(minutes=5),
        ),
        SimpleNamespace(
            state="on",
            last_changed=expected_start + timedelta(minutes=5),
            last_updated=expected_start + timedelta(minutes=5),
        ),
        SimpleNamespace(
            state="off",
            last_changed=expected_start + timedelta(minutes=10),
            last_updated=expected_start + timedelta(minutes=10),
        ),
        SimpleNamespace(
            state="on",
            last_changed=expected_start + timedelta(minutes=20),
            last_updated=expected_start + timedelta(minutes=20),
        ),
        SimpleNamespace(
            state="on",
            last_changed=expected_start + timedelta(minutes=25),
            last_updated=expected_start + timedelta(minutes=25),
        ),
        SimpleNamespace(
            state="off",
            last_changed=expected_start + timedelta(minutes=30),
            last_updated=expected_start + timedelta(minutes=30),
        ),
        SimpleNamespace(
            state="on",
            last_changed=expected_start + timedelta(minutes=40),
            last_updated=expected_start + timedelta(minutes=40),
        ),
    ]

    async def fake_fetch(entity_id, *args, **kwargs):
        assert entity_id == "binary_sensor.front_door"
        assert kwargs["include_start_time_state"] is True
        return history_rows

    server._fetch_entity_history_states = AsyncMock(side_effect=fake_fetch)

    result = await server.tool_analyze_entity_history(
        {
            "entity_id": "binary_sensor.front_door",
            "event": "opened",
            "analysis": "count",
            "period": "today",
        }
    )

    text = result["content"][0]["text"]
    assert "Recorded opened events during today: 2" in text
    assert "Counted transitions into recorder state: on" in text


@pytest.mark.asyncio
async def test_analyze_history_counts_transitions_between_requested_states(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Multi-state count filters should count each transition into a requested state."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "binary_sensor.front_door",
        "off",
        {"friendly_name": "Front Door", "device_class": "door"},
    )

    fixed_now = datetime(2026, 4, 20, 21, 0, tzinfo=timezone.utc)
    expected_start = datetime(2026, 4, 20, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "custom_components.mcp_assist.tools.packages.recorder.history.dt_util.now",
        lambda: fixed_now,
    )
    monkeypatch.setattr(
        "custom_components.mcp_assist.tools.packages.recorder.history.dt_util.utcnow",
        lambda: fixed_now,
    )

    history_rows = [
        SimpleNamespace(
            state="on",
            last_changed=expected_start - timedelta(minutes=5),
            last_updated=expected_start - timedelta(minutes=5),
        ),
        SimpleNamespace(
            state="on",
            last_changed=expected_start + timedelta(minutes=2),
            last_updated=expected_start + timedelta(minutes=2),
        ),
        SimpleNamespace(
            state="off",
            last_changed=expected_start + timedelta(minutes=5),
            last_updated=expected_start + timedelta(minutes=5),
        ),
        SimpleNamespace(
            state="on",
            last_changed=expected_start + timedelta(minutes=10),
            last_updated=expected_start + timedelta(minutes=10),
        ),
        SimpleNamespace(
            state="off",
            last_changed=expected_start + timedelta(minutes=15),
            last_updated=expected_start + timedelta(minutes=15),
        ),
        SimpleNamespace(
            state="off",
            last_changed=expected_start + timedelta(minutes=20),
            last_updated=expected_start + timedelta(minutes=20),
        ),
    ]

    async def fake_fetch(entity_id, *args, **kwargs):
        assert entity_id == "binary_sensor.front_door"
        assert kwargs["include_start_time_state"] is True
        return history_rows

    server._fetch_entity_history_states = AsyncMock(side_effect=fake_fetch)

    result = await server.tool_analyze_entity_history(
        {
            "entity_id": "binary_sensor.front_door",
            "state": ["on", "off"],
            "analysis": "count",
            "period": "today",
        }
    )

    text = result["content"][0]["text"]
    assert "Recorded on / off events during today: 3" in text
    assert "Counted transitions into recorder states: on, off" in text


@pytest.mark.asyncio
async def test_get_entity_history_timeline_keeps_newest_states_first(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Timeline history should keep the recorder's newest-first ordering."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set(
        "binary_sensor.front_door",
        "off",
        {"friendly_name": "Front Door"},
    )
    await hass.async_block_till_done()

    newest = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    middle = newest - timedelta(minutes=15)
    oldest = newest - timedelta(minutes=30)
    history_rows = [
        SimpleNamespace(state="open", last_changed=newest, last_updated=newest),
        SimpleNamespace(state="closed", last_changed=middle, last_updated=middle),
        SimpleNamespace(state="jammed", last_changed=oldest, last_updated=oldest),
    ]

    server._fetch_entity_history_states = AsyncMock(return_value=history_rows)
    marker_by_time = {
        newest: "newest",
        middle: "middle",
        oldest: "oldest",
    }
    server._format_relative_absolute_time = lambda when: marker_by_time[when]

    result = await server.tool_get_entity_history(
        {
            "entity_id": "binary_sensor.front_door",
            "hours": 24,
            "limit": 3,
        }
    )

    text = result["content"][0]["text"]
    timeline_lines = [line for line in text.splitlines() if line.startswith("• ")]
    assert timeline_lines == [
        "• newest → open",
        "• middle → closed",
        "• oldest → jammed",
    ]
    server._fetch_entity_history_states.assert_awaited_once()
    fetch_kwargs = server._fetch_entity_history_states.await_args.kwargs
    assert fetch_kwargs["descending"] is True
    assert fetch_kwargs["limit"] == 3


def test_format_relative_absolute_time_uses_local_timezone(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Relative/absolute time formatting should render recorder timestamps in local time."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    original_tz = dt_util.DEFAULT_TIME_ZONE
    frozen_now = datetime(2026, 5, 1, 2, 0, tzinfo=timezone.utc)
    historical_when = datetime(2026, 5, 1, 1, 15, tzinfo=timezone.utc)

    try:
        dt_util.set_default_time_zone(ZoneInfo("America/Los_Angeles"))
        with patch.object(mcp_server_module.dt_util, "utcnow", return_value=frozen_now):
            formatted = server._format_relative_absolute_time(historical_when)
    finally:
        dt_util.set_default_time_zone(original_tz)

    assert formatted == "45 minutes ago at 6:15 PM PDT today"


@pytest.mark.asyncio
async def test_get_entity_history_count_mode_delegates_to_analyzer(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The generic history tool should not return a limited timeline for count mode."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tool_analyze_entity_history = AsyncMock(
        return_value={"content": [{"type": "text", "text": "counted"}]}
    )

    result = await server.tool_get_entity_history(
        {
            "entity_id": "binary_sensor.front_door",
            "event": "opened",
            "mode": "count",
            "period": "yesterday",
        }
    )

    assert result["content"][0]["text"] == "counted"
    server.tool_analyze_entity_history.assert_awaited_once_with(
        {
            "entity_id": "binary_sensor.front_door",
            "event": "opened",
            "mode": "count",
            "period": "yesterday",
            "analysis": "count",
        }
    )


@pytest.mark.asyncio
async def test_handle_tools_list_includes_media_tools(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The core MCP tool list should include the generic image/media helpers."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.tools = _domain_package_tool_stub()

    result = await server.handle_tools_list()
    tool_names = {tool["name"] for tool in result["tools"]}
    tool_map = {tool["name"]: tool for tool in result["tools"]}

    assert "analyze_image" in tool_names
    assert "get_image" in tool_names
    assert "generate_image" in tool_names
    assert "get_calendar_events" in tool_names
    assert tool_map["analyze_image"]["llmDescription"] == (
        "Analyze an image or camera snapshot with the active multimodal model."
    )
    assert tool_map["get_calendar_events"]["llmDescription"] == (
        "Get upcoming Home Assistant calendar events, schedules, or subscribed team games."
    )


@pytest.mark.asyncio
async def test_reload_external_custom_tools_clears_cache_and_notifies_clients(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Reloading external tools should invalidate the cached surface and notify clients."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server._cached_tools_list = [{"name": "stale"}]
    server._cached_tools_signature = ("stale",)
    server.tools = SimpleNamespace(
        reload_tool_packages=AsyncMock(
            return_value={
                "external_custom_tools_enabled": True,
                "external_packages": [],
                "built_in_packages": [],
            }
        )
    )
    server.broadcast_notification = AsyncMock()

    diagnostics = await server.reload_external_custom_tools()

    assert diagnostics["external_custom_tools_enabled"] is True
    assert server._cached_tools_list is None
    assert server._cached_tools_signature is None
    server.broadcast_notification.assert_awaited_once_with(
        "notifications/tools/list_changed"
    )


@pytest.mark.asyncio
async def test_validate_external_custom_tools_does_not_clear_cached_surface(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Validation diagnostics should not mutate the live MCP tool surface."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server._cached_tools_list = [{"name": "current"}]
    server._cached_tools_signature = ("current",)
    server.tools = SimpleNamespace(
        validate_external_tool_packages=AsyncMock(
            return_value={
                "enabled": False,
                "valid": True,
                "loaded_tools": [],
                "load_errors": [],
            }
        )
    )
    server.broadcast_notification = AsyncMock()

    diagnostics = await server.validate_external_custom_tools()

    assert diagnostics["valid"] is True
    assert server._cached_tools_list == [{"name": "current"}]
    assert server._cached_tools_signature == ("current",)
    server.broadcast_notification.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_get_image_returns_image_block_from_local_file(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, tmp_path
) -> None:
    """get_image should return an MCP image block for local image files."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    image_path = tmp_path / "guest_wifi.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nsample")
    monkeypatch.setattr(
        hass.config,
        "path",
        lambda *parts: str(tmp_path.joinpath(*parts)),
    )

    result = await server.tool_get_image({"image_path": "guest_wifi.png"})

    assert result["isError"] is False
    assert result["content"][1]["type"] == "image"
    assert result["content"][1]["mimeType"] == "image/png"
    assert base64.b64decode(result["content"][1]["data"]) == b"\x89PNG\r\n\x1a\nsample"


@pytest.mark.asyncio
async def test_tool_get_image_offloads_local_read_to_executor(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, tmp_path
) -> None:
    """Local image resolve+read must run in an executor, not on the event loop."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    image_path = tmp_path / "pic.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nsample")
    monkeypatch.setattr(
        hass.config, "path", lambda *parts: str(tmp_path.joinpath(*parts))
    )

    executor_calls: list[str] = []
    original = hass.async_add_executor_job

    async def _track(func, *args):
        executor_calls.append(getattr(func, "__name__", repr(func)))
        return await original(func, *args)

    monkeypatch.setattr(hass, "async_add_executor_job", _track)

    result = await server.tool_get_image({"image_path": "pic.png"})

    assert result["isError"] is False
    assert "_load_local_image" in executor_calls


@pytest.mark.asyncio
async def test_tool_get_image_accepts_absolute_path_inside_config_root(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, tmp_path
) -> None:
    """Absolute image paths should still work when they stay inside the config root."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    image_path = tmp_path / "absolute_guest_wifi.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nabsolute")
    monkeypatch.setattr(
        hass.config,
        "path",
        lambda *parts: str(tmp_path.joinpath(*parts)),
    )

    result = await server.tool_get_image({"image_path": str(image_path)})

    assert result["isError"] is False
    assert result["content"][1]["type"] == "image"
    assert result["content"][1]["mimeType"] == "image/png"


@pytest.mark.asyncio
async def test_tool_analyze_image_returns_answer_and_optional_image_block(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, tmp_path
) -> None:
    """analyze_image should return the model answer and optional image content."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    image_path = tmp_path / "driveway.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\ndriveway")
    monkeypatch.setattr(
        hass.config,
        "path",
        lambda *parts: str(tmp_path.joinpath(*parts)),
    )
    monkeypatch.setattr(
        server,
        "_analyze_image_with_provider",
        AsyncMock(return_value="A white SUV is in the driveway."),
    )

    result = await server.tool_analyze_image(
        {"image_path": "driveway.png", "include_image": True}
    )

    assert result["isError"] is False
    assert result["content"][0]["text"] == "A white SUV is in the driveway."
    assert result["content"][1]["type"] == "image"
    assert result["structuredContent"]["source"]["type"] == "image_path"


@pytest.mark.asyncio
async def test_analyze_image_uses_provider_owned_chat_url(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Image analysis should ask the provider transport for its chat URL."""
    system_entry_factory()
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: "https://proxy.example.invalid/v1",
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-4o-mini",
        }
    )
    server = MCPServer(hass, 8099, entry)
    calls: list[dict[str, Any]] = []

    class _ProviderResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def json(self):
            return {"choices": [{"message": {"content": "Looks clear."}}]}

    class _ProviderSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            calls.append({"url": url, "headers": headers, "payload": json})
            return _ProviderResponse()

    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", _ProviderSession)

    result = await server._analyze_image_with_provider(
        question="What is shown?",
        image_bytes=b"fake-image",
        mime_type="image/png",
        detail="auto",
        context=None,
    )

    assert result == "Looks clear."
    assert calls[0]["url"] == "https://proxy.example.invalid/v1/chat/completions"
    assert calls[0]["headers"] == {"Authorization": "Bearer sk-test"}
    assert calls[0]["payload"]["model"] == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_analyze_image_uses_selected_openai_responses_api(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Image analysis should translate multimodal input for Responses endpoints."""
    system_entry_factory()
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: "https://proxy.example.invalid/v1",
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-4.1-mini",
        },
        options={
            CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES,
        },
    )
    server = MCPServer(hass, 8099, entry)
    calls: list[dict[str, Any]] = []

    class _ProviderResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def json(self):
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "Looks clear."}
                        ],
                    }
                ]
            }

    class _ProviderSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            calls.append({"url": url, "headers": headers, "payload": json})
            return _ProviderResponse()

    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", _ProviderSession)

    result = await server._analyze_image_with_provider(
        question="What is shown?",
        image_bytes=b"fake-image",
        mime_type="image/png",
        detail="low",
        context=None,
    )

    assert result == "Looks clear."
    assert calls[0]["url"] == "https://proxy.example.invalid/v1/responses"
    assert calls[0]["payload"]["store"] is False
    content = calls[0]["payload"]["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": "What is shown?"}
    assert content[1]["type"] == "input_image"
    assert content[1]["detail"] == "low"


@pytest.mark.parametrize(
    ("options", "expected_model"),
    [({}, "gpt-image-1"), ({CONF_OPENAI_IMAGE_MODEL: "custom-image-v2"}, "custom-image-v2")],
)
@pytest.mark.asyncio
async def test_generate_image_uses_provider_owned_generation_url(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, options, expected_model
) -> None:
    """Image generation should ask the provider transport for its generation URL."""
    system_entry_factory()
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: "https://proxy.example.invalid",
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-image-1",
        },
        options=options,
    )
    server = MCPServer(hass, 8099, entry)
    calls: list[dict[str, Any]] = []

    class _ProviderResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def json(self):
            return {
                "data": [
                    {
                        "b64_json": base64.b64encode(b"fake-png").decode("ascii"),
                        "revised_prompt": "A concise prompt",
                    }
                ]
            }

    class _ProviderSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            calls.append({"url": url, "headers": headers, "payload": json})
            return _ProviderResponse()

    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", _ProviderSession)

    image_bytes, mime_type, metadata = await server._generate_image_with_provider(
        prompt="Draw a clean diagram.",
        size=None,
        quality=None,
        style=None,
        background=None,
        context=None,
    )

    assert image_bytes == b"fake-png"
    assert mime_type == "image/png"
    assert calls[0]["url"] == "https://proxy.example.invalid/v1/images/generations"
    assert calls[0]["headers"] == {"Authorization": "Bearer sk-test"}
    assert calls[0]["payload"]["model"] == expected_model
    assert calls[0]["payload"]["response_format"] == "b64_json"
    assert metadata["model"] == expected_model
    assert metadata["revised_prompt"] == "A concise prompt"


@pytest.mark.parametrize(
    "transport", [OPENAI_API_TRANSPORT_AUTO, OPENAI_API_TRANSPORT_RESPONSES]
)
@pytest.mark.asyncio
async def test_generate_image_uses_openai_responses_image_tool(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, transport
) -> None:
    """Responses sends the text and image models in their separate fields."""
    system_entry_factory()
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-6-sol",
        },
        options={
            CONF_OPENAI_IMAGE_MODEL: "gpt-image-2.5-sunburst",
            CONF_OPENAI_API_TRANSPORT: transport,
        },
    )
    server = MCPServer(hass, 8099, entry)
    calls = []

    class _Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def json(self):
            return {
                "status": "completed",
                "output": [
                    {"type": "message", "content": []},
                    {
                        "type": "image_generation_call",
                        "result": base64.b64encode(b"fake-png").decode("ascii"),
                    },
                ]
            }

    class _Session:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def post(self, url, *, headers, json):
            calls.append((url, json))
            return _Response()

    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", _Session)

    image, mime, metadata = await server._generate_image_with_provider(
        prompt="A watercolor house",
        size="1024x1024",
        quality="high",
        style=None,
        background="transparent",
        context=None,
    )

    assert image == b"fake-png"
    assert mime == "image/png"
    assert len(calls) == 1
    assert calls[0][0] == "https://api.openai.com/v1/responses"
    assert calls[0][1] == {
        "model": "gpt-6-sol",
        "input": "A watercolor house",
        "tools": [{
            "type": "image_generation",
            "model": "gpt-image-2.5-sunburst",
            "size": "1024x1024",
            "quality": "high",
            "background": "transparent",
        }],
        "tool_choice": {"type": "image_generation"},
        "store": False,
    }
    assert metadata["model"] == "gpt-image-2.5-sunburst"


@pytest.mark.asyncio
async def test_generate_image_rejects_unsupported_style_before_dispatch(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """A DALL-E-only style hint must not reach a GPT Image request."""
    system_entry_factory()
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_MODEL_NAME: "gpt-6-sol",
        },
        options={CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_AUTO},
    )
    server = MCPServer(hass, 8099, entry)
    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", Mock())

    with pytest.raises(ValueError, match="Style is not supported"):
        await server._generate_image_with_provider(
            prompt="A house", size=None, quality=None, style="vivid",
            background=None, context=None,
        )


@pytest.mark.asyncio
async def test_generate_image_does_not_retry_ambiguous_provider_failure(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """A timed-out generation is never replayed against another API."""
    system_entry_factory()
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_MODEL_NAME: "gpt-6-sol",
        },
        options={CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_AUTO},
    )
    server = MCPServer(hass, 8099, entry)
    calls = []

    class _Session:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def post(self, url, *, headers, json):
            calls.append(url)
            raise asyncio.TimeoutError

    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", _Session)
    with pytest.raises(asyncio.TimeoutError):
        await server._generate_image_with_provider(
            prompt="A house", size=None, quality=None, style=None,
            background=None, context=None,
        )
    assert calls == ["https://api.openai.com/v1/responses"]


@pytest.mark.asyncio
async def test_generate_image_reports_unsupported_provider_before_dispatch(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Provider transports without an image route fail before network I/O."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory(data={
        CONF_SERVER_TYPE: SERVER_TYPE_ANTHROPIC,
    }))
    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", Mock())

    with pytest.raises(ValueError, match="not supported"):
        await server._generate_image_with_provider(
            prompt="A house", size=None, quality=None, style=None,
            background=None, context=None,
        )


def test_resolve_local_image_path_rejects_path_traversal(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, tmp_path
) -> None:
    """Local image resolution should reject traversal outside the config root."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    monkeypatch.setattr(
        hass.config,
        "path",
        lambda *parts: str(tmp_path.joinpath(*parts)),
    )

    with pytest.raises(ValueError, match="stay inside"):
        server._resolve_local_image_path("../secrets.txt")


def test_resolve_fetchable_http_image_url_keeps_supported_sources(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Image URL validation should keep HA-local and allowlisted remote URLs working."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    monkeypatch.setattr(
        mcp_server_module.network_helper,
        "get_url",
        lambda *args, **kwargs: "http://ha.local:8123",
    )
    monkeypatch.setattr(
        mcp_server_module.network_helper,
        "is_hass_url",
        lambda hass_obj, url: _is_exact_http_origin(
            url,
            scheme="http",
            host="ha.local",
            port=8123,
        ),
    )
    monkeypatch.setattr(
        hass.config,
        "is_allowed_external_url",
        _is_allowlisted_external_image_url,
    )
    monkeypatch.setattr(
        hass.config,
        "allowlist_external_urls",
        ["https://images.example.com/weather/"],
    )

    assert (
        str(server._resolve_fetchable_http_image_url("/api/image_proxy/front_door"))
        == "http://ha.local:8123/api/image_proxy/front_door"
    )
    assert (
        str(
            server._resolve_fetchable_http_image_url(
                "http://ha.local:8123/api/image/serve/abc123/512x512"
            )
        )
        == "http://ha.local:8123/api/image/serve/abc123/512x512"
    )
    assert (
        str(
            server._resolve_fetchable_http_image_url(
                "https://images.example.com/weather/radar.png"
            )
        )
        == "https://images.example.com/weather/radar.png"
    )

    with pytest.raises(ValueError, match="allowlisted"):
        server._resolve_fetchable_http_image_url(
            "https://169.254.169.254/latest/meta-data"
        )

    with pytest.raises(ValueError, match="allowlisted"):
        server._resolve_fetchable_http_image_url(
            "https://images.example.com.evil.test/weather/radar.png"
        )

    with pytest.raises(ValueError, match="allowlisted"):
        server._resolve_fetchable_http_image_url(
            "https://images.example.com/weather-evil/radar.png"
        )

    with pytest.raises(ValueError, match="image-serving path"):
        server._resolve_fetchable_http_image_url("http://ha.local:8123/api/states")

    with pytest.raises(ValueError, match="parent path"):
        server._resolve_fetchable_http_image_url(
            "http://ha.local:8123/api/image_proxy/../config"
        )


def test_resolve_fetchable_http_image_url_sanitizes_double_slash_paths(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Double-slash paths should stay on the trusted authority, not become a network-path URL."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    monkeypatch.setattr(
        mcp_server_module.network_helper,
        "get_url",
        lambda *args, **kwargs: "http://ha.local:8123",
    )
    monkeypatch.setattr(
        mcp_server_module.network_helper,
        "is_hass_url",
        lambda hass_obj, url: _is_exact_http_origin(
            url,
            scheme="http",
            host="ha.local",
            port=8123,
        ),
    )
    monkeypatch.setattr(
        hass.config,
        "is_allowed_external_url",
        _is_allowlisted_external_image_url,
    )
    monkeypatch.setattr(
        hass.config,
        "allowlist_external_urls",
        ["https://images.example.com/weather/"],
    )

    assert (
        str(
            server._resolve_fetchable_http_image_url(
                "http://ha.local:8123//api/image_proxy/front_door"
            )
        )
        == "http://ha.local:8123/api/image_proxy/front_door"
    )
    assert (
        server._build_safe_http_request_path(
            yarl.URL("https://images.example.com//weather/radar.png")
        )
        == "/weather/radar.png"
    )

    with pytest.raises(ValueError, match="allowlisted"):
        server._resolve_fetchable_http_image_url(
            "https://images.example.com//evil.test/weather/radar.png"
        )


@pytest.mark.asyncio
async def test_fetch_http_image_url_uses_validated_absolute_request_url(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Image fetches should request the validated absolute URL, not a raw user path."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    calls: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(
        mcp_server_module.network_helper,
        "get_url",
        lambda *args, **kwargs: "http://ha.local:8123",
    )

    class _FakeImageContent:
        def __init__(self) -> None:
            self._chunks = [b"image-", b"bytes"]

        async def read(self, n: int = -1) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    class _FakeImageResponse:
        status = 200
        headers = {"Content-Type": "image/png"}
        content_length = None

        def __init__(self) -> None:
            self.content = _FakeImageContent()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class _FakeImageSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        def get(self, url: str, **kwargs):
            calls.append((url, kwargs))
            return _FakeImageResponse()

    monkeypatch.setattr(mcp_server_module.aiohttp, "ClientSession", _FakeImageSession)

    image_bytes, mime_type = await server._fetch_http_image_url(
        "/api/image_proxy/front_door?token=preview"
    )

    assert image_bytes == b"image-bytes"
    assert mime_type == "image/png"
    assert calls == [
        (
            "http://ha.local:8123/api/image_proxy/front_door?token=preview",
            {"allow_redirects": False},
        )
    ]


class _FakeJsonRequest:
    """Minimal request stub whose json() returns a preset body."""

    def __init__(self, body: object) -> None:
        self.remote = "127.0.0.1"
        self.headers: dict[str, str] = {}
        self.query: dict[str, str] = {}
        self._body = body

    async def json(self) -> object:
        return self._body


class _FakeWebSocketResponse:
    """Minimal websocket stub for handler-loop tests."""

    def __init__(self, messages: list[object]) -> None:
        self._messages = messages
        self.sent: list[str] = []

    async def prepare(self, request: object) -> None:
        return None

    def __aiter__(self) -> "_FakeWebSocketResponse":
        return self

    async def __anext__(self) -> object:
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)

    async def send_str(self, data: str) -> None:
        self.sent.append(data)

    def exception(self) -> Exception | None:
        return None


@pytest.mark.parametrize(
    "params",
    [{}, {"name": None}, {"name": 7}, {"name": True}, {"name": ["multiply"]},
     {"name": {"tool": "multiply"}}, {"name": ""}, {"name": "   "}],
)
@pytest.mark.parametrize("transport", ["http", "websocket"])
@pytest.mark.asyncio
async def test_mcp_rejects_invalid_tool_names_before_dispatch_and_recovers(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, caplog, params, transport
) -> None:
    """Malformed tool names are protocol errors; the next valid call still dispatches."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    result = {"content": [{"type": "text", "text": "319"}]}
    server.handle_tool_call = AsyncMock(return_value=result)
    invalid = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    valid_params = {"name": "multiply", "arguments": {"a": 29, "b": 11}}
    valid = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": valid_params}
    if transport == "http":
        responses = [
            json.loads((await server.handle_mcp_request(_FakeJsonRequest(body))).text)
            for body in (invalid, valid)
        ]
    else:
        ws = _FakeWebSocketResponse([
            SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps(body))
            for body in (invalid, valid)
        ])
        monkeypatch.setattr(mcp_server_module.web, "WebSocketResponse", lambda: ws)
        await server.handle_websocket(SimpleNamespace(remote="127.0.0.1", headers={}, query={}))
        responses = [json.loads(body) for body in ws.sent]
    assert responses[0]["id"] == 1
    assert responses[0]["error"]["code"] == -32602
    assert "result" not in responses[0]
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": result}
    server.handle_tool_call.assert_awaited_once_with(valid_params)
    assert not any(
        record.levelno >= logging.ERROR and record.name == mcp_server_module._LOGGER.name
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_handle_mcp_request_rejects_non_object_body(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """A JSON-RPC batch array/scalar is a client error (-32600), not a 500."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    response = await server.handle_mcp_request(
        _FakeJsonRequest([{"jsonrpc": "2.0", "method": "tools/list", "id": 1}])
    )

    assert response.status == 400
    payload = json.loads(response.text)
    assert payload["error"]["code"] == -32600


@pytest.mark.asyncio
async def test_handle_mcp_request_omits_secret_id_in_invalid_request(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """An invalid JSON-RPC request must not echo a secret-bearing ID."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())

    response = await server.handle_mcp_request(
        _FakeJsonRequest(
            {
                "jsonrpc": "1.0",
                "method": "tools/list",
                "id": f"api_key={SECRET_CANARY}",
            }
        )
    )

    assert response.status == 400
    payload = json.loads(response.text)
    assert SECRET_CANARY not in response.text
    assert payload["id"] is None


@pytest.mark.asyncio
async def test_handle_websocket_rejects_non_object_json_rpc_body(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """WebSocket JSON-RPC arrays/scalars should be client errors, not server faults."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    fake_ws = _FakeWebSocketResponse(
        [SimpleNamespace(type=WSMsgType.TEXT, data='[{"jsonrpc":"2.0","id":1}]')]
    )
    monkeypatch.setattr(
        mcp_server_module.web,
        "WebSocketResponse",
        lambda: fake_ws,
    )

    returned_ws = await server.handle_websocket(
        SimpleNamespace(remote="127.0.0.1", headers={}, query={})
    )

    assert returned_ws is fake_ws
    assert fake_ws.sent
    payload = json.loads(fake_ws.sent[0])
    assert payload == {
        "jsonrpc": "2.0",
        "error": {
            "code": -32600,
            "message": "Invalid Request: expected a JSON-RPC 2.0 object",
        },
        "id": None,
    }
    assert fake_ws not in server._websocket_clients


@pytest.mark.asyncio
async def test_run_script_blocked_when_not_exposed(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """run_script must refuse a script that is not exposed to conversation."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: False
    )

    result = await server.tool_run_script({"script_id": "unlock_all_doors"})

    assert "not exposed" in result["content"][0]["text"]
    async_call_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_script_runs_when_exposed(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """An exposed script should still execute normally."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: True
    )

    result = await server.tool_run_script({"script_id": "good_morning"})

    async_call_mock.assert_awaited_once()
    assert async_call_mock.await_args.kwargs["service"] == "good_morning"
    assert "completed successfully" in result["content"][0]["text"]


def _install_forecast_script(hass) -> None:
    hass.data["script"] = SimpleNamespace(
        get_entity=lambda entity_id: SimpleNamespace(
            fields={
                "start_date": {
                    "description": "Forecast start",
                    "required": True,
                    "selector": {"datetime": {}},
                },
                "forecast_type": {
                    "required": True,
                    "selector": {"select": {"options": ["hourly", "daily"]}},
                },
                "units": {"required": False},
            }
        )
        if entity_id == "script.detailed_weather_forecast"
        else None
    )


@pytest.mark.asyncio
async def test_run_script_reports_missing_required_fields_with_schema(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A call missing required fields returns the schema instead of running."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: True
    )
    _install_forecast_script(hass)

    result = await server.tool_run_script(
        {
            "script_id": "script.detailed_weather_forecast",
            "variables": {"start_date": "2026-01-01 00:00:00"},
        }
    )

    async_call_mock.assert_not_awaited()
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "Missing required script field(s): forecast_type." in text
    assert "run_script variables" in text
    assert result["script_fields"]["forecast_type"] == {
        "required": True,
        "selector": {"type": "select", "options": ["hourly", "daily"]},
    }


@pytest.mark.asyncio
async def test_run_script_failure_includes_field_schema(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A script failure should tell the model which fields the script takes."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(side_effect=ValueError("bad date"))
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: True
    )
    _install_forecast_script(hass)

    result = await server.tool_run_script(
        {
            "script_id": "detailed_weather_forecast",
            "variables": {"start_date": "soon", "forecast_type": "daily"},
        }
    )

    async_call_mock.assert_awaited_once()
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "Script execution failed" in text
    assert "Earlier script steps may already have run" in text
    assert "and retry" not in text
    assert set(result["script_fields"]) == {"start_date", "forecast_type", "units"}


@pytest.mark.asyncio
async def test_run_script_with_required_fields_runs(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Supplying every required field runs the script with those variables."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: True
    )
    _install_forecast_script(hass)
    variables = {"start_date": "2026-01-01 00:00:00", "forecast_type": "daily"}

    result = await server.tool_run_script(
        {"script_id": "detailed_weather_forecast", "variables": variables}
    )

    assert async_call_mock.await_args.kwargs["service_data"] == variables
    assert result["response"] == {"ok": True}


@pytest.mark.asyncio
async def test_run_script_parses_json_string_variables_and_allows_empty_text(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A JSON-encoded variables string is used; an empty string is a real value."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: True
    )
    _install_forecast_script(hass)

    await server.tool_run_script(
        {
            "script_id": "detailed_weather_forecast",
            "variables": '{"start_date": "", "forecast_type": "daily"}',
        }
    )

    assert async_call_mock.await_args.kwargs["service_data"] == {
        "start_date": "",
        "forecast_type": "daily",
    }


@pytest.mark.asyncio
async def test_run_script_rejects_non_object_variables(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Malformed variables must not silently run the script with no inputs."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: True
    )

    result = await server.tool_run_script(
        {"script_id": "script.any", "variables": "start_date=tomorrow"}
    )

    async_call_mock.assert_not_awaited()
    assert result["isError"] is True
    assert "must be an object" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_run_script_calls_service_registered_under_unique_id(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A renamed script entity dispatches to its config key's service."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: True
    )
    hass.services.async_register("script", "original_key", lambda call: None)
    hass.data["script"] = SimpleNamespace(
        get_entity=lambda entity_id: SimpleNamespace(fields={}, unique_id="original_key")
        if entity_id == "script.renamed_forecast"
        else None
    )

    await server.tool_run_script({"script_id": "script.renamed_forecast"})

    assert async_call_mock.await_args.kwargs["service"] == "original_key"


def test_general_discovery_line_names_script_fields(
    hass, profile_entry_factory
) -> None:
    """Discovery lines tell the model which script fields to pass."""
    server = MCPServer(hass, 8099, profile_entry_factory())

    line = server._format_general_discovery_entity(
        {
            "entity_id": "script.detailed_weather_forecast",
            "name": "Detailed Weather Forecast",
            "state": "off",
            "script_fields": ["start_date", "units"],
            "required_script_fields": ["start_date"],
        }
    )

    assert "Script fields: start_date*, units (* required;" in line
    assert "get_entity_details" in line


@pytest.mark.asyncio
async def test_run_automation_blocked_when_not_exposed(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """run_automation must refuse an automation not exposed to conversation."""
    server = MCPServer(hass, 8099, profile_entry_factory())
    async_call_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(type(hass.services), "async_call", async_call_mock)
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args, **kwargs: False
    )

    result = await server.tool_run_automation({"automation_id": "secret_routine"})

    assert "not exposed" in result["content"][0]["text"]
    async_call_mock.assert_not_awaited()


@pytest.mark.parametrize("exposed", [True, False])
async def test_flat_action_target_keeps_exposure_checks(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, exposed
):
    """The shorthand must use the same target resolution as nested entity IDs."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set("light.example_lamp", "on")
    monkeypatch.setattr(mcp_server_module, "async_should_expose", lambda *args: exposed)
    calls = []

    async def turn_on(call):
        calls.append(call.data)

    hass.services.async_register("light", "turn_on", turn_on)
    result = await server.tool_perform_action({
        "domain": "light", "action": "turn_on", "entity_id": "light.example_lamp",
    })
    if exposed:
        assert calls == [{"entity_id": ["light.example_lamp"]}]
    else:
        assert calls == []
        assert "expos" in str(result).lower()


async def test_conflicting_flat_and_nested_targets_are_rejected(
    hass, profile_entry_factory, system_entry_factory
):
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    result = await server.tool_perform_action({
        "domain": "light", "action": "turn_on", "entity_id": "light.example_lamp",
        "target": {"entity_id": "light.other_lamp"},
    })
    assert result["isError"] is True
    assert "not both" in result["content"][0]["text"]


@pytest.mark.parametrize("target_args", [
    {"entity_id": None, "target": {"entity_id": "light.example_lamp"}},
    {"entity_id": "", "target": {"entity_id": "light.example_lamp"}},
    {"entity_id": [], "target": {"entity_id": "light.example_lamp"}},
    {"entity_id": "light.example_lamp", "target": {}},
    {"entity_id": "light.example_lamp", "target": None},
])
async def test_empty_target_placeholder_does_not_conflict(
    hass, profile_entry_factory, monkeypatch, target_args
):
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set("light.example_lamp", "on")
    monkeypatch.setattr(mcp_server_module, "async_should_expose", lambda *args: True)
    calls = []

    async def turn_on(call):
        calls.append(call.data)

    hass.services.async_register("light", "turn_on", turn_on)
    await server.tool_perform_action({"domain": "light", "action": "turn_on", **target_args})
    assert calls == [{"entity_id": ["light.example_lamp"]}]


async def test_actual_tool_schemas_are_compatible_with_anthropic(hass, profile_entry_factory):
    from custom_components.mcp_assist.llm_providers import build_provider_settings, create_llm_provider
    from custom_components.mcp_assist.tool_schema import convert_mcp_tools_to_llm_tools

    entry = profile_entry_factory(data={"server_type": "anthropic"})
    server = MCPServer(hass, 8099, entry)
    tools = convert_mcp_tools_to_llm_tools(await server._get_tools_list())
    provider = create_llm_provider(build_provider_settings(entry, max_tokens=500, temperature=0.5))
    payload = provider.build_payload([{"role": "user", "content": "Hello"}], tools)
    assert any(tool["name"] == "perform_action" for tool in payload["tools"])
    for tool in payload["tools"]:
        assert not {"anyOf", "allOf", "oneOf"} & tool["input_schema"].keys(), tool["name"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "window",
    [
        {"end_datetime": "not-a-date"},
        {"start_datetime": "2026-01-01T00:00:00+00:00", "end_datetime": "garbage"},
        {"start_datetime": "junk"},
        {
            "start_datetime": "2026-01-02T00:00:00+00:00",
            "end_datetime": "2026-01-01T00:00:00+00:00",
        },
    ],
)
async def test_entity_history_rejects_invalid_time_windows(
    hass, profile_entry_factory, system_entry_factory, window
) -> None:
    """Bad datetimes must return a tool error, not crash or silently query 'now'."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set("sensor.example", "1")
    server._fetch_entity_history_states = AsyncMock(return_value=[])

    result = await server.tool_get_entity_history({"entity_id": "sensor.example", **window})

    assert result["isError"] is True
    assert result["content"][0]["text"].startswith("Error: ")
    server._fetch_entity_history_states.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", ["entity_id", "area_id", "device_id"])
async def test_perform_action_data_cannot_add_targets_beside_target(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, selector
) -> None:
    """Target selectors in data would bypass the exposure-resolved target."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    monkeypatch.setattr(server, "validate_service", lambda *a: "unlock")
    call = AsyncMock()
    monkeypatch.setattr(type(hass.services), "async_call", call)

    result = await server.tool_perform_action(
        {
            "domain": "lock",
            "action": "unlock",
            "target": {"entity_id": "lock.exposed"},
            "data": {selector: "lock.not_exposed"},
        }
    )

    assert result.get("isError") is True
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_perform_action_moves_data_only_selectors_through_exposure_check(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Selectors given only in data are resolved like a target, not passed raw."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set("light.exposed", "on")
    monkeypatch.setattr(
        mcp_server_module,
        "async_should_expose",
        lambda hass_obj, assistant, entity_id: entity_id == "light.exposed",
    )
    monkeypatch.setattr(server, "validate_service", lambda *a: "turn_off")
    call = AsyncMock()
    monkeypatch.setattr(type(hass.services), "async_call", call)

    blocked = await server.tool_perform_action(
        {"domain": "light", "action": "turn_off", "data": {"entity_id": "light.hidden"}}
    )
    assert "light.hidden" in blocked["content"][0]["text"]
    call.assert_not_awaited()

    await server.tool_perform_action(
        {"domain": "light", "action": "turn_off", "data": {"entity_id": "light.exposed"}}
    )
    call.assert_awaited_once()
    assert call.await_args.kwargs["service_data"]["entity_id"] == ["light.exposed"]


@pytest.mark.asyncio
async def test_call_service_with_response_routes_data_selectors_through_target(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """data.entity_id must not reach a response service without exposure checks."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    server._get_response_service_info = AsyncMock(return_value=({}, None))
    server.resolve_target = AsyncMock(side_effect=ValueError("calendar.private is not exposed"))
    call = AsyncMock()
    monkeypatch.setattr(type(hass.services), "async_call", call)

    result = await server.tool_call_service_with_response(
        {
            "domain": "calendar",
            "service": "get_events",
            "data": {"entity_id": "calendar.private", "duration": {"hours": 24}},
        }
    )

    server.resolve_target.assert_awaited_once_with({"entity_id": "calendar.private"})
    assert "not exposed" in result["content"][0]["text"]
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_call_service_with_response_blocks_unexposed_scripts(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """script.<name> response services must honor the same exposure rule as run_script."""
    import custom_components.mcp_assist.tools.packages.response_service.service_calls as calls

    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.services.async_register(
        "script",
        "open_garage",
        AsyncMock(return_value={}),
        supports_response=SupportsResponse.OPTIONAL,
    )
    hass.services.async_register(
        "script",
        "morning_brief",
        AsyncMock(return_value={}),
        supports_response=SupportsResponse.OPTIONAL,
    )
    monkeypatch.setattr(
        calls,
        "async_should_expose",
        lambda hass_obj, assistant, entity_id: entity_id == "script.morning_brief",
    )

    result = await server.tool_call_service_with_response(
        {"domain": "script", "service": "open_garage"}
    )
    catalog = await server._get_response_service_catalog()

    assert "script.open_garage is not exposed" in result["content"][0]["text"]
    assert "open_garage" not in catalog.get("script", {})
    assert "morning_brief" in catalog["script"]


def test_local_image_read_rejects_non_image_files(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, tmp_path
) -> None:
    """Extensionless config files such as .storage/auth must not be read as JPEGs."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    storage = tmp_path / ".storage"
    storage.mkdir()
    (storage / "auth").write_text('{"refresh_token": "example"}')
    (tmp_path / "notes.txt").write_text("hello")
    monkeypatch.setattr(
        hass.config, "path", lambda *parts: str(tmp_path.joinpath(*parts))
    )

    for reference in (".storage/auth", "notes.txt"):
        with pytest.raises(ValueError, match="image file extension"):
            server._load_local_image(reference)


@pytest.mark.asyncio
async def test_image_tools_reject_unexposed_entities(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Camera snapshots and entity pictures require Assist exposure."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    hass.states.async_set("camera.bedroom", "idle")
    hass.states.async_set(
        "person.guest", "home", {"entity_picture": "/local/guest.png"}
    )
    monkeypatch.setattr(
        mcp_server_module, "async_should_expose", lambda *args: False
    )

    with pytest.raises(ValueError, match="not exposed"):
        await server._capture_camera_image("camera.bedroom")
    with pytest.raises(ValueError, match="not exposed"):
        await server._resolve_entity_image("person.guest")


@pytest.mark.asyncio
async def test_tool_get_image_does_not_echo_data_url_payload(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """A data: URL source is summarized, not copied back into the tool result."""
    system_entry_factory()
    server = MCPServer(hass, 8099, profile_entry_factory())
    payload = b"\x89PNG\r\n\x1a\n" + b"x" * 4096
    data_url = "data:image/png;base64," + base64.b64encode(payload).decode()

    result = await server.tool_get_image({"image_url": data_url})

    assert result["isError"] is False
    source = result["structuredContent"]["source"]
    assert source["value"] == f"data URL (image/png, {len(payload)} bytes)"
    text_blocks = [block["text"] for block in result["content"] if block["type"] == "text"]
    assert all("base64," not in text for text in text_blocks)
    assert "base64," not in json.dumps(result["structuredContent"])
