"""Tests for profile-specific tool gating in the conversation agent."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context

from custom_components.mcp_assist import agent as agent_module
from custom_components.mcp_assist.agent import MCPAssistConversationEntity
from custom_components.mcp_assist.llm_providers import ProviderStreamError
from custom_components.mcp_assist.tools.builtin_catalog import (
    load_builtin_tool_toggle_specs,
)
from custom_components.mcp_assist.const import (
    CONF_API_KEY,
    CONF_ENABLE_CALCULATOR_TOOLS,
    CONF_ENABLE_ASSIST_BRIDGE,
    CONF_ENABLE_EXTERNAL_CUSTOM_TOOLS,
    CONF_ENABLE_LLM_API_BRIDGE,
    CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT,
    CONF_INCLUDE_CURRENT_USER,
    CONF_INCLUDE_HOME_LOCATION,
    CONF_INCLUDE_CURRENT_USER_IN_TOOL_CALLS,
    CONF_INCLUDE_HOME_LOCATION_IN_TOOL_CALLS,
    CONF_ENABLE_UNIT_CONVERSION_TOOLS,
    CONF_ENABLE_WEB_SEARCH,
    CONF_HERMES_SESSION_KEY,
    CONF_HERMES_URL,
    CONF_LMSTUDIO_URL,
    CONF_CLEAN_RESPONSES,
    CONF_CONTROL_HA,
    CONF_ENABLE_DEVICE_TOOLS,
    CONF_MAX_HISTORY,
    CONF_CONTEXT_MODE,
    CONF_MAX_ITERATIONS,
    CONF_MCP_BEARER_TOKEN,
    CONF_MAX_TOKENS,
    CONF_MODEL_NAME,
    CONF_OPENAI_API_TRANSPORT,
    CONF_OPENAI_IMAGE_MODEL,
    CONF_PROFILE_NAME,
    CONF_SERVER_TYPE,
    CONF_STATEFUL_SESSION_ID,
    CONF_SYSTEM_PROMPT,
    CONF_SYSTEM_PROMPT_MODE,
    CONF_TECHNICAL_PROMPT,
    CONF_TECHNICAL_PROMPT_MODE,
    CONF_TIMEOUT,
    CONF_PROFILE_ENABLE_ASSIST_BRIDGE,
    CONF_PROFILE_ENABLE_CALCULATOR_TOOLS,
    CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS,
    CONF_PROFILE_ENABLE_LLM_API_BRIDGE,
    CONF_PROFILE_ENABLE_UNIT_CONVERSION_TOOLS,
    CONF_PROFILE_ENABLE_DEVICE_TOOLS,
    CONF_PROFILE_ENABLE_WEB_SEARCH,
    CONF_CHAT_LOG_MODE,
    CONF_DEBUG_MODE,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TECHNICAL_PROMPT,
    DOMAIN,
    CONTEXT_MODE_ADAPTIVE,
    CONTEXT_MODE_LIGHT,
    CONTEXT_MODE_STANDARD,
    DEFAULT_CONTEXT_MODE,
    OPENAI_BASE_URL,
    OPENAI_API_TRANSPORT_RESPONSES,
    PROMPT_MODE_CUSTOM,
    SERVER_TYPE_OLLAMA,
    SERVER_TYPE_OPENAI,
    SERVER_TYPE_ANTHROPIC,
    SERVER_TYPE_HERMES,
)


from custom_components.mcp_assist import tool_schema as tool_schema_module
from custom_components.mcp_assist.tool_schema import (
    ADAPTIVE_TOOL_CATALOG_NAME,
    ADAPTIVE_TOOL_SCHEMA_NAME,
    build_tool_routing_summary,
    match_adaptive_tool_definitions,
    normalize_adaptive_query_terms,
    score_adaptive_tool_match,
    score_adaptive_tool_matches,
)
from custom_components.mcp_assist.tools.packages.recorder.recorder import (
    RECORDER_TOOL_DEFINITIONS,
)

BUILTIN_SPECS = load_builtin_tool_toggle_specs()


def test_openai_agent_exposes_loaded_image_model_snapshot(
    hass, profile_entry_factory
) -> None:
    """Entry option changes cannot masquerade as a reloaded image model."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_MODEL_NAME: "gpt-6-sol",
        },
        options={CONF_OPENAI_IMAGE_MODEL: "gpt-image-2.5-flare"},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    assert agent.image_model == "gpt-image-2.5-flare"
    assert agent.extra_state_attributes == {
        "image_model": "gpt-image-2.5-flare",
        "image_model_available": True,
    }

    hass.config_entries.async_update_entry(
        entry, options={CONF_OPENAI_IMAGE_MODEL: "gpt-image-2.5-sunburst"}
    )
    assert agent.image_model == "gpt-image-2.5-flare"
    assert agent.extra_state_attributes["image_model"] == "gpt-image-2.5-flare"
    assert MCPAssistConversationEntity(hass, entry).image_model == "gpt-image-2.5-sunburst"


def test_unsupported_agent_reports_image_model_unavailable(
    hass, profile_entry_factory
) -> None:
    """A loaded unsupported provider is distinct from an unknown old runtime."""
    agent = MCPAssistConversationEntity(
        hass, profile_entry_factory(data={CONF_SERVER_TYPE: SERVER_TYPE_ANTHROPIC})
    )
    assert agent.image_model is None
    assert agent.extra_state_attributes == {"image_model_available": False}


def _builtin_spec(tool_name: str):
    """Return the built-in spec that declares a tool name."""
    for spec in BUILTIN_SPECS:
        if tool_name in spec.tool_names:
            return spec
    raise AssertionError(f"Missing built-in spec for {tool_name}")


def _tool(name: str) -> dict[str, object]:
    """Build a minimal MCP tool definition."""
    return {
        "name": name,
        "description": name,
        "inputSchema": {"type": "object", "properties": {}},
    }


def test_provider_log_snippet_redacts_and_truncates_details() -> None:
    """Provider details written to logs should be compact and secret-safe."""
    snippet = agent_module._provider_log_snippet(
        'first line\n{"api_key":"secret-value","Authorization":"Bearer sk-leaked-value",'
        '"error":"Incorrect API key: sk-live-secret1234567890",'
        '"details":"API key provided: sk-prose-secret",'
        '"google":"AIzaSyExampleKeyValue1234567890",'
        '"local":"API key: my-local-secret",'
        '"message":"'
        + ("x" * 80)
        + '"}',
        max_chars=120,
    )

    assert "\n" not in snippet
    assert "secret-value" not in snippet
    assert "sk-leaked-value" not in snippet
    assert "sk-live-secret1234567890" not in snippet
    assert "sk-prose-secret" not in snippet
    assert "AIzaSyExampleKeyValue1234567890" not in snippet
    assert "my-local-secret" not in snippet
    assert 'api_key":"[redacted]' in snippet
    assert 'Authorization":"[redacted]' in snippet
    assert "truncated" in snippet


@pytest.mark.asyncio
async def test_hermes_handler_uses_server_managed_client_and_local_history_fallback(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Hermes conversations should bypass the normal MCP tool loop."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_HERMES,
            CONF_HERMES_URL: "http://hermes.example.invalid:8642",
        },
        options={
            CONF_HERMES_SESSION_KEY: "homeassistant",
            CONF_MAX_HISTORY: 2,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    history = [
        {"user": "Oldest", "assistant": "First answer"},
        {"user": "Earlier", "assistant": "Second answer"},
        {"user": "Recent", "assistant": "Latest answer"},
    ]
    monkeypatch.setattr(agent.history, "get_history", lambda conversation_id: history)
    hermes_client = SimpleNamespace(
        send_message=AsyncMock(return_value="Hermes response")
    )
    agent._hermes_client = hermes_client
    build_response = AsyncMock(return_value="conversation-result")
    monkeypatch.setattr(agent, "_build_response_result", build_response)
    user_input = ConversationInput(
        text="Continue",
        context=Context(),
        conversation_id="conversation-1",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=entry.entry_id,
    )

    result = await agent._handle_hermes_message(user_input, "conversation-1")

    assert result == "conversation-result"
    hermes_client.send_message.assert_awaited_once_with(
        "Continue",
        "conversation-1",
        history[-2:],
    )
    build_response.assert_awaited_once_with(
        "Hermes response",
        user_input,
        "conversation-1",
    )


class _FakeAnthropicResponse:
    """Minimal async response for Anthropic API tests."""

    def __init__(self, payload: dict[str, object], status: int = 200) -> None:
        self._payload = payload
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

    async def json(self) -> dict[str, object]:
        return self._payload

    async def text(self) -> str:
        return str(self._payload)


class _FakeAnthropicSession:
    """Minimal aiohttp session that records Anthropic requests."""

    def __init__(self, responses: list[_FakeAnthropicResponse], posts: list[dict]) -> None:
        self._responses = responses
        self._posts = posts

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

    def post(self, url: str, **kwargs):
        self._posts.append({"url": url, **kwargs})
        return self._responses.pop(0)


class _FakeStreamContent:
    """Minimal async byte iterator for streaming response tests."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = [line.encode("utf-8") for line in lines]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._lines:
            raise StopAsyncIteration
        return self._lines.pop(0)


class _FakeStreamingResponse(_FakeAnthropicResponse):
    """Minimal async response with aiohttp-style streaming content."""

    def __init__(
        self,
        lines: list[str] | None = None,
        *,
        payload: dict[str, object] | None = None,
        status: int = 200,
        text: str | None = None,
    ) -> None:
        super().__init__(payload or {}, status=status)
        self.headers = {}
        self.content = _FakeStreamContent(lines or [])
        self._text = text

    async def text(self) -> str:
        if self._text is not None:
            return self._text
        return await super().text()


@pytest.mark.asyncio
async def test_openai_responses_completed_event_drives_streamed_tool_loop(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Tool calls delivered on response.completed should run and retain reasoning."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "o3-mini",
        },
        options={
            CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES,
            CONF_MAX_ITERATIONS: 2,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    agent._streaming_available = True
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "discover_entities",
                        "description": "Find entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        ),
    )
    execute_mock = AsyncMock(
        return_value=[
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "Kitchen light is off.",
            }
        ]
    )
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    first_output = [
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "encrypted_content": "encrypted-reasoning-state",
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "discover_entities",
            "arguments": '{"area":"Kitchen"}',
        },
    ]
    final_output = [
        {
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "Kitchen light is off."}
            ],
        }
    ]
    responses = [
        _FakeStreamingResponse(
            [
                "data: "
                + json.dumps(
                    {
                        "type": "response.completed",
                        "response": {"output": first_output},
                    }
                )
            ]
        ),
        _FakeStreamingResponse(
            [
                'data: {"type":"response.output_text.delta",'
                '"delta":"Kitchen light is off."}',
                "data: "
                + json.dumps(
                    {
                        "type": "response.completed",
                        "response": {"output": final_output},
                    }
                ),
            ]
        ),
    ]
    posts: list[dict] = []

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)

    result = await agent._call_llm_streaming(
        [{"role": "user", "content": "Is the kitchen light on?"}]
    )

    assert result == "Kitchen light is off."
    execute_mock.assert_awaited_once()
    assert len(posts) == 2
    assert all(post["url"] == "https://api.openai.com/v1/responses" for post in posts)
    assert posts[0]["json"]["store"] is False
    assert all(
        post["json"]["include"] == ["reasoning.encrypted_content"]
        for post in posts
    )
    assert posts[1]["json"]["input"][-3:] == [
        *first_output,
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "Kitchen light is off.",
        },
    ]


@pytest.mark.asyncio
async def test_openai_responses_terminal_stream_error_is_not_partial_success(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A terminal SSE failure must not return prior text or retry over HTTP."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-4.1-mini",
        },
        options={
            CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES,
            CONF_MAX_ITERATIONS: 2,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_fallback = AsyncMock(return_value="unexpected fallback")
    monkeypatch.setattr(agent, "_call_llm_http", http_fallback)

    responses = [
        _FakeStreamingResponse(
            [
                'data: {"type":"response.output_text.delta","delta":"Partial"}',
                'data: {"type":"response.failed","response":{"error":'
                '{"message":"generation failed"}}}',
            ]
        )
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, [])

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)

    with pytest.raises(ProviderStreamError, match="Responses stream failed"):
        await agent._call_llm([{"role": "user", "content": "Hello"}])

    http_fallback.assert_not_awaited()


@pytest.mark.asyncio
async def test_openai_responses_stream_requires_terminal_event(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A clean EOF before a terminal event must not return accumulated text."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-4.1-mini",
        },
        options={
            CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES,
            CONF_MAX_ITERATIONS: 2,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    agent._streaming_available = True
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_fallback = AsyncMock(return_value="unexpected fallback")
    monkeypatch.setattr(agent, "_call_llm_http", http_fallback)

    responses = [
        _FakeStreamingResponse(
            ['data: {"type":"response.output_text.delta","delta":"Partial"}']
        )
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, [])

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)

    with pytest.raises(ProviderStreamError, match="ended without a terminal event"):
        await agent._call_llm([{"role": "user", "content": "Hello"}])

    http_fallback.assert_not_awaited()


@pytest.mark.asyncio
async def test_openai_responses_incomplete_tool_call_is_not_executed(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """An incomplete event must not execute even JSON-valid partial tool calls."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-4.1-mini",
        },
        options={
            CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES,
            CONF_MAX_ITERATIONS: 2,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    agent._streaming_available = True
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    execute_mock = AsyncMock()
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)
    http_fallback = AsyncMock(return_value="unexpected fallback")
    monkeypatch.setattr(agent, "_call_llm_http", http_fallback)

    responses = [
        _FakeStreamingResponse(
            [
                "data: "
                + json.dumps(
                    {
                        "type": "response.completed",
                        "response": {
                            "status": "completed",
                            "output": [
                                {
                                    "type": "function_call",
                                    "status": "incomplete",
                                    "call_id": "call_1",
                                    "name": "perform_action",
                                    "arguments": "{}",
                                }
                            ],
                        },
                    }
                )
            ]
        )
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, [])

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)

    with pytest.raises(ProviderStreamError, match="output item with status incomplete"):
        await agent._call_llm([{"role": "user", "content": "Turn off the light"}])

    execute_mock.assert_not_awaited()
    http_fallback.assert_not_awaited()


def test_stream_tool_call_index_normalization_handles_nonzero_offsets() -> None:
    """Streamed tool-call indexes should normalize providers that start above zero."""
    offset = None

    first_index, offset = MCPAssistConversationEntity._normalize_stream_tool_call_index(
        1,
        offset,
    )
    second_index, offset = MCPAssistConversationEntity._normalize_stream_tool_call_index(
        2,
        offset,
    )
    repeated_first_index, offset = (
        MCPAssistConversationEntity._normalize_stream_tool_call_index(1, offset)
    )

    assert first_index == 0
    assert second_index == 1
    assert repeated_first_index == 0
    assert offset == 1


def test_ensure_stream_tool_call_slot_keeps_indexless_calls_distinct() -> None:
    """Ollama-style tool calls without an index must not collapse onto slot 0."""
    Entity = MCPAssistConversationEntity
    current_tool_calls: list = []
    offset = None

    # Two complete tool calls delivered in one delta, neither carrying "index".
    ollama_delta = [
        {"function": {"name": "turn_off", "arguments": {"entity": "light.kitchen"}}},
        {"function": {"name": "turn_off", "arguments": {"entity": "light.living_room"}}},
    ]
    for tc in ollama_delta:
        idx, offset = Entity._ensure_stream_tool_call_slot(tc, current_tool_calls, offset)
        current_tool_calls[idx]["function"] = tc["function"]

    assert len(current_tool_calls) == 2
    assert [c["function"]["arguments"]["entity"] for c in current_tool_calls] == [
        "light.kitchen",
        "light.living_room",
    ]


def test_ensure_stream_tool_call_slot_keeps_indexless_fragments_of_one_call() -> None:
    """Index-less argument fragments for a single call must stay in one slot.

    Some OpenAI-compatible servers omit index and stream one call as an
    id/name fragment followed by argument-only fragments; those continuation
    fragments must not each get a fresh slot.
    """
    Entity = MCPAssistConversationEntity
    current_tool_calls: list = []
    offset = None

    fragments = [
        {"id": "call-1", "function": {"name": "perform_action", "arguments": ""}},
        {"function": {"arguments": '{"entity":'}},
        {"function": {"arguments": ' "light.kitchen"}'}},
    ]
    slots = []
    for tc in fragments:
        idx, offset = Entity._ensure_stream_tool_call_slot(tc, current_tool_calls, offset)
        slots.append(idx)

    assert slots == [0, 0, 0]
    assert len(current_tool_calls) == 1


def test_ensure_stream_tool_call_slot_backfills_sparse_indexes() -> None:
    """A sparse OpenAI-style index (0 then 2) must backfill instead of raising."""
    Entity = MCPAssistConversationEntity
    current_tool_calls: list = []
    offset = None

    for tc in [
        {"index": 0, "function": {"name": "a"}},
        {"index": 2, "function": {"name": "c"}},
    ]:
        idx, offset = Entity._ensure_stream_tool_call_slot(tc, current_tool_calls, offset)
        current_tool_calls[idx]["function"] = tc["function"]

    assert len(current_tool_calls) == 3
    assert current_tool_calls[0]["function"]["name"] == "a"
    assert current_tool_calls[1] == {}  # gap placeholder, dropped by _compact
    assert current_tool_calls[2]["function"]["name"] == "c"


def test_ensure_stream_tool_call_slot_preserves_indexed_streaming() -> None:
    """Indexed deltas for the same call must keep accumulating into one slot."""
    Entity = MCPAssistConversationEntity
    current_tool_calls: list = []
    offset = None

    # OpenAI streams one call as multiple fragments sharing index 0.
    for tc in [{"index": 0}, {"index": 0}, {"index": 0}]:
        idx, offset = Entity._ensure_stream_tool_call_slot(tc, current_tool_calls, offset)

    assert len(current_tool_calls) == 1
    assert idx == 0


def test_toolless_check_preamble_detects_supported_non_english_phrases(
    hass, profile_entry_factory
) -> None:
    """Tool-less retry should not only work for English model preambles."""
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())

    assert agent._is_toolless_check_preamble("Voy a comprobar las luces de arriba.")
    assert agent._is_toolless_check_preamble("Je vais vérifier les lumières.")
    assert agent._is_toolless_check_preamble("確認します。")
    assert agent._is_toolless_check_preamble("سأتحقق من الأضواء.")


def test_compact_streamed_tool_calls_drops_empty_placeholders() -> None:
    """Empty streamed tool-call slots should not be executed."""
    compacted = MCPAssistConversationEntity._compact_streamed_tool_calls(
        [
            {},
            {"id": "call-1", "function": {"name": "get_index"}},
            {},
        ]
    )

    assert compacted == [{"id": "call-1", "function": {"name": "get_index"}}]


def test_partition_valid_tool_calls_rejects_partial_json_arguments() -> None:
    """Malformed streamed tool arguments should be retried, not executed as {}."""
    valid, invalid = MCPAssistConversationEntity._partition_valid_tool_calls(
        [
            {
                "id": "call-1",
                "function": {
                    "name": "discover_entities",
                    "arguments": '{"domain": "light"}',
                },
            },
            {
                "id": "call-2",
                "function": {
                    "name": "discover_entities",
                    "arguments": '{"domain": "light"',
                },
            },
        ]
    )

    assert [call["id"] for call in valid] == ["call-1"]
    assert [call["id"] for call in invalid] == ["call-2"]


def test_profile_tool_enablement_respects_shared_and_profile_settings(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """A profile can only use optional tools when both shared and profile settings allow it."""
    system_entry_factory(
        data={
            CONF_ENABLE_ASSIST_BRIDGE: True,
            CONF_ENABLE_LLM_API_BRIDGE: True,
            CONF_ENABLE_DEVICE_TOOLS: False,
        }
    )
    entry = profile_entry_factory(
        options={
            CONF_PROFILE_ENABLE_ASSIST_BRIDGE: False,
            CONF_PROFILE_ENABLE_LLM_API_BRIDGE: False,
            CONF_PROFILE_ENABLE_DEVICE_TOOLS: True,
        }
    )

    agent = MCPAssistConversationEntity(hass, entry)

    assert agent.assist_bridge_enabled is False
    assert agent.llm_api_bridge_enabled is False
    assert agent.device_tools_enabled is False


def test_unit_conversion_tool_enablement_has_backward_compatible_fallbacks(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Unit conversion should inherit older calculator settings when its own flags are absent."""
    system_entry_factory(
        data={
            CONF_ENABLE_CALCULATOR_TOOLS: True,
            CONF_ENABLE_UNIT_CONVERSION_TOOLS: None,
        }
    )
    entry = profile_entry_factory(
        options={
            CONF_PROFILE_ENABLE_UNIT_CONVERSION_TOOLS: None,
        }
    )

    agent = MCPAssistConversationEntity(hass, entry)

    assert agent._is_tool_enabled_for_profile("convert_unit") is True


def test_profile_tool_filtering_hides_disabled_optional_tools(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Only profile-enabled optional tools should be exposed to the LLM."""
    system_entry_factory(
        data={
            CONF_ENABLE_ASSIST_BRIDGE: True,
            CONF_ENABLE_LLM_API_BRIDGE: True,
            CONF_ENABLE_DEVICE_TOOLS: True,
        }
    )
    entry = profile_entry_factory(
        options={
            CONF_PROFILE_ENABLE_ASSIST_BRIDGE: False,
            CONF_PROFILE_ENABLE_LLM_API_BRIDGE: False,
            CONF_PROFILE_ENABLE_DEVICE_TOOLS: False,
        }
    )

    agent = MCPAssistConversationEntity(hass, entry)
    filtered = agent._filter_mcp_tools_for_profile(
        [
            _tool("discover_entities"),
            _tool("discover_devices"),
            _tool("list_assist_tools"),
            _tool("list_llm_apis"),
        ]
    )

    tool_names = {tool["name"] for tool in filtered}
    assert "discover_entities" in tool_names
    assert "discover_devices" not in tool_names
    assert "list_assist_tools" not in tool_names
    assert "list_llm_apis" not in tool_names


def test_read_only_profile_filters_write_and_unclassified_tools(
    hass, profile_entry_factory
) -> None:
    """Disabling control should advertise only tools declared read-only."""
    entry = profile_entry_factory(options={CONF_CONTROL_HA: False})
    agent = MCPAssistConversationEntity(hass, entry)
    external_read = _tool("sample_status")
    external_read["annotations"] = {"readOnlyHint": True}

    filtered = agent._filter_mcp_tools_for_profile(
        [
            _tool("discover_entities"),
            _tool("perform_action"),
            _tool("run_script"),
            _tool("remember_memory"),
            external_read,
            _tool("sample_command"),
        ]
    )

    assert {tool["name"] for tool in filtered} == {
        "discover_entities",
        "sample_status",
    }


def test_read_only_profile_uses_registered_external_tool_metadata(
    hass, profile_entry_factory
) -> None:
    """A direct authorization check should read current extension metadata."""
    entry = profile_entry_factory(options={CONF_CONTROL_HA: False})
    agent = MCPAssistConversationEntity(hass, entry)
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(
            get_tool_definition=lambda name: {
                "name": name,
                "annotations": {"readOnlyHint": True},
            }
        )
    )

    assert agent._is_tool_enabled_for_profile("sample_status") is True


@pytest.mark.asyncio
async def test_read_only_profile_rejects_write_tool_before_dispatch(
    hass, profile_entry_factory
) -> None:
    """A direct write-tool call should fail before reaching the MCP server."""
    entry = profile_entry_factory(options={CONF_CONTROL_HA: False})
    agent = MCPAssistConversationEntity(hass, entry)

    result = await agent._call_mcp_tool(
        "perform_action",
        {
            "domain": "light",
            "action": "turn_on",
            "target": {"entity_id": "light.test"},
        },
    )

    assert result["isError"] is True
    assert "requires Control Home Assistant" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_read_only_profile_rejects_unclassified_tool_before_dispatch(
    hass, profile_entry_factory
) -> None:
    """Missing effect metadata should fail closed as write-capable."""
    entry = profile_entry_factory(options={CONF_CONTROL_HA: False})
    agent = MCPAssistConversationEntity(hass, entry)

    result = await agent._call_mcp_tool("sample_command", {})

    assert result["isError"] is True
    assert "requires Control Home Assistant" in result["content"][0]["text"]


def test_light_context_mode_advertises_core_profile_tools(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Light context mode should keep the LLM-facing tool schema small."""
    system_entry_factory(
        data={
            CONF_ENABLE_DEVICE_TOOLS: True,
            CONF_ENABLE_WEB_SEARCH: True,
        }
    )
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT})

    agent = MCPAssistConversationEntity(hass, entry)
    filtered = agent._filter_mcp_tools_for_profile(
        [
            _tool("discover_entities"),
            _tool("get_entity_details"),
            _tool("perform_action"),
            _tool("discover_devices"),
            _tool("get_device_details"),
            _tool("get_weather_forecast"),
            _tool("get_entity_history"),
            _tool("search"),
            _tool("sample_custom_tool"),
        ]
    )

    tool_names = {tool["name"] for tool in filtered}
    assert tool_names == {
        "discover_entities",
        "get_entity_details",
        "perform_action",
        "discover_devices",
        "get_device_details",
    }


def test_adaptive_context_mode_advertises_core_and_meta_tools(
    hass, profile_entry_factory
) -> None:
    """Adaptive context should start small and add selected schemas on demand."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [
        _tool("discover_entities"),
        _tool("get_entity_details"),
        _tool("perform_action"),
        _tool("sample_custom_tool"),
    ]

    advertised = agent._build_llm_tools_for_context(tools)
    advertised_names = {tool["function"]["name"] for tool in advertised}

    assert "discover_entities" in advertised_names
    assert "perform_action" in advertised_names
    assert ADAPTIVE_TOOL_CATALOG_NAME in advertised_names
    assert ADAPTIVE_TOOL_SCHEMA_NAME in advertised_names
    assert "sample_custom_tool" not in advertised_names

    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(
        frozenset({"sample_custom_tool"})
    )
    try:
        advertised = agent._build_llm_tools_for_context(tools)
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    advertised_names = {tool["function"]["name"] for tool in advertised}
    assert "sample_custom_tool" in advertised_names


def test_profile_tool_filtering_can_hide_convert_unit_without_hiding_add(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Profiles should still be able to disable unit conversion independently of math tools."""
    system_entry_factory(
        data={
            CONF_ENABLE_CALCULATOR_TOOLS: True,
            CONF_ENABLE_UNIT_CONVERSION_TOOLS: True,
        }
    )
    entry = profile_entry_factory(
        options={
            CONF_PROFILE_ENABLE_CALCULATOR_TOOLS: True,
            CONF_PROFILE_ENABLE_UNIT_CONVERSION_TOOLS: False,
        }
    )

    agent = MCPAssistConversationEntity(hass, entry)
    filtered = agent._filter_mcp_tools_for_profile(
        [
            _tool("add"),
            _tool("convert_unit"),
        ]
    )

    tool_names = {tool["name"] for tool in filtered}
    assert "add" in tool_names
    assert "convert_unit" not in tool_names


def test_profile_tool_filtering_hides_web_search_tools_for_disabled_profile(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Profiles should still be able to hide search and read_url together."""
    system_entry_factory(
        data={
            CONF_ENABLE_WEB_SEARCH: True,
        }
    )
    entry = profile_entry_factory(
        options={
            CONF_PROFILE_ENABLE_WEB_SEARCH: False,
        }
    )

    agent = MCPAssistConversationEntity(hass, entry)
    filtered = agent._filter_mcp_tools_for_profile(
        [
            _tool("search"),
            _tool("read_url"),
            _tool("discover_entities"),
        ]
    )

    tool_names = {tool["name"] for tool in filtered}
    assert "discover_entities" in tool_names
    assert "search" not in tool_names
    assert "read_url" not in tool_names


def test_optional_technical_instructions_include_external_custom_tool_guidance(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Loaded external custom tools should be able to extend prompt guidance."""
    system_entry_factory(data={CONF_ENABLE_EXTERNAL_CUSTOM_TOOLS: True})
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(
            is_external_custom_tool=lambda name: name == "sample_tool_status",
            get_external_prompt_instructions=lambda: "## External Custom Tools\nUse sample_tool_status when asked for custom status."
        )
    )

    instructions = agent._build_optional_technical_instructions("Kitchen")

    assert "External Custom Tools" in instructions
    assert "sample_tool_status" in instructions


def test_optional_technical_instructions_include_built_in_package_guidance(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Built-in packaged tools should contribute prompt guidance through the loader."""
    system_entry_factory(
        data={
            CONF_ENABLE_CALCULATOR_TOOLS: True,
        }
    )
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(
            get_builtin_prompt_instructions=lambda: (
                "## Optional Built-In Tool Packages\n"
                "Use calculator tools for arithmetic questions."
            ),
            get_builtin_toggle_specs=lambda: BUILTIN_SPECS,
        )
    )

    instructions = agent._build_optional_technical_instructions("Kitchen")

    assert "Optional Built-In Tool Packages" in instructions
    assert "calculator tools" in instructions


def test_optional_technical_instructions_require_music_search_before_playback(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Named media should be searched verbatim before a canonical URI is played."""
    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: True})
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())

    instructions = agent._build_optional_technical_instructions("Kitchen")

    assert "search with the user's complete media wording" in instructions
    assert "pass the selected canonical URI to playback" in instructions
    assert "Preserve words in proper media and station names" in instructions
    assert "ask the user to clarify instead of guessing" in instructions


def test_profile_tool_filtering_hides_disabled_external_custom_tools(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """External custom tools should also respect profile-level tool disables."""
    system_entry_factory(data={CONF_ENABLE_EXTERNAL_CUSTOM_TOOLS: True})
    entry = profile_entry_factory(
        options={CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS: False}
    )
    agent = MCPAssistConversationEntity(hass, entry)
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(
            is_external_custom_tool=lambda name: name == "sample_tool_status"
        )
    )

    filtered = agent._filter_mcp_tools_for_profile(
        [
            _tool("discover_entities"),
            _tool("sample_tool_status"),
        ]
    )

    tool_names = {tool["name"] for tool in filtered}
    assert "discover_entities" in tool_names
    assert "sample_tool_status" not in tool_names


def test_optional_technical_instructions_omit_external_custom_tool_guidance_when_disabled(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """External custom tool prompt guidance should disappear when the profile disables it."""
    system_entry_factory(data={CONF_ENABLE_EXTERNAL_CUSTOM_TOOLS: True})
    entry = profile_entry_factory(
        options={CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS: False}
    )
    agent = MCPAssistConversationEntity(hass, entry)
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(
            is_external_custom_tool=lambda name: name == "sample_tool_status",
            get_external_prompt_instructions=lambda: "## External Custom Tools\nUse sample_tool_status when asked for custom status.",
        )
    )

    instructions = agent._build_optional_technical_instructions("Kitchen")

    assert "External Custom Tools" not in instructions
    assert "sample_tool_status" not in instructions


@pytest.mark.asyncio
async def test_adaptive_prompt_uses_compact_tool_loading_guidance(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Adaptive mode should not inline full optional custom-tool instructions."""
    system_entry_factory(data={CONF_ENABLE_EXTERNAL_CUSTOM_TOOLS: True})
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(
            get_external_prompt_instructions=lambda: (
                "## External Custom Tools\nUse sample_tool_status for custom status."
            ),
        )
    )

    prompt = await agent._build_system_prompt_with_context(
        SimpleNamespace(device_id=None)
    )

    assert "Adaptive Tool Loading" in prompt
    assert ADAPTIVE_TOOL_CATALOG_NAME in prompt
    assert ADAPTIVE_TOOL_SCHEMA_NAME in prompt
    assert "focused query and limit: 2" in prompt
    assert "sample_tool_status" not in prompt


def test_profile_tool_filtering_can_disable_search_without_hiding_read_url(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Built-in packaged tools should be independently gateable per profile."""
    system_entry_factory(
        data={
            "enable_search_tool": True,
            "enable_read_url_tool": True,
        }
    )
    entry = profile_entry_factory(
        options={
            "profile_enable_search_tool": False,
            "profile_enable_read_url_tool": True,
        }
    )
    agent = MCPAssistConversationEntity(hass, entry)
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(
            get_builtin_toggle_spec=lambda name: _builtin_spec(name),
            get_builtin_toggle_specs=lambda: BUILTIN_SPECS,
        )
    )

    filtered = agent._filter_mcp_tools_for_profile(
        [
            _tool("search"),
            _tool("read_url"),
        ]
    )

    tool_names = {tool["name"] for tool in filtered}
    assert "search" not in tool_names
    assert "read_url" in tool_names


@pytest.mark.asyncio
async def test_profile_disabled_tool_is_rejected_before_mcp_call(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Direct tool calls should also fail closed when the profile disabled that family."""
    system_entry_factory(data={CONF_ENABLE_ASSIST_BRIDGE: True})
    entry = profile_entry_factory(options={CONF_PROFILE_ENABLE_ASSIST_BRIDGE: False})

    agent = MCPAssistConversationEntity(hass, entry)
    result = await agent._call_mcp_tool("list_assist_tools", {})

    assert result["isError"] is True
    assert "disabled for this profile" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_profile_disabled_unit_conversion_is_rejected_before_mcp_call(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Direct MCP calls should still respect the profile unit-conversion toggle."""
    system_entry_factory(
        data={
            CONF_ENABLE_CALCULATOR_TOOLS: True,
            CONF_ENABLE_UNIT_CONVERSION_TOOLS: True,
        }
    )
    entry = profile_entry_factory(
        options={
            CONF_PROFILE_ENABLE_CALCULATOR_TOOLS: True,
            CONF_PROFILE_ENABLE_UNIT_CONVERSION_TOOLS: False,
        }
    )

    agent = MCPAssistConversationEntity(hass, entry)
    result = await agent._call_mcp_tool("convert_unit", {"value": 1, "from_unit": "m", "to_unit": "ft"})

    assert result["isError"] is True
    assert "disabled for this profile" in result["content"][0]["text"]


def test_build_messages_respects_configured_max_history(
    hass, profile_entry_factory
) -> None:
    """Conversation message building should honor the configured history limit."""
    entry = profile_entry_factory(options={CONF_MAX_HISTORY: 2})
    agent = MCPAssistConversationEntity(hass, entry)

    history = [
        {"user": "u1", "assistant": "a1"},
        {"user": "u2", "assistant": "a2"},
        {"user": "u3", "assistant": "a3"},
        {"user": "u4", "assistant": "a4"},
    ]

    messages = agent._build_messages("system", "current", history)

    assert messages == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
        {"role": "user", "content": "u4"},
        {"role": "assistant", "content": "a4"},
        {"role": "user", "content": "current"},
    ]


def test_build_messages_includes_compact_tool_history_context(
    hass, profile_entry_factory
) -> None:
    """Follow-up turns should retain compact MCP target/action context."""
    entry = profile_entry_factory(options={CONF_MAX_HISTORY: 2})
    agent = MCPAssistConversationEntity(hass, entry)
    history = [
        {
            "user": "Are any kitchen lights on?",
            "assistant": "The kitchen pendant is on.",
            "actions": [
                {
                    "type": "mcp_tool",
                    "tool": "discover_entities",
                    "status": "ok",
                    "arguments": {
                        "area": "Kitchen",
                        "domain": "light",
                        "state": "on",
                    },
                }
            ],
        }
    ]

    messages = agent._build_messages("system", "turn it off", history)

    assert messages[2]["role"] == "assistant"
    assert "The kitchen pendant is on." in messages[2]["content"]
    assert "Tool context: discover_entities(area=Kitchen, domain=light, state=on)" in (
        messages[2]["content"]
    )


def test_tool_history_summary_marks_error_result_status(
    hass, profile_entry_factory
) -> None:
    """MCP failure result dictionaries should not be summarized as successful."""
    entry = profile_entry_factory(options={CONF_MAX_HISTORY: 2})
    agent = MCPAssistConversationEntity(hass, entry)
    summaries: list[dict[str, object]] = []
    token = agent_module._REQUEST_TOOL_HISTORY_SUMMARIES.set(summaries)

    try:
        agent._record_tool_history_summary(
            "perform_action",
            {"entity_id": "light.kitchen"},
            {"error": "Service call failed"},
        )
    finally:
        agent_module._REQUEST_TOOL_HISTORY_SUMMARIES.reset(token)

    assert summaries[0]["status"] == "error"
    assert "status=error" in agent._format_history_tool_context(summaries)


def test_build_messages_supports_zero_history(
    hass, profile_entry_factory
) -> None:
    """A zero history limit should omit prior turns entirely."""
    entry = profile_entry_factory(options={CONF_MAX_HISTORY: 0})
    agent = MCPAssistConversationEntity(hass, entry)

    history = [{"user": "u1", "assistant": "a1"}]

    messages = agent._build_messages("system", "current", history)

    assert messages == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "current"},
    ]


def test_message_content_char_count_handles_provider_blocks(
    hass, profile_entry_factory
) -> None:
    """Prompt metrics should count provider text blocks without schema noise."""
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())

    assert agent._message_content_char_count(
        [
            {"role": "system", "content": "abc"},
            {
                "role": "user",
                "content": [{"type": "text", "text": "hello"}],
            },
            {
                "role": "tool",
                "content": {"type": "tool_result", "content": "result"},
            },
        ]
    ) == 14


def test_initial_payload_metrics_log_size_without_content(
    hass, profile_entry_factory, caplog
) -> None:
    """Debug metrics should help size first prompts without leaking prompt text."""
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())
    messages = [{"role": "user", "content": "please keep this private"}]
    tools = [
        {
            "type": "function",
            "function": {"name": "discover_entities", "parameters": {}},
        }
    ]
    payload = {"model": "test-model", "messages": messages, "tools": tools}

    with caplog.at_level(logging.DEBUG, logger=agent_module._LOGGER.name):
        agent._log_initial_llm_payload_metrics(
            transport="http",
            iteration=0,
            payload=payload,
            messages=messages,
            tools=tools,
        )
        agent._log_initial_llm_payload_metrics(
            transport="http",
            iteration=1,
            payload=payload,
            messages=messages,
            tools=tools,
        )

    assert caplog.text.count("Initial LLM payload metrics") == 1
    assert "payload_bytes=" in caplog.text
    assert "message_chars=24" in caplog.text
    assert "please keep this private" not in caplog.text


def test_prompt_cache_usage_log_reports_tokens_without_content(
    hass, profile_entry_factory, caplog
) -> None:
    """Prompt cache telemetry should log token counts without prompt contents."""
    entry = profile_entry_factory(
        unique_id="private-profile-name",
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_API_KEY: "sk-test-key",
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_MODEL_NAME: "gpt-5-mini",
            CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    provider = agent._get_llm_provider()

    payload = provider.prepare_payload(
        provider.build_payload(
            [{"role": "user", "content": "please keep this private"}],
            stream=True,
        )
    )

    with caplog.at_level(logging.INFO, logger=agent_module._LOGGER.name):
        agent._log_prompt_cache_usage(
            provider,
            {
                "usage": {
                    "input_tokens": 4096,
                    "input_tokens_details": {"cached_tokens": 2048, "cache_write_tokens": 1024},
                }
            },
            transport="streaming",
            iteration=0,
        )

    assert payload["prompt_cache_key"].startswith("ha-mcp-assist-")
    assert "private-profile-name" not in payload["prompt_cache_key"]
    assert "stream_options" not in payload
    assert "Prompt cache usage" in caplog.text
    assert "input_tokens=4096" in caplog.text
    assert "cached_tokens=2048" in caplog.text
    assert "cache_creation_tokens=1024" in caplog.text
    assert "cache_hit_pct=50.0" in caplog.text
    assert "please keep this private" not in caplog.text


def test_initial_payload_metrics_log_at_info_when_debug_mode_enabled(
    hass, profile_entry_factory, caplog
) -> None:
    """Profile Debug Mode should surface first-payload metrics without DEBUG logs."""
    agent = MCPAssistConversationEntity(
        hass, profile_entry_factory(data={CONF_DEBUG_MODE: True})
    )
    messages = [{"role": "user", "content": "private debug message"}]
    tools = [
        {
            "type": "function",
            "function": {"name": "discover_entities", "parameters": {}},
        }
    ]
    payload = {"model": "test-model", "messages": messages, "tools": tools}

    with caplog.at_level(logging.INFO, logger=agent_module._LOGGER.name):
        agent._log_initial_llm_payload_metrics(
            transport="http",
            iteration=0,
            payload=payload,
            messages=messages,
            tools=tools,
        )

    assert "Initial LLM payload metrics" in caplog.text
    assert "payload_bytes=" in caplog.text
    assert "private debug message" not in caplog.text


def test_build_messages_light_context_caps_history_to_two_turns(
    hass, profile_entry_factory
) -> None:
    """Light context mode should override large history settings with a small cap."""
    entry = profile_entry_factory(
        options={CONF_MAX_HISTORY: 10, CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT}
    )
    agent = MCPAssistConversationEntity(hass, entry)

    history = [
        {"user": "u1", "assistant": "a1"},
        {"user": "u2", "assistant": "a2"},
        {"user": "u3", "assistant": "a3"},
        {"user": "u4", "assistant": "a4"},
    ]

    messages = agent._build_messages("system", "current", history)

    assert messages == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
        {"role": "user", "content": "u4"},
        {"role": "assistant", "content": "a4"},
        {"role": "user", "content": "current"},
    ]


def test_chat_log_mode_defaults_off_and_can_be_enabled(
    hass, profile_entry_factory
) -> None:
    """Persistent chat logging should be opt-in per profile."""
    default_agent = MCPAssistConversationEntity(hass, profile_entry_factory())
    enabled_agent = MCPAssistConversationEntity(
        hass,
        profile_entry_factory(
            unique_id=f"{DOMAIN}_chat_log_profile",
            options={CONF_CHAT_LOG_MODE: True},
        ),
    )

    assert default_agent.chat_log_mode is False
    assert enabled_agent.chat_log_mode is True


def test_context_mode_defaults_to_adaptive_for_unknown_values(
    hass, profile_entry_factory
) -> None:
    """Unknown stored context mode values should fall back to adaptive behavior."""
    default_agent = MCPAssistConversationEntity(hass, profile_entry_factory())
    invalid_agent = MCPAssistConversationEntity(
        hass,
        profile_entry_factory(
            unique_id=f"{DOMAIN}_context_mode_profile",
            options={CONF_CONTEXT_MODE: "unexpected"},
        ),
    )

    assert default_agent.context_mode == DEFAULT_CONTEXT_MODE
    assert default_agent.context_mode == CONTEXT_MODE_ADAPTIVE
    assert invalid_agent.context_mode == DEFAULT_CONTEXT_MODE


def test_ollama_context_error_suggests_light_context_mode(
    hass, profile_entry_factory
) -> None:
    """Ollama context-window errors should point users to the small-context setting."""
    entry = profile_entry_factory(data={CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA})
    agent = MCPAssistConversationEntity(hass, entry)

    message = agent._get_friendly_error_message(
        Exception(
            'ollama API error 400: {"error":"request (12772 tokens) exceed"}'
        )
    )

    assert "Context Mode: Light" in message
    assert "12772 tokens" in message


def test_ollama_token_rate_limit_is_not_reported_as_context_error(
    hass, profile_entry_factory
) -> None:
    """Token-based rate limits should not trigger light-context guidance."""
    entry = profile_entry_factory(data={CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA})
    agent = MCPAssistConversationEntity(hass, entry)

    message = agent._get_friendly_error_message(
        Exception(
            "ollama API error 429: rate limit exceeded: 1000 tokens per minute"
        )
    )

    assert "rate limit" in message
    assert "Context Mode: Light" not in message


@pytest.mark.asyncio
async def test_default_prompt_does_not_fetch_index_unless_requested(
    hass, profile_entry_factory
) -> None:
    """The built-in prompt path should not inline the smart index on every turn."""

    class FailIndexManager:
        async def get_index(self) -> dict[str, object]:
            raise AssertionError("get_index should not be called for default prompts")

    hass.data.setdefault(DOMAIN, {})["index_manager"] = FailIndexManager()
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    prompt = await agent._build_system_prompt_with_context(SimpleNamespace(device_id=None))

    assert "Current area:" not in prompt
    assert "get_index()" in prompt
    assert "## Index" not in prompt


@pytest.mark.asyncio
async def test_default_prompt_includes_current_user_and_home_location_context(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Default prompts should include current HA user and home location when enabled."""
    system_entry_factory(
        data={
            CONF_INCLUDE_CURRENT_USER: True,
            CONF_INCLUDE_HOME_LOCATION: True,
        }
    )
    hass.config.location_name = "Test Home"
    hass.config.latitude = 12.3456
    hass.config.longitude = -65.4321
    monkeypatch.setattr(
        hass.auth,
        "async_get_user",
        AsyncMock(return_value=SimpleNamespace(name="Jason")),
    )
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    prompt = await agent._build_turn_context(
        SimpleNamespace(device_id=None, context=SimpleNamespace(user_id="user-123"))
    )

    assert "Current user: Jason" in prompt
    assert "Home location: Test Home (12.3456, -65.4321)" in prompt


@pytest.mark.asyncio
async def test_default_prompt_omits_optional_identity_context_when_disabled(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Shared privacy settings should allow identity/location prompt context to be omitted."""
    system_entry_factory(
        data={
            CONF_INCLUDE_CURRENT_USER: False,
            CONF_INCLUDE_HOME_LOCATION: False,
        }
    )
    monkeypatch.setattr(
        hass.auth,
        "async_get_user",
        AsyncMock(return_value=SimpleNamespace(name="Jason")),
    )
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    prompt = await agent._build_turn_context(
        SimpleNamespace(device_id=None, context=SimpleNamespace(user_id="user-123"))
    )

    assert "Current user:" not in prompt
    assert "Home location:" not in prompt


@pytest.mark.asyncio
async def test_mcp_tool_call_context_includes_enabled_user_and_home_location(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Tool packages should receive identity/location context when explicitly enabled."""
    system_entry_factory(
        data={
            CONF_INCLUDE_CURRENT_USER: False,
            CONF_INCLUDE_HOME_LOCATION: False,
            CONF_INCLUDE_CURRENT_USER_IN_TOOL_CALLS: True,
            CONF_INCLUDE_HOME_LOCATION_IN_TOOL_CALLS: True,
        }
    )
    hass.config.location_name = "Example Home"
    hass.config.latitude = 12.3456
    hass.config.longitude = -65.4321
    monkeypatch.setattr(
        hass.auth,
        "async_get_user",
        AsyncMock(return_value=SimpleNamespace(name="Jason")),
    )
    entry = profile_entry_factory(data={CONF_PROFILE_NAME: "Kitchen Profile"})
    agent = MCPAssistConversationEntity(hass, entry)

    context = await agent._build_mcp_tool_call_context(
        SimpleNamespace(context=SimpleNamespace(user_id="user-123"))
    )

    assert context["profile_entry_id"] == entry.entry_id
    assert context["profile_name"] == "Kitchen Profile"
    assert context["user_id"] == "user-123"
    assert context["user_name"] == "Jason"
    assert context["home_location"] == "Example Home"
    assert context["home_location_name"] == "Example Home"
    assert context["home_latitude"] == 12.3456
    assert context["home_longitude"] == -65.4321


@pytest.mark.asyncio
async def test_mcp_tool_call_context_omits_disabled_user_and_home_location(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Prompt context settings should not automatically share metadata with tools."""
    system_entry_factory(
        data={
            CONF_INCLUDE_CURRENT_USER: True,
            CONF_INCLUDE_HOME_LOCATION: True,
            CONF_INCLUDE_CURRENT_USER_IN_TOOL_CALLS: False,
            CONF_INCLUDE_HOME_LOCATION_IN_TOOL_CALLS: False,
        }
    )
    hass.config.location_name = "Test Home"
    monkeypatch.setattr(
        hass.auth,
        "async_get_user",
        AsyncMock(return_value=SimpleNamespace(name="Jason")),
    )
    entry = profile_entry_factory(data={CONF_PROFILE_NAME: "Kitchen Profile"})
    agent = MCPAssistConversationEntity(hass, entry)

    context = await agent._build_mcp_tool_call_context(
        SimpleNamespace(context=SimpleNamespace(user_id="user-123"))
    )

    assert context == {
        "profile_entry_id": entry.entry_id,
        "profile_name": "Kitchen Profile",
    }


@pytest.mark.asyncio
async def test_custom_prompt_with_index_placeholder_fetches_index(
    hass, profile_entry_factory
) -> None:
    """Custom prompts that explicitly request {index} should still work."""

    class StubIndexManager:
        async def get_index(self) -> dict[str, object]:
            return {"areas": ["Kitchen"], "domains": {"light": 3}}

    hass.data.setdefault(DOMAIN, {})["index_manager"] = StubIndexManager()
    entry = profile_entry_factory(
        options={
            CONF_TECHNICAL_PROMPT_MODE: PROMPT_MODE_CUSTOM,
            CONF_TECHNICAL_PROMPT: "Index:{index}",
        }
    )
    agent = MCPAssistConversationEntity(hass, entry)

    prompt = await agent._build_system_prompt_with_context(SimpleNamespace(device_id=None))

    assert 'Index:{"areas":["Kitchen"],"domains":{"light":3}}' in prompt


@pytest.mark.asyncio
async def test_jinja_prompt_templates_render_with_context(
    hass,
    profile_entry_factory,
    monkeypatch,
) -> None:
    """Custom prompts should support Jinja while preserving context variables."""

    class StubIndexManager:
        async def get_index(self) -> dict[str, object]:
            return {"areas": ["Kitchen"]}

    hass.data.setdefault(DOMAIN, {})["index_manager"] = StubIndexManager()
    entry = profile_entry_factory(
        options={
            CONF_SYSTEM_PROMPT_MODE: PROMPT_MODE_CUSTOM,
            CONF_SYSTEM_PROMPT: "User={{ current_user }}",
            CONF_TECHNICAL_PROMPT_MODE: PROMPT_MODE_CUSTOM,
            CONF_TECHNICAL_PROMPT: (
                "Area={{ current_area }} Index={{ index }} Legacy={date}"
            ),
        }
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_get_current_user_name",
        AsyncMock(return_value="Jason"),
    )
    monkeypatch.setattr(
        agent,
        "_get_current_area",
        AsyncMock(return_value="Kitchen"),
    )

    prompt = await agent._build_system_prompt_with_context(
        SimpleNamespace(device_id=None)
    )

    assert "User=Jason" in prompt
    assert "Area=Kitchen" in prompt
    assert 'Index={"areas":["Kitchen"]}' in prompt
    assert "Legacy={date}" not in prompt


@pytest.mark.asyncio
async def test_jinja_prompt_templates_detect_variables_in_statements(
    hass,
    profile_entry_factory,
    monkeypatch,
) -> None:
    """Variables referenced only in Jinja statements should still be populated."""
    entry = profile_entry_factory(
        options={
            CONF_SYSTEM_PROMPT_MODE: PROMPT_MODE_CUSTOM,
            CONF_SYSTEM_PROMPT: (
                "{% if current_user == 'Jason' %}Known user{% else %}Unknown user{% endif %}"
            ),
            CONF_TECHNICAL_PROMPT_MODE: PROMPT_MODE_CUSTOM,
            CONF_TECHNICAL_PROMPT: (
                "{% set selected_area = current_area %}Area={{ selected_area }}"
            ),
        }
    )
    agent = MCPAssistConversationEntity(hass, entry)
    get_user = AsyncMock(return_value="Jason")
    get_area = AsyncMock(return_value="Kitchen")
    monkeypatch.setattr(agent, "_get_current_user_name", get_user)
    monkeypatch.setattr(agent, "_get_current_area", get_area)

    prompt = await agent._build_system_prompt_with_context(
        SimpleNamespace(device_id=None)
    )

    assert "Known user" in prompt
    assert "Unknown user" not in prompt
    assert "Area=Kitchen" in prompt
    get_user.assert_awaited_once()
    get_area.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_mcp_tools_uses_short_lived_cache(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Repeated tool fetches with the same profile surface should reuse the cache."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_STANDARD})
    agent = MCPAssistConversationEntity(hass, entry)
    fetch_mock = AsyncMock(return_value=[_tool("discover_entities")])
    monkeypatch.setattr(agent, "_fetch_mcp_tools_from_server", fetch_mock)

    first = await agent._get_mcp_tools()
    second = await agent._get_mcp_tools()

    assert first == second
    fetch_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_mcp_tools_refetches_when_external_custom_tool_signature_changes(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """External custom tool changes should invalidate the profile MCP-tool cache immediately."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_STANDARD})
    agent = MCPAssistConversationEntity(hass, entry)
    state = {"signature": ("v1",)}
    hass.data.setdefault(DOMAIN, {})["shared_mcp_server"] = SimpleNamespace(
        tools=SimpleNamespace(get_cache_signature=lambda: state["signature"])
    )
    fetch_mock = AsyncMock(
        side_effect=[
            [_tool("sample_tool_status")],
            [_tool("sample_tool_history")],
        ]
    )
    monkeypatch.setattr(agent, "_fetch_mcp_tools_from_server", fetch_mock)

    first = await agent._get_mcp_tools()
    state["signature"] = ("v2",)
    second = await agent._get_mcp_tools()

    assert first != second
    assert first[0]["function"]["name"] == "sample_tool_status"
    assert second[0]["function"]["name"] == "sample_tool_history"
    assert fetch_mock.await_count == 2


@pytest.mark.asyncio
async def test_get_mcp_tools_uses_stale_cache_on_refresh_failure(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A transient tools/list failure should fall back to the last cached tool surface."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_STANDARD})
    agent = MCPAssistConversationEntity(hass, entry)
    cached_tools = [_tool("discover_entities")]
    agent._cached_profile_mcp_tools = list(cached_tools)
    agent._cached_profile_mcp_tools_key = agent._build_mcp_tool_cache_key()
    agent._cached_profile_mcp_tools_fetched_at = 0
    monkeypatch.setattr(agent, "_fetch_mcp_tools_from_server", AsyncMock(return_value=None))
    monkeypatch.setattr("custom_components.mcp_assist.agent.time.monotonic", lambda: 9999.0)

    result = await agent._get_mcp_tools()

    assert result == agent._convert_mcp_tools_to_llm_tools(cached_tools)


@pytest.mark.asyncio
async def test_adaptive_meta_tools_catalog_and_load_schemas(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Adaptive meta tools should expose a compact catalog before loading schemas."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    custom_tool = {
        "name": "sample_tool_status",
        "description": "private-schema-marker user-facing description",
        "llmDescription": "Get sample custom status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_details": {
                    "type": "boolean",
                    "description": "private-schema-marker should stay hidden",
                }
            },
        },
        "routingHints": {
            "keywords": ["status", "sample"],
            "preferred_when": "Use when the user asks for custom package health.",
        },
    }
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=[_tool("discover_entities"), custom_tool]),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        catalog_result = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_CATALOG_NAME,
            {"query": "sample"},
        )
        catalog_payload = json.loads(catalog_result["content"][0]["text"])

        assert catalog_payload["tools"][0]["name"] == "sample_tool_status"
        assert catalog_payload["tools"][0]["schema_loaded"] is False
        assert "inputSchema" not in catalog_result["content"][0]["text"]
        assert "private-schema-marker" not in catalog_result["content"][0]["text"]

        load_result = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME,
            {"tool_names": ["sample_tool_status"]},
        )
        load_payload = json.loads(load_result["content"][0]["text"])

        assert load_payload["loaded_tools"][0]["name"] == "sample_tool_status"
        assert load_payload["not_found"] == []
        assert "sample_tool_status" in agent_module._ADAPTIVE_LOADED_TOOL_NAMES.get()
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)


@pytest.mark.asyncio
async def test_adaptive_schema_loader_searches_by_query_without_catalog_call(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A focused schema query loads at most two visible tools directly."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    weather_tools = [
        {
            **_tool("get_weather_forecast"),
            "llmDescription": "Get a weather forecast.",
            "routingHints": {"keywords": ["weather", "forecast"]},
        },
        {
            **_tool("compare_weather_sources"),
            "llmDescription": "Compare weather reports.",
            "routingHints": {"keywords": ["weather", "reports"]},
        },
        {
            **_tool("weather_alerts"),
            "llmDescription": "Find weather alerts.",
            "routingHints": {"keywords": ["weather", "alerts"]},
        },
    ]
    profile_tools = [_tool("discover_entities"), *weather_tools, _tool("unit_convert")]
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=profile_tools),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        result = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME,
            {"query": "weather", "limit": 2},
        )
        payload = json.loads(result["content"][0]["text"])
        loaded_names = {tool["name"] for tool in payload["loaded_tools"]}
        advertised_names = {
            tool["function"]["name"]
            for tool in agent._build_llm_tools_for_context(profile_tools)
        }
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    expected_names = {tool["name"] for tool in weather_tools}
    assert score_adaptive_tool_match(weather_tools[2], "weather") >= 18
    assert len(loaded_names) == 2
    assert loaded_names <= expected_names
    assert loaded_names <= advertised_names
    assert "unit_convert" not in loaded_names


@pytest.mark.asyncio
async def test_adaptive_query_schema_loader_skips_advertised_tools_before_limit(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Focused queries advance beyond existing schemas while named loads stay explicit."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [
        {**_tool(name), "llmDescription": "Get weather forecasts."}
        for name in ("discover_entities", "weather_a", "weather_b", "weather_c")
    ]
    monkeypatch.setattr(agent, "_get_profile_mcp_tools", AsyncMock(return_value=tools))
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset({"weather_a", "weather_b"}))
    try:
        first = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME, {"query": "weather"}
        )
        first_payload = json.loads(first["content"][0]["text"])
        assert [tool["name"] for tool in first_payload["loaded_tools"]] == ["weather_c"]
        repeat = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME, {"query": "weather"}
        )
        repeat_payload = json.loads(repeat["content"][0]["text"])
        assert repeat_payload["loaded_tools"] == []
        assert "No additional schemas matched" in repeat_payload["next_step"]
        named = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME, {"tool_names": ["weather_a"]}
        )
        named_payload = json.loads(named["content"][0]["text"])
        assert [tool["name"] for tool in named_payload["loaded_tools"]] == ["weather_a"]
        catalog = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_CATALOG_NAME, {"query": "weather"}
        )
        entries = json.loads(catalog["content"][0]["text"])["tools"]
        assert {tool["name"] for tool in entries} == {tool["name"] for tool in tools}
        assert all(tool["schema_loaded"] for tool in entries)
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)


@pytest.mark.asyncio
async def test_adaptive_queries_reach_all_visible_schemas_and_preserve_full_mode(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Compact startup does not remove capabilities needed by a deep request."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    optional_names = {f"weather_operation_{index}" for index in range(9)}
    tools = [_tool("discover_entities")] + [
        {**_tool(name), "llmDescription": "Read weather information."}
        for name in sorted(optional_names)
    ]
    monkeypatch.setattr(agent, "_get_profile_mcp_tools", AsyncMock(return_value=tools))
    preloaded = frozenset(sorted(optional_names)[:2])
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(preloaded)
    try:
        initial = {
            tool["function"]["name"] for tool in agent._build_llm_tools_for_context(tools)
        }
        assert initial & optional_names == preloaded
        seen = set(preloaded)
        for _ in range(5):
            result = await agent._handle_adaptive_meta_tool(
                ADAPTIVE_TOOL_SCHEMA_NAME, {"query": "weather"}
            )
            payload = json.loads(result["content"][0]["text"])
            loaded = {tool["name"] for tool in payload["loaded_tools"]}
            assert len(loaded) <= 2
            assert not loaded & seen
            seen.update(loaded)
        assert seen == optional_names
        expanded = {
            tool["function"]["name"] for tool in agent._build_llm_tools_for_context(tools)
        }
        assert optional_names <= expanded
        standard_entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_STANDARD})
        standard_agent = MCPAssistConversationEntity(hass, standard_entry)
        standard = {
            tool["function"]["name"]
            for tool in standard_agent._build_llm_tools_for_context(tools)
        }
        assert standard == {tool["name"] for tool in tools}
        assert standard <= expanded
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)


@pytest.mark.asyncio
async def test_adaptive_explicit_eight_name_load_retains_profile_visibility(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Explicit large batches remain available without loading hidden names."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    names = [f"custom_operation_{index}" for index in range(8)]
    monkeypatch.setattr(
        agent, "_get_profile_mcp_tools", AsyncMock(return_value=[_tool(name) for name in names])
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())
    try:
        result = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME,
            {"tool_names": [*names, "hidden_tool"], "query": "custom operation", "limit": 8},
        )
        payload = json.loads(result["content"][0]["text"])
        assert [tool["name"] for tool in payload["loaded_tools"]] == names
        assert payload["not_found"] == ["hidden_tool"]
        assert agent_module._ADAPTIVE_LOADED_TOOL_NAMES.get() == set(names)
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)


@pytest.mark.parametrize("provided_limit", [None, 8])
@pytest.mark.asyncio
async def test_adaptive_query_schema_loader_caps_at_two(
    hass, profile_entry_factory, monkeypatch, provided_limit
) -> None:
    """Query-based schema loading stays capped at two with default or larger limit."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    weather_tools = [
        {
            **_tool("get_weather_forecast"),
            "llmDescription": "Get a weather forecast.",
            "routingHints": {"keywords": ["weather", "forecast"]},
        },
        {
            **_tool("compare_weather_sources"),
            "llmDescription": "Compare weather reports.",
            "routingHints": {"keywords": ["weather", "reports"]},
        },
        {
            **_tool("weather_alerts"),
            "llmDescription": "Find weather alerts.",
            "routingHints": {"keywords": ["weather", "alerts"]},
        },
    ]
    profile_tools = [_tool("discover_entities"), *weather_tools]
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=profile_tools),
    )
    arguments = {"query": "weather"}
    if provided_limit is not None:
        arguments["limit"] = provided_limit
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        result = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME,
            arguments,
        )
        payload = json.loads(result["content"][0]["text"])
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    assert len(payload["loaded_tools"]) == 2
    assert len(payload["loaded_tools"]) < len(weather_tools)


@pytest.mark.asyncio
async def test_adaptive_schema_loader_keeps_explicit_three_name_batch(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """An explicit name batch can load three schemas even when it includes a query."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    weather_tools = [
        {
            **_tool("get_weather_forecast"),
            "llmDescription": "Get a weather forecast.",
            "routingHints": {"keywords": ["weather", "forecast"]},
        },
        {
            **_tool("compare_weather_sources"),
            "llmDescription": "Compare weather reports.",
            "routingHints": {"keywords": ["weather", "reports"]},
        },
        {
            **_tool("weather_alerts"),
            "llmDescription": "Find weather alerts.",
            "routingHints": {"keywords": ["weather", "alerts"]},
        },
    ]
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=[_tool("discover_entities"), *weather_tools]),
    )
    requested_names = [tool["name"] for tool in weather_tools]
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        result = await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME,
            {"tool_names": requested_names, "query": "weather", "limit": 3},
        )
        payload = json.loads(result["content"][0]["text"])
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    assert [tool["name"] for tool in payload["loaded_tools"]] == requested_names


@pytest.mark.asyncio
async def test_adaptive_schema_load_survives_execute_tool_calls(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Schema loads should update the next advertised tool surface."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [
        _tool("discover_entities"),
        _tool("sample_tool_status"),
    ]
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=tools),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        await agent._execute_tool_calls(
            [
                {
                    "id": "load-1",
                    "function": {
                        "name": ADAPTIVE_TOOL_SCHEMA_NAME,
                        "arguments": json.dumps(
                            {"tool_names": ["sample_tool_status"]}
                        ),
                    },
                }
            ]
        )
        advertised = agent._build_llm_tools_for_context(tools)
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    advertised_names = {tool["function"]["name"] for tool in advertised}
    assert "sample_tool_status" in advertised_names


@pytest.mark.asyncio
async def test_adaptive_schema_load_survives_mixed_execute_tool_calls(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Schema loads should remain visible when real tools run concurrently."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("discover_entities"), _tool("sample_tool_status")]
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=tools),
    )
    monkeypatch.setattr(
        agent,
        "_call_mcp_tool",
        AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]}),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        await agent._execute_tool_calls(
            [
                {
                    "id": "call-1",
                    "function": {
                        "name": "discover_entities",
                        "arguments": "{}",
                    },
                },
                {
                    "id": "load-1",
                    "function": {
                        "name": ADAPTIVE_TOOL_SCHEMA_NAME,
                        "arguments": json.dumps(
                            {"tool_names": ["sample_tool_status"]}
                        ),
                    },
                },
            ]
        )
        advertised = agent._build_llm_tools_for_context(tools)
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    advertised_names = {tool["function"]["name"] for tool in advertised}
    assert "sample_tool_status" in advertised_names


@pytest.mark.asyncio
async def test_adaptive_preloads_obvious_optional_tool_from_user_query(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Adaptive mode should avoid extra turns for high-confidence optional tools."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    weather_tool = {
        **_tool("get_weather_forecast"),
        "llmDescription": "Get weather forecast data.",
        "routingHints": {
            "keywords": ["weather", "forecast"],
            "preferred_when": "Use when the user asks about weather.",
        },
    }
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=[_tool("discover_entities"), weather_tool]),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        await agent._prepare_adaptive_tools_for_request(
            "What is the weather tomorrow?"
        )
        loaded_names = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.get()
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    assert "get_weather_forecast" in loaded_names


@pytest.mark.asyncio
async def test_adaptive_preload_prioritizes_exact_tool_name_mentions(
    hass, profile_entry_factory
) -> None:
    """An exact eligible name mention outranks semantic candidates within the cap."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    multiply_tool = {
        **_tool("multiply"),
        "llmDescription": "Multiply two numbers.",
        "routingHints": {"keywords": ["multiplication", "product"]},
    }
    tools = [
        _tool("discover_entities"),
        {
            **_tool("calculate_expression"),
            "llmDescription": "Calculate arithmetic expressions and products.",
            "routingHints": {
                "keywords": ["calculate", "times", "multiply", "arithmetic", "product"]
            },
        },
        multiply_tool,
        {
            **_tool("numeric_summary"),
            "llmDescription": "Summarize numeric calculations and results.",
            "routingHints": {"keywords": ["calculate", "number", "result"]},
        },
    ]
    query = (
        "Use multiply to calculate 247 times 83. Reply with the number only. "
        "Do not change any state."
    )
    assert score_adaptive_tool_match(tools[1], query) > score_adaptive_tool_match(
        multiply_tool, query
    )
    result = agent._select_initial_adaptive_tool_names(tools, query)

    assert "multiply" in result
    assert len(result) == 2


@pytest.mark.asyncio
async def test_adaptive_preload_prioritizes_hyphenated_tool_name(
    hass, profile_entry_factory
) -> None:
    """Hyphenated eligible names stay whole and outrank semantic candidates."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    named_tool = {
        **_tool("weather-forecast"),
        "llmDescription": "Return weather forecast information.",
        "routingHints": {"keywords": ["weather", "forecast"]},
    }
    semantic_tool = {
        **_tool("weather_summary"),
        "llmDescription": (
            "Summarize weather, forecast, temperature, humidity, wind, pressure, "
            "and hourly conditions."
        ),
        "routingHints": {
            "keywords": ["weather", "forecast", "temperature", "humidity", "wind", "pressure", "hourly"]
        },
    }
    query = (
        "Call weather-forecast and include temperature, humidity, wind, pressure, "
        "and hourly conditions."
    )

    assert score_adaptive_tool_match(semantic_tool, query) > score_adaptive_tool_match(
        named_tool, query
    )
    result = agent._select_initial_adaptive_tool_names(
        [_tool("discover_entities"), semantic_tool, named_tool],
        query,
    )

    assert "weather-forecast" in result
    assert len(result) == 2


@pytest.mark.asyncio
async def test_adaptive_preloads_exact_snake_case_name_below_score_threshold(
    hass, profile_entry_factory
) -> None:
    """An exact snake-case tool name can preload when metadata scores poorly."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    named_tool = {
        **_tool("sample_maintenance_status"),
        "llmDescription": "Handle a generic maintenance request.",
        "description": "Return a generic result.",
    }
    tools = [_tool("discover_entities"), named_tool]
    query = (
        "Call sample_maintenance_status with only category assist_readiness. "
        "Do not change any state."
    )

    assert score_adaptive_tool_match(named_tool, query) < 18
    assert agent._select_initial_adaptive_tool_names(tools, query) == {
        "sample_maintenance_status"
    }


def test_adaptive_preload_name_tokens_exclude_negation_urls_and_entity_ids() -> None:
    """Only positive exact tool-name tokens can receive preload priority."""
    for query, excluded_names in (
        ("Use weather, but do not use multiply.", ["multiply"]),
        ("Don't call multiply.", ["multiply"]),
        ("Never multiply.", ["multiply"]),
        ("What is sensor.foo?", ["sensor", "foo"]),
        ("Summarize https://example.com", ["example", "com", "example_com"]),
    ):
        prepared = tool_schema_module._prepare_adaptive_query(query)
        assert all(
            not tool_schema_module._is_adaptive_tool_name_mentioned(prepared, name)
            for name in excluded_names
        )


@pytest.mark.asyncio
async def test_adaptive_preload_skips_negated_exact_tool_name(
    hass, profile_entry_factory
) -> None:
    """A negated exact tool name cannot preload from that same clause."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    multiply_tool = {
        **_tool("multiply"),
        "llmDescription": "Multiply numbers and calculate a product.",
        "routingHints": {"keywords": ["multiply", "calculate", "product"]},
    }
    maintenance_tool = {
        **_tool("sample_maintenance_status"),
        "llmDescription": "Handle a generic maintenance request.",
    }
    semantic_tool = {
        **_tool("calculate_expression"),
        "llmDescription": (
            "Calculate the product from value one and value two. Multiplication "
            "uses the first value and second value. Do not forget to multiply "
            "the values."
        ),
        "routingHints": {
            "keywords": [
                "calculate",
                "product",
                "value",
                "values",
                "one",
                "two",
                "first",
                "second",
                "multiplication",
                "multiply",
                "forget",
            ]
        },
    }
    for query in (
        "Don't call multiply.",
        "Never multiply.",
        "Calculate without multiply.",
        "No multiply.",
        "Do not use sensor.foo or sample_maintenance_status.",
        "Do not use sensor.foo, sample_maintenance_status.",
        "Do not use https://example.com or sample_maintenance_status.",
    ):
        assert agent._select_initial_adaptive_tool_names([multiply_tool], query) == set()
        assert (
            agent._select_initial_adaptive_tool_names([maintenance_tool], query)
            == set()
        )

    positive_idiom_queries = (
        ("Don't forget to multiply; calculate the product from value one and value two",
         "calculate_expression"),
        ("Do not hesitate to call multiply; calculate the product from value one and value two",
         "multiply"),
        ("Do  not hesitate to call multiply; calculate the product from value one and value two",
         "multiply"),
        ("Dont forget to multiply; calculate the product from value one and value two",
         "calculate_expression"),
        ("Never forget to multiply; calculate the product from value one and value two",
         "calculate_expression"),
        ("Never hesitate to call multiply; calculate the product from value one and value two",
         "multiply"),
        ("Not only multiply but also calculate the product from value one and value two",
         "calculate_expression"),
        ("Not just multiply; calculate the product from value one and value two",
         "calculate_expression"),
    )
    for query, preferred_name in positive_idiom_queries:
        assert score_adaptive_tool_match(semantic_tool, query) > score_adaptive_tool_match(
            multiply_tool, query
        )
        result = agent._select_initial_adaptive_tool_names(
            [semantic_tool, multiply_tool],
            query,
            limit=1,
        )
        assert result == {preferred_name}
        candidates = tool_schema_module.rank_adaptive_tool_preloads(
            [semantic_tool, multiply_tool], query, limit=8
        )
        assert "multiply" in {name for _score, name, _tool, _named in candidates}

    for query, tool in (
        ("Don't call forget.", _tool("forget")),
        ("Don't forget to not use multiply.", multiply_tool),
    ):
        assert agent._select_initial_adaptive_tool_names([tool], query) == set()

    for query in (
        "Do not use https://example.com. Then call sample_maintenance_status.",
        "Do not use other_tool but use sample_maintenance_status.",
        "Do not use `other_tool`—call `sample_maintenance_status` instead.",
        "Do not use other_tool: call sample_maintenance_status instead.",
        "Do not use https://example.com: call sample_maintenance_status.",
        "Do not use https://example.com/path: call sample_maintenance_status.",
        "Do not use other_tool - call sample_maintenance_status instead.",
        "Use weather, but not other_tool; call sample_maintenance_status.",
        "Use weather, but not other_tool but use sample_maintenance_status.",
        "Do not use other_tool, call sample_maintenance_status.",
        "Avoid other_tool and call sample_maintenance_status instead.",
        "Avoid other_tool and use sample_maintenance_status instead.",
        "Avoid other_tool and run sample_maintenance_status instead.",
        "Avoid other_tool and invoke sample_maintenance_status instead.",
    ):
        result = agent._select_initial_adaptive_tool_names(
            [maintenance_tool, _tool("other_tool")],
            query,
        )
        assert result == {"sample_maintenance_status"}


@pytest.mark.asyncio
async def test_adaptive_preload_preserves_positive_occurrences_of_negated_names(
    hass, profile_entry_factory
) -> None:
    """A scoped exclusion cannot hide the same tool requested elsewhere."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tool = {**_tool("multiply"), "llmDescription": "Multiply two numbers."}
    for query in (
        "Do not use multiply for floats; call multiply for integers.",
        "Call multiply for integers; do not use multiply for floats.",
        "Avoid multiply for floats and call multiply for integers instead.",
        "Without multiply for floats. Use multiply for integers.",
        "Never multiply floats; never multiply integers. Call multiply for decimals.",
    ):
        assert agent._select_initial_adaptive_tool_names([tool], query) == {"multiply"}
    for query in (
        "Do not use multiply for floats; never multiply integers.",
        "Never multiply floats and do not use multiply for integers.",
    ):
        assert agent._select_initial_adaptive_tool_names([tool], query) == set()


@pytest.mark.asyncio
async def test_adaptive_preload_excludes_tools_after_instead_of(
    hass, profile_entry_factory
) -> None:
    """A rejected alternative cannot displace either requested tool."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool(name) for name in ("add", "subtract", "multiply")]
    assert agent._select_initial_adaptive_tool_names(
        tools, "Use add and subtract instead of multiply."
    ) == {"add", "subtract"}
    assert agent._select_initial_adaptive_tool_names(
        tools, "Use add and subtract rather than multiply."
    ) == {"add", "subtract"}


@pytest.mark.asyncio
async def test_adaptive_preload_keeps_tools_for_positive_avoid_and_except_tasks(
    hass, profile_entry_factory
) -> None:
    """Task descriptions cannot turn a later named tool into an exclusion."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool(name) for name in ("energy_advisor", "python_exception_help")]
    for query, name in (
        ("How can I avoid wasting energy with energy_advisor?", "energy_advisor"),
        ("Avoid using excess energy with energy_advisor.", "energy_advisor"),
        ("Explain an except block using python_exception_help.", "python_exception_help"),
        ("Without delay, call energy_advisor.", "energy_advisor"),
        ("No idea how to use energy_advisor; please call it.", "energy_advisor"),
        ("Don't worry about energy usage; call energy_advisor.", "energy_advisor"),
        ("Not sure about energy_advisor; call it.", "energy_advisor"),
        ("I have no calculator so call energy_advisor.", "energy_advisor"),
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query, limit=1) == {name}
    for query in (
        "Avoid energy_advisor.",
        "Avoid using `energy_advisor`.",
        "Avoid the energy_advisor tool.",
        "Avoid using the tool energy_advisor.",
        "Avoid calling energy_advisor.",
        "Avoid invoking energy_advisor.",
        "Avoid running energy_advisor.",
        "Avoid use of energy_advisor.",
        "Use energy_advisor except python_exception_help.",
        "Use energy_advisor except for 'python_exception_help'.",
        "Use energy_advisor except for the tool python_exception_help.",
    ):
        selected = agent._select_initial_adaptive_tool_names(tools, query)
        assert selected == ({"energy_advisor"} if query.startswith("Use") else set())


@pytest.mark.asyncio
async def test_adaptive_preload_preserves_allowed_negative_exceptions(
    hass, profile_entry_factory
) -> None:
    """An exception to a prohibition permits a tool; positive exclusions still reject it."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool(name) for name in ("multiply", "other_tool")]
    for query in (
        "Do not use any tool except multiply.",
        "Don't use tools except for multiply.",
        "Never call any other tools except multiply.",
        "Do not use anything except multiply.",
        "Do not use other_tool except multiply.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query, limit=1) == {"multiply"}, query
    for query in (
        "Use all tools except multiply.",
        "Use other_tool except for multiply.",
        "I have no calculator; use other_tool except multiply.",
        "Do not use other_tool. Use all tools except multiply.",
    ):
        assert "multiply" not in agent._select_initial_adaptive_tool_names(tools, query)


@pytest.mark.asyncio
async def test_adaptive_preload_excludes_known_alternatives_after_unknown_names(
    hass, profile_entry_factory
) -> None:
    """An unavailable first alternative cannot hide later rejected tools."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("web_search")]
    for query in (
        "Don't use ExampleEngine or web_search.",
        "Do not use ExampleEngine and web_search.",
        "Never call ExampleEngine, the web_search tool.",
        "Don't use ExampleEngine or missing_tool or web_search.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == set(), query
    for query in (
        "Do not use ExampleEngine, call web_search instead.",
        "Do not use ExampleEngine except for web_search.",
        "Don't use ExampleEngine and call web_search instead.",
        "I am not sure whether ExampleEngine or web_search is useful.",
        "Don't worry about ExampleEngine or web_search.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"web_search"}, query


@pytest.mark.asyncio
async def test_adaptive_preload_scans_actionless_exclusion_alternatives(
    hass, profile_entry_factory
) -> None:
    """Unknown list items remain excluded without swallowing uncertainty phrases."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("web_search")]
    for query in (
        "Without ExampleEngine or web_search.",
        "No ExampleEngine or web_search.",
        "Avoid ExampleEngine and web_search.",
        "Instead of ExampleEngine or web_search, use a local answer.",
        "Without ExampleEngine, web_search, or missing_tool.",
        "Without `ExampleEngine` or `web_search`.",
        "No 'ExampleEngine' or \"web_search\".",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == set(), query
    for query in (
        "No idea whether ExampleEngine or web_search can help.",
        "Without knowing whether ExampleEngine or web_search is available, call web_search.",
        "Avoid overheating while checking ExampleEngine or web_search for advice.",
        "Without ExampleEngine, call web_search instead.",
        "No ExampleEngine except for web_search.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"web_search"}, query


@pytest.mark.parametrize(
    "prefix",
    ["can't", "can’t", "cant", "cannot", "could not", "couldn't", "couldn’t", "couldnt",
     "unable to", "not able to"],
)
@pytest.mark.asyncio
async def test_adaptive_preload_excludes_unavailable_tools_and_retains_positive_idioms(
    hass, profile_entry_factory, prefix
) -> None:
    """Inability wording must not crowd requested alternatives out of the preload."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("multiply"), _tool("add"), _tool("subtract")]
    for query in (
        f"I {prefix} use multiply; use add and subtract.",
        f"I {prefix} use MissingEngine or multiply; use add and subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}
    assert agent._select_initial_adaptive_tool_names(
        tools, f"I {prefix} forget to call multiply."
    ) == {"multiply"}


@pytest.mark.parametrize(
    "prefix", ["won't", "won’t", "wont", "will not", "wouldn't", "wouldn’t", "wouldnt",
               "would not", "shouldn't", "shouldn’t", "shouldnt", "should not", "mustn't",
               "mustn’t", "mustnt", "must not", "needn't", "needn’t", "neednt", "need not",
               "mightn't", "mightn’t", "mightnt", "might not", "shan't", "shan’t", "shant",
               "shall not", "may not"]
)
@pytest.mark.asyncio
async def test_adaptive_preload_respects_modal_exclusions_and_positive_context(
    hass, profile_entry_factory, prefix
) -> None:
    """Modal contractions cannot promote a rejected tool over requested alternatives."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool(name) for name in ("multiply", "add", "subtract")]
    for query in (
        f"I {prefix} use multiply; call add and subtract.",
        f"I {prefix} call MissingTool or multiply, so call add and subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}, query
    for query in (
        f"I {prefix} forget to call multiply.",
        f"I {prefix} use any tool except multiply.",
        f"I {prefix} worry about multiply; call multiply.",
    ):
        assert agent._select_initial_adaptive_tool_names(
            tools, query, limit=1
        ) == {"multiply"}, query


@pytest.mark.parametrize(
    "modifier",
    ["ever", "even", "please", "really", "actually", "directly", "explicitly", "deliberately",
     "under any circumstances", "for any reason"],
)
@pytest.mark.asyncio
async def test_adaptive_preload_scans_exclusion_modifiers_without_swallowing_positive_tasks(
    hass, profile_entry_factory, modifier
) -> None:
    """Modifiers cannot hide a rejected name or change a positive idiom's meaning."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("multiply"), _tool("add"), _tool("subtract")]
    for prefix in ("Do not", "Never", "I cannot"):
        query = f"{prefix} {modifier} use multiply; use add and subtract."
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}
    for query in (
        f"Do not {modifier} forget to call multiply.",
        "I am not really sure whether multiply works.",
        "Don't actually worry about multiply.",
        "Avoid overheating by calling multiply.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"multiply"}, query


@pytest.mark.parametrize("connector", ["so", "therefore", "thus", "hence", "then", "instead"])
@pytest.mark.parametrize("action", ["use", "call", "run", "invoke"])
@pytest.mark.asyncio
async def test_adaptive_preload_preserves_causal_positive_continuations(
    hass, profile_entry_factory, connector, action
) -> None:
    """A rejected tool cannot swallow the next requested action in its clause."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("multiply"), _tool("add"), _tool("subtract")]
    for query in (
        f"Do not use multiply, {connector} {action} add and subtract.",
        f"Never use MissingEngine or multiply {connector} {action} add and subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}


@pytest.mark.parametrize(
    "phrase",
    ["don't need", "do not want", "don't require", "do not prefer", "don't need to use",
     "do not want to call"],
)
@pytest.mark.asyncio
async def test_adaptive_preload_respects_requirement_and_preference_exclusions(
    hass, profile_entry_factory, phrase
) -> None:
    """A rejected exact name must not displace semantically requested tools."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [
        _tool("multiply"),
        {**_tool("add"), "llmDescription": "Compute the sum of numbers.",
         "routingHints": {"keywords": ["sum"]}},
        {**_tool("subtract"), "llmDescription": "Compute the difference of numbers.",
         "routingHints": {"keywords": ["difference"]}},
    ]
    for query in (
        f"I {phrase} multiply; calculate the sum and difference.",
        f"I {phrase} MissingEngine or multiply; use add and subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}
    for query in (
        f"I {phrase} an explanation of how multiply works; call multiply.",
        "I don't need to know why, just call multiply.",
    ):
        assert "multiply" in agent._select_initial_adaptive_tool_names(tools, query)


@pytest.mark.parametrize(
    "query",
    ["Why not call multiply to calculate this?", "Why not use multiply instead of add?",
     "Why not just run multiply?", "WHY\nNOT invoke multiply?",
     "Why not call multiply, but don't call add?"],
)
@pytest.mark.asyncio
async def test_adaptive_preload_preserves_positive_why_not_suggestions(
    hass, profile_entry_factory, query
) -> None:
    """Positive suggestions stay eligible while independent exclusions still apply."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("multiply"), _tool("add")]
    assert agent._select_initial_adaptive_tool_names(tools, query) == {"multiply"}
    for negative_query in (
        "I cannot use multiply; why not call add?",
        "Why not avoid multiply and call add?",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, negative_query) == {"add"}


@pytest.mark.parametrize(
    "verb",
    ["exclude", "excluding", "omit", "omitting", "skip", "skipping", "ignore", "ignoring",
     "disregard", "disregarding", "reject", "rejecting", "disallow", "disallowing",
     "forbid", "forbidding", "leave out", "leaving out", "avoid", "avoiding"],
)
@pytest.mark.asyncio
async def test_adaptive_preload_respects_direct_exclusions_and_positive_double_negations(
    hass, profile_entry_factory, verb
) -> None:
    """Explicit rejection cannot consume a slot needed by a requested tool."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool("multiply"), _tool("add"), _tool("subtract")]
    for query in (
        f"Use add and subtract; {verb} multiply.",
        f"{verb} MissingEngine or multiply, so call add and subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}
    for query in (
        "Don't exclude multiply; do not use add or subtract.",
        "Do not ever avoid multiply; omit add and subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"multiply"}, query


@pytest.mark.asyncio
async def test_adaptive_natural_verbs_do_not_displace_specific_semantic_tools(
    hass, profile_entry_factory
) -> None:
    """Ordinary search/add wording cannot turn into unrelated exact-name priority."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [
        _tool("add"), _tool("search"),
        {**_tool("search_music_assistant"), "llmDescription": "Search Music Assistant albums.",
         "routingHints": {"keywords": ["music", "assistant", "album"]}},
        {**_tool("add_music_to_queue"), "llmDescription": "Add Music Assistant albums to the queue.",
         "routingHints": {"keywords": ["music", "assistant", "album", "queue"]}},
    ]
    query = "Search Music Assistant for an album and add it to the queue."
    assert agent._select_initial_adaptive_tool_names(tools, query) == {
        "search_music_assistant", "add_music_to_queue"
    }
    ranked = tool_schema_module.rank_adaptive_tool_preloads(tools, query, limit=8)
    assert all(not named for _score, name, _tool, named in ranked if name in {"add", "search"})


@pytest.mark.parametrize("excluded_name", ["search", "add"])
@pytest.mark.asyncio
async def test_adaptive_ordinary_verbs_cannot_cancel_explicit_tool_exclusions(
    hass, profile_entry_factory, excluded_name
) -> None:
    """An ordinary task verb cannot re-enable a rejected one-word tool."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [
        {**_tool(excluded_name), "llmDescription": "Search Music Assistant albums and add to queue.",
         "routingHints": {"keywords": ["search", "music", "assistant", "album", "add", "queue"]}},
        {**_tool("search_music_assistant"), "llmDescription": "Search Music Assistant albums.",
         "routingHints": {"keywords": ["music", "assistant", "album"]}},
        {**_tool("add_music_to_queue"), "llmDescription": "Add Music Assistant albums to the queue.",
         "routingHints": {"keywords": ["music", "assistant", "album", "queue"]}},
    ]
    query = (
        f"Do not use {excluded_name}; search Music Assistant for an album "
        "and add it to the queue."
    )
    assert agent._select_initial_adaptive_tool_names(tools, query) == {
        "search_music_assistant", "add_music_to_queue"
    }
    for query in (
        f"Do not use {excluded_name} for web content; call {excluded_name} for Music Assistant.",
        f"Do not use {excluded_name} for web content; use `{excluded_name}` for Music Assistant.",
    ):
        assert agent._select_initial_adaptive_tool_names(
            tools, query, limit=1
        ) == {excluded_name}


@pytest.mark.parametrize(
    ("query", "expected"),
    [("Call add and subtract.", {"add", "subtract"}),
     ("Use `add` and `subtract`.", {"add", "subtract"}),
     ("Run the add and subtract tools.", {"add", "subtract"}),
     ("Invoke both add, subtract, and multiply.", {"add", "subtract", "multiply"}),
     ("Execute only add and subtract.", {"add", "subtract"}),
     ("The `add` and `subtract` schemas are useful.", {"add", "subtract"}),
     ("add", {"add"}),
     ("Use get_sum and fetch-forecast.", {"get_sum", "fetch-forecast"})],
)
def test_adaptive_explicit_invocations_and_identifiers_retain_named_priority(query, expected):
    tools = [_tool(name) for name in ("add", "subtract", "multiply", "get_sum", "fetch-forecast")]
    ranked = tool_schema_module.rank_adaptive_tool_preloads(tools, query, limit=8)
    assert {name for _score, name, _tool, named in ranked if named} == expected


def test_adaptive_invocation_priority_still_respects_negative_clauses_and_references():
    tools = [_tool("add"), _tool("subtract"), _tool("get_sum")]
    ranked = tool_schema_module.rank_adaptive_tool_preloads(
        tools, "Don't call `add`; call subtract. Read https://example.invalid/get_sum.", limit=8
    )
    assert {name for _score, name, _tool, named in ranked if named} == {"subtract"}
    assert "add" not in {name for _score, name, _tool, _named in ranked}


def test_adaptive_invocation_lists_have_bounded_work_when_a_name_is_an_action(monkeypatch):
    """An invoked tool named run cannot restart parsing for every list item."""
    original = tool_schema_module.ADAPTIVE_TOOL_NAME_TOKEN_RE
    calls = 0

    class CountedTokens:
        def match(self, *args):
            nonlocal calls
            calls += 1
            return original.match(*args)

        def findall(self, *args):
            return original.findall(*args)

    monkeypatch.setattr(tool_schema_module, "ADAPTIVE_TOOL_NAME_TOKEN_RE", CountedTokens())
    query = "Call " + " and ".join(["run"] * 2000)
    ranked = tool_schema_module.rank_adaptive_tool_preloads([_tool("run")], query)
    assert [name for _score, name, _tool, _named in ranked] == ["run"]
    assert calls < 2100


@pytest.mark.parametrize(
    "verb", ["use", "using", "call", "calling", "run", "running", "invoke", "invoking",
             "execute", "executing", "load", "loading", "preload", "preloading",
             "select", "selecting", "choose", "choosing", "pick", "picking"]
)
@pytest.mark.parametrize("separator", [",", "and", "so", ":", "—"])
@pytest.mark.asyncio
async def test_adaptive_preload_preserves_all_invocation_continuations(
    hass, profile_entry_factory, verb, separator
) -> None:
    """Invocation verbs share the same polarity boundaries and named priority."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool(name) for name in ("multiply", "add", "subtract")]
    query = f"Do not use multiply {separator} {verb} add and subtract."
    assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}
    for query in (
        f"Do not {verb} multiply; call add and subtract.",
        f"Never {verb} MissingTool or multiply; call add and subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}


@pytest.mark.parametrize(
    "verb", ["load", "loading", "preload", "preloading", "select", "selecting",
             "choose", "choosing", "pick", "picking"]
)
@pytest.mark.asyncio
async def test_adaptive_preload_respects_schema_selection_actions(
    hass, profile_entry_factory, verb
) -> None:
    """Rejected schemas cannot displace requested tools in compact context."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    music_names = {"add_music_to_queue", "search_music_assistant"}
    tools = [_tool(name) for name in (*sorted(music_names), "analyze_image")]
    for query in (
        f"Do not {verb} analyze_image; call add_music_to_queue and search_music_assistant.",
        f"Do not {verb} the schemas for analyze_image; call add_music_to_queue and search_music_assistant.",
        f"Don't {verb} MissingTool or analyze_image, {verb} add_music_to_queue and search_music_assistant.",
        f"Do not {verb} the function named analyze_image; call add_music_to_queue and search_music_assistant.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == music_names, query
    math_tools = [_tool(name) for name in ("add", "subtract", "multiply")]
    query = f"{verb} the schemas for add and subtract."
    ranked = tool_schema_module.rank_adaptive_tool_preloads(math_tools, query)
    assert {name for _score, name, _tool, named in ranked if named} == {"add", "subtract"}
    assert agent._select_initial_adaptive_tool_names(
        math_tools, f"Do not {verb} any schema except multiply."
    ) == {"multiply"}


@pytest.mark.parametrize(
    "modifier", ["please", "directly", "quietly", "really", "actually", "please directly",
                 "why not", "why not please"]
)
@pytest.mark.parametrize("separator", [",", "and", "so"])
@pytest.mark.asyncio
async def test_adaptive_preload_preserves_polite_and_modified_positive_continuations(
    hass, profile_entry_factory, modifier, separator
) -> None:
    """Polite wording cannot extend an exclusion over the next requested action."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    music_names = {"add_music_to_queue", "search_music_assistant"}
    tools = [_tool(name) for name in (*sorted(music_names), "analyze_image")]
    query = (
        f"Do not use analyze_image {separator} {modifier} call "
        "add_music_to_queue and search_music_assistant."
    )
    assert agent._select_initial_adaptive_tool_names(tools, query) == music_names


@pytest.mark.parametrize(
    "phrase", ["don't forget to", "do not hesitate to", "never forget to", "won't forget to",
               "can't forget to", "not only", "not just", "just", "I don't forget to",
               "I won't forget to", "I will", "we can", "you should", "don't really forget to"]
)
@pytest.mark.parametrize("separator", [",", "but", "and"])
@pytest.mark.asyncio
async def test_adaptive_preload_preserves_nested_positive_continuations(
    hass, profile_entry_factory, phrase, separator
) -> None:
    """A positive idiom after an exclusion cannot hide newly requested schemas."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [_tool(name) for name in ("multiply", "add", "subtract")]
    query = f"Don't use multiply {separator} {phrase} call add and subtract."
    assert agent._select_initial_adaptive_tool_names(tools, query) == {"add", "subtract"}, query
    for query in (
        f"Don't use multiply {separator} don't forget to not call add; call subtract.",
        f"Don't use multiply {separator} I will not call add; call subtract.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == {"subtract"}, query


@pytest.mark.parametrize("fragment", ["and please ", "and don't really "])
def test_adaptive_modified_continuation_scan_has_bounded_work(monkeypatch, fragment):
    """Long conjunction lists must not restart unbounded modifier scans."""
    original = tool_schema_module.ADAPTIVE_TOOL_NAME_TOKEN_RE
    calls = 0

    class CountedTokens:
        def match(self, *args):
            nonlocal calls
            calls += 1
            return original.match(*args)

        def findall(self, *args):
            return original.findall(*args)

    monkeypatch.setattr(tool_schema_module, "ADAPTIVE_TOOL_NAME_TOKEN_RE", CountedTokens())
    query = "Do not use multiply " + fragment * 2000 + "and please call add and subtract."
    ranked = tool_schema_module.rank_adaptive_tool_preloads(
        [_tool(name) for name in ("multiply", "add", "subtract")], query
    )
    assert {name for _score, name, _tool, _named in ranked} == {"add", "subtract"}
    assert calls < 10000


@pytest.mark.parametrize("phrase", ["anything but", "everything but", "all but"])
@pytest.mark.asyncio
async def test_adaptive_preload_handles_anything_but_exclusions_and_permissions(
    hass, profile_entry_factory, phrase
) -> None:
    """The excluded identifier cannot displace requested music schemas."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    music_names = {"add_music_to_queue", "search_music_assistant"}
    tools = [_tool(name) for name in (*sorted(music_names), "analyze_image")]
    for query in (
        f"Use add_music_to_queue and search_music_assistant, {phrase} analyze_image.",
        f"{phrase} MissingTool or analyze_image; call add_music_to_queue and search_music_assistant.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == music_names
    permission_tools = [_tool("multiply"), _tool("other_tool")]
    for query in (
        f"Do not use {phrase} multiply.",
        f"I don't want {phrase} multiply.",
    ):
        assert agent._select_initial_adaptive_tool_names(
            permission_tools, query, limit=1
        ) == {"multiply"}, query


@pytest.mark.parametrize(
    "phrase", ["with the exception of", "with exception of", "with the exceptions of",
               "other than", "apart from", "save for", "barring"]
)
@pytest.mark.asyncio
async def test_adaptive_preload_handles_exception_phrases_and_permitted_tools(
    hass, profile_entry_factory, phrase
) -> None:
    """Exception wording rejects alternatives but permits exceptions to a prohibition."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    music_names = {"add_music_to_queue", "search_music_assistant"}
    tools = [_tool(name) for name in (*sorted(music_names), "analyze_image")]
    for query in (
        f"Use add_music_to_queue and search_music_assistant, {phrase} analyze_image.",
        f"{phrase} MissingTool or analyze_image; call add_music_to_queue and search_music_assistant.",
    ):
        assert agent._select_initial_adaptive_tool_names(tools, query) == music_names, query
    permission_tools = [_tool("multiply"), _tool("other_tool")]
    for query in (
        f"Do not use any tool {phrase} multiply.",
        f"I don't want any tool {phrase} multiply.",
        f"Do not use MissingTool {phrase} multiply.",
    ):
        assert agent._select_initial_adaptive_tool_names(
            permission_tools, query, limit=1
        ) == {"multiply"}, query
    assert agent._select_initial_adaptive_tool_names(
        permission_tools, f"Use other_tool {phrase} multiply."
    ) == {"other_tool"}


@pytest.mark.asyncio
async def test_adaptive_named_preload_retains_metadata_routing_exclusions(
    hass, profile_entry_factory
) -> None:
    """Named priority cannot bypass a tool's negative routing metadata."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    tool = {
        **_tool("sample_lookup"),
        "routingHints": {"negative_keywords": ["calendar"]},
    }
    assert agent._select_initial_adaptive_tool_names(
        [tool], "Call sample_lookup to answer this calendar question."
    ) == set()


@pytest.mark.parametrize(
    ("query", "expected_names"),
    [("What about that?", {"prior_first", "prior_second"}),
     ("What about fresh_first?", {"fresh_first", "prior_second"}),
     ("What about fresh_first and fresh_second?", {"fresh_first", "fresh_second"}),
     ("What about prior_second?", {"prior_first", "prior_second"}),
     ("What about fresh_first; do not use prior_second?", {"fresh_first", "prior_first"}),
     ("What about fresh_first; not prior_first or prior_second?", {"fresh_first"})],
)
@pytest.mark.asyncio
async def test_adaptive_follow_up_caps_combined_schemas_and_keeps_deep_loading(
    hass, profile_entry_factory, monkeypatch, query, expected_names
) -> None:
    """Current requests and carryover share startup slots, while later loading remains available."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    optional_names = {"prior_first", "prior_second", "fresh_first", "fresh_second"}
    tools = [_tool("discover_entities")] + [_tool(name) for name in sorted(optional_names)]
    history = [{
        "user": "Read prior samples.",
        "assistant": "Done.",
        "actions": [
            {"type": "mcp_tool", "tool": "prior_first", "status": "ok"},
            {"type": "mcp_tool", "tool": "prior_second", "status": "ok"},
        ],
    }]
    monkeypatch.setattr(agent, "_get_profile_mcp_tools", AsyncMock(return_value=tools))
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())
    try:
        await agent._prepare_adaptive_tools_for_request(query, history=history)
        assert agent_module._ADAPTIVE_LOADED_TOOL_NAMES.get() == expected_names
        advertised = {
            tool["function"]["name"] for tool in agent._build_llm_tools_for_context(tools)
        }
        assert advertised & optional_names == expected_names
        assert len(advertised & optional_names) <= 2
        await agent._handle_adaptive_meta_tool(
            ADAPTIVE_TOOL_SCHEMA_NAME, {"tool_names": sorted(optional_names)}
        )
        expanded = {
            tool["function"]["name"] for tool in agent._build_llm_tools_for_context(tools)
        }
        assert expanded & optional_names == optional_names
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)


@pytest.mark.asyncio
async def test_adaptive_retains_last_used_schema_for_same_topic_follow_up(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A short continuation should keep the immediately prior optional schema."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    weather_tool = {
        **_tool("get_weather_forecast"),
        "llmDescription": "Get weather forecast data.",
        "routingHints": {"keywords": ["weather", "forecast"]},
    }
    tools = [
        _tool("discover_entities"),
        weather_tool,
        _tool("search"),
        _tool("read_url"),
    ]
    history = [
        {
            "user": "What is the weather today?",
            "assistant": "It is sunny.",
            "actions": [
                {"type": "mcp_tool", "tool": "search", "status": "ok"},
                {"type": "mcp_tool", "tool": "read_url", "status": "ok"},
                {
                    "type": "mcp_tool",
                    "tool": "get_weather_forecast",
                    "status": "ok",
                },
            ],
        }
    ]
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=tools),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        await agent._prepare_adaptive_tools_for_request(
            "What about tomorrow?",
            history=history,
        )
        loaded_names = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.get()
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    assert loaded_names == {"get_weather_forecast", "read_url"}


@pytest.mark.asyncio
async def test_adaptive_does_not_retain_schema_for_unrelated_follow_up(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """An unrelated next request should not inherit the previous optional schema."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    weather_tool = {
        **_tool("get_weather_forecast"),
        "llmDescription": "Get weather forecast data.",
        "routingHints": {"keywords": ["weather", "forecast"]},
    }
    history = [
        {
            "user": "What is the weather today?",
            "assistant": "It is sunny.",
            "actions": [
                {
                    "type": "mcp_tool",
                    "tool": "get_weather_forecast",
                    "status": "ok",
                }
            ],
        }
    ]
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=[_tool("discover_entities"), weather_tool]),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        await agent._prepare_adaptive_tools_for_request(
            "Play some music",
            history=history,
        )
        loaded_names = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.get()
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    assert loaded_names == set()


@pytest.mark.asyncio
async def test_adaptive_preloads_optional_tool_from_localized_query(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Adaptive query aliases should bridge non-English user text to tool metadata."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_ADAPTIVE})
    agent = MCPAssistConversationEntity(hass, entry)
    weather_tool = {
        **_tool("get_weather_forecast"),
        "llmDescription": "Get weather forecast data.",
        "routingHints": {
            "keywords": ["weather", "forecast"],
            "preferred_when": "Use when the user asks about weather.",
        },
    }
    monkeypatch.setattr(
        agent,
        "_get_profile_mcp_tools",
        AsyncMock(return_value=[_tool("discover_entities"), weather_tool]),
    )
    token = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.set(frozenset())

    try:
        await agent._prepare_adaptive_tools_for_request(
            "¿Qué tiempo hará mañana?"
        )
        loaded_names = agent_module._ADAPTIVE_LOADED_TOOL_NAMES.get()
    finally:
        agent_module._ADAPTIVE_LOADED_TOOL_NAMES.reset(token)

    assert "get_weather_forecast" in loaded_names


def test_adaptive_query_terms_expand_unicode_aliases() -> None:
    """Adaptive query matching should tokenize and expand non-English terms."""
    assert "weather" in normalize_adaptive_query_terms("¿Qué tiempo hará mañana?")
    assert "weather" in normalize_adaptive_query_terms("明天天气怎么样")
    assert "search" in normalize_adaptive_query_terms("buscar en la web")
    assert "access" in normalize_adaptive_query_terms(
        "How many times was the front door opened today?"
    )
    assert "url" in normalize_adaptive_query_terms(
        "Summarize https://example.com"
    )
    assert "url" in normalize_adaptive_query_terms("Summarize example.com")
    assert "url" in normalize_adaptive_query_terms("read example.de")
    assert "url" in normalize_adaptive_query_terms("summarize example.info")
    assert "url" in normalize_adaptive_query_terms("Summarize weather.com")
    assert "url" in normalize_adaptive_query_terms("read light.kitchen")
    assert "url" in normalize_adaptive_query_terms(
        "read www.example.com/docs"
    )
    assert "url" in normalize_adaptive_query_terms(
        "Summarize docs.example.co.uk."
    )
    assert "url" not in normalize_adaptive_query_terms(
        "What is sensor.compressor_power?"
    )
    assert "url" not in normalize_adaptive_query_terms(
        "Show switch.network_status"
    )
    assert "url" not in normalize_adaptive_query_terms(
        "Check sensor.organic_voc"
    )
    assert "url" not in normalize_adaptive_query_terms("Turn on light.kitchen")
    assert "url" not in normalize_adaptive_query_terms("Turn on light.app")
    assert "url" not in normalize_adaptive_query_terms("Show calendar.uk")
    assert "url" not in normalize_adaptive_query_terms("What is sensor.us?")


def test_adaptive_query_terms_match_count_aliases_on_tokens() -> None:
    """Count aliases should not fire when embedded inside unrelated words."""
    terms = normalize_adaptive_query_terms(
        "Review my account discounts; sometimes shipping is delayed."
    )

    assert "history" not in terms
    assert "recorder" not in terms
    assert "count" not in terms
    assert "history" in normalize_adaptive_query_terms(
        "How many times was the front door opened today?"
    )


def test_adaptive_tool_scoring_avoids_substring_false_positives() -> None:
    """Adaptive matching should avoid unrelated tiny substring matches."""
    query = "How many times was the front door opened today?"
    image_tool = {
        "name": "analyze_image",
        "description": "Analyze an image.",
        "inputSchema": {"type": "object", "properties": {}},
    }
    waste_tool = {
        "name": "waste_status",
        "description": "Return upcoming waste collection status.",
        "inputSchema": {"type": "object", "properties": {}},
    }
    access_tool = {
        "name": "home_access_history",
        "llmDescription": "Get lock and door access history or event counts.",
        "description": "Return lock and garage-door access history.",
        "routingHints": {
            "preferred_when": "Door/garage open/close counts and lock access history.",
        },
        "inputSchema": {"type": "object", "properties": {}},
    }

    assert score_adaptive_tool_match(image_tool, query) == 0
    assert score_adaptive_tool_match(waste_tool, query) == 0
    assert score_adaptive_tool_match(access_tool, query) >= 18

    matches = match_adaptive_tool_definitions(
        [image_tool, waste_tool, access_tool],
        query=query,
        limit=3,
    )

    assert [tool["name"] for tool in matches] == ["home_access_history"]


def test_adaptive_preload_processes_repeated_negations_once_per_clause(monkeypatch) -> None:
    """Repeated exclusions cannot rescan the same clause for every negative word."""
    calls = 0
    mask_references = tool_schema_module._mask_adaptive_tool_name_references

    def count_masks(text: str) -> str:
        nonlocal calls
        calls += 1
        return mask_references(text)

    monkeypatch.setattr(tool_schema_module, "_mask_adaptive_tool_name_references", count_masks)
    tools = [
        {"name": "multiply", "llmDescription": "Multiply two numbers."},
        {"name": "get_weather_forecast", "llmDescription": "Read a forecast."},
    ]
    query = "Do not use " + "no " * 1000 + "multiply; call get_weather_forecast."
    ranked = tool_schema_module.rank_adaptive_tool_preloads(tools, query)

    assert [name for _score, name, _tool, _named in ranked] == ["get_weather_forecast"]
    assert calls == 1


@pytest.mark.parametrize("prefix", ["Do not use", "No", "Without", "Avoid"])
def test_adaptive_unknown_alternative_scan_has_bounded_work(monkeypatch, prefix) -> None:
    """Repeated list connectors cannot make exclusion scanning revisit the tail."""
    original = tool_schema_module.ADAPTIVE_TOOL_NAME_TOKEN_RE
    calls = 0

    class CountedTokens:
        def match(self, *args):
            nonlocal calls
            calls += 1
            return original.match(*args)

        def findall(self, *args):
            return original.findall(*args)

    monkeypatch.setattr(tool_schema_module, "ADAPTIVE_TOOL_NAME_TOKEN_RE", CountedTokens())
    tools = [
        {"name": "web_search", "llmDescription": "Search the web."},
        {"name": "weather", "llmDescription": "Read a forecast."},
    ]
    query = prefix + " MissingEngine " + "or " * 2000 + "web_search; call weather."
    ranked = tool_schema_module.rank_adaptive_tool_preloads(tools, query)

    assert [name for _score, name, _tool, _named in ranked] == ["weather"]
    assert calls < 5000


def test_adaptive_batch_scoring_prepares_query_once_and_reuses_no_tool_state(
    monkeypatch,
) -> None:
    """Batch scoring shares query work only within a call and reflects new schemas."""
    tools = [
        {
            "name": "get_weather_forecast",
            "llmDescription": "Get weather forecasts.",
            "description": "Get weather for the requested date.",
            "routingHints": {"keywords": ["weather", "forecast"]},
        },
        {
            "name": "analyze_entity_history",
            "llmDescription": "Analyze entity history and event counts.",
            "description": "Review recorded state changes.",
            "routingHints": {"keywords": ["history", "recorder"]},
        },
        {
            "name": "web_search",
            "llmDescription": "Search the web for pages.",
            "description": "Find information online.",
            "routingHints": {"keywords": ["search", "web"]},
        },
    ]
    queries = (
        "Weather today, but not tomorrow",
        "¿Qué tiempo hará mañana?",
        "What is sensor.compressor_power?",
    )

    for query in queries:
        expected = [score_adaptive_tool_match(tool, query) for tool in tools]
        assert score_adaptive_tool_matches(tools, query) == expected

    calls = 0
    original_normalize = tool_schema_module.normalize_adaptive_query_terms

    def count_normalize(query: str) -> list[str]:
        nonlocal calls
        calls += 1
        return original_normalize(query)

    monkeypatch.setattr(
        tool_schema_module,
        "normalize_adaptive_query_terms",
        count_normalize,
    )
    score_adaptive_tool_matches(tools, "What is the weather tomorrow?")
    assert calls == 2

    tools[0]["name"] = "custom_lookup"
    tools[0]["llmDescription"] = "Look up a generic value."
    tools[0]["description"] = "Return a generic result."
    tools[0]["routingHints"] = {"keywords": ["lookup", "value"]}
    calls = 0
    assert score_adaptive_tool_matches(tools[:1], "What is the weather tomorrow?") == [0]
    assert calls == 2


def test_adaptive_tool_scoring_honors_negative_routing_hints() -> None:
    """Negative clauses should not become positive adaptive match terms."""
    indoor_presence_tool = {
        "name": "indoor_presence",
        "description": "Summarize indoor occupancy sensors.",
        "routingHints": {
            "preferred_when": "Indoor presence, but not outside recognition.",
            "negative_keywords": ["camera"],
        },
        "inputSchema": {"type": "object", "properties": {}},
    }
    outside_recognition_tool = {
        "name": "outside_recognition",
        "description": "Recognize people outside using a camera.",
        "routingHints": {
            "preferred_when": "Outside person recognition and camera questions."
        },
        "inputSchema": {"type": "object", "properties": {}},
    }

    assert score_adaptive_tool_match(indoor_presence_tool, "indoor presence") > 0
    assert score_adaptive_tool_match(indoor_presence_tool, "outside recognition") == 0
    assert score_adaptive_tool_match(indoor_presence_tool, "camera recognition") == 0
    matches = match_adaptive_tool_definitions(
        [indoor_presence_tool, outside_recognition_tool],
        query="Indoor presence, but not outside recognition",
        limit=2,
    )

    assert matches == [indoor_presence_tool]


def test_adaptive_tool_scoring_keeps_value_exclusions_on_matching_tool() -> None:
    """Negated parameter values should not hide the positively matched tool."""
    weather_tool = {
        "name": "get_weather_forecast",
        "description": "Get weather forecasts for today or tomorrow.",
        "routingHints": {"keywords": ["weather", "forecast"]},
        "inputSchema": {"type": "object", "properties": {}},
    }

    for query in (
        "Weather today, but not tomorrow",
        "Weather today, but not forecast for tomorrow",
    ):
        assert score_adaptive_tool_match(weather_tool, query) > 0
        assert match_adaptive_tool_definitions(
            [weather_tool],
            query=query,
            limit=1,
        ) == [weather_tool]


def test_adaptive_tool_scoring_ignores_negative_routing_boilerplate() -> None:
    """Generic avoid_when prose should not become a hard negative keyword."""
    status_tool = {
        "name": "sample_tool_status",
        "description": "Return sample package status.",
        "routingHints": {
            "keywords": ["sample", "status"],
            "avoid_when": "The request needs camera recognition.",
        },
        "inputSchema": {"type": "object", "properties": {}},
    }

    for avoid_hint in (
        "The request needs camera recognition.",
        "Do not use for camera recognition.",
        "Not for camera recognition.",
    ):
        status_tool["routingHints"]["avoid_when"] = avoid_hint
        assert score_adaptive_tool_match(status_tool, "I need sample status") > 0
        assert score_adaptive_tool_match(status_tool, "camera status") > 0
        assert score_adaptive_tool_match(status_tool, "camera recognition") == 0


def test_adaptive_tool_scoring_keeps_supported_avoid_intents_positive() -> None:
    """The verb avoid should stay positive unless it introduces an exclusion."""
    energy_tool = {
        "name": "energy_advisor",
        "description": "Suggest ways to reduce household energy waste.",
        "routingHints": {
            "preferred_when": (
                "Use when the user asks how to avoid wasting energy."
            )
        },
        "inputSchema": {"type": "object", "properties": {}},
    }

    query = "How can I avoid wasting energy?"

    assert score_adaptive_tool_match(energy_tool, query) > 0
    assert match_adaptive_tool_definitions(
        [energy_tool],
        query=query,
        limit=1,
    ) == [energy_tool]

    unused_entity_tool = {
        "name": "find_unused_entities",
        "description": "Find unused entity references in automations.",
        "routingHints": {
            "preferred_when": "Find automations that do not use an entity."
        },
        "inputSchema": {"type": "object", "properties": {}},
    }
    unused_query = "Find automations that do not use an entity"

    assert score_adaptive_tool_match(unused_entity_tool, unused_query) > 0
    assert match_adaptive_tool_definitions(
        [unused_entity_tool],
        query=unused_query,
        limit=1,
    ) == [unused_entity_tool]
    routing_summary = build_tool_routing_summary(unused_entity_tool["routingHints"])
    assert "Use for: Find automations that do not use an entity." in routing_summary
    assert "Avoid for:" not in routing_summary


def test_adaptive_tool_scoring_keeps_exception_intents_positive() -> None:
    """The word except should stay positive unless it introduces an exclusion."""
    exception_tool = {
        "name": "python_exception_help",
        "description": "Explain Python exceptions and handlers.",
        "routingHints": {
            "preferred_when": "Use for questions about Python except blocks."
        },
        "inputSchema": {"type": "object", "properties": {}},
    }

    query = "How do Python except blocks work?"

    assert score_adaptive_tool_match(exception_tool, query) > 0
    assert match_adaptive_tool_definitions(
        [exception_tool],
        query=query,
        limit=1,
    ) == [exception_tool]


def test_adaptive_tool_scoring_matches_present_tense_history_questions() -> None:
    """Present-tense open/close questions should still preload recorder analysis."""
    analyze_tool = next(
        tool
        for tool in RECORDER_TOOL_DEFINITIONS
        if tool["name"] == "analyze_entity_history"
    )

    for query in (
        "Did the front door open today?",
        "Did the garage door close today?",
    ):
        terms = normalize_adaptive_query_terms(query)

        assert "history" in terms
        assert "recorder" in terms
        assert score_adaptive_tool_match(analyze_tool, query) >= 18

    control_terms = normalize_adaptive_query_terms("Open the garage door")

    assert "history" not in control_terms
    assert "recorder" not in control_terms


def test_adaptive_tool_catalog_routes_statistics_questions_to_recorder() -> None:
    """Statistics requests can lazily select the recorder statistics schema."""
    statistics_tool = next(
        tool for tool in RECORDER_TOOL_DEFINITIONS
        if tool["name"] == "get_entity_statistics"
    )

    assert "last_12_months" in statistics_tool["inputSchema"]["properties"]["period"]["enum"]
    assert score_adaptive_tool_match(
        statistics_tool, "What was the energy consumption total last month?"
    ) > 0


def test_adaptive_tool_scoring_avoids_non_plural_s_stems() -> None:
    """Metadata terms like news should not match unrelated singular-looking words."""
    search_tool = {
        "name": "web_search",
        "description": "Search the web for news, pages, and answers.",
        "routingHints": {"keywords": ["search", "news"]},
        "inputSchema": {"type": "object", "properties": {}},
    }
    light_tool = {
        "name": "discover_lights",
        "description": "Find lights and switches.",
        "inputSchema": {"type": "object", "properties": {}},
    }

    assert score_adaptive_tool_match(search_tool, "new thermostat") == 0
    assert score_adaptive_tool_match(light_tool, "light") > 0

    matches = match_adaptive_tool_definitions(
        [search_tool, light_tool],
        query="new thermostat",
        limit=3,
    )

    assert matches == []


def test_adaptive_tool_scoring_prefers_read_url_for_urls() -> None:
    """URL queries should load URL-reading tools, not incidental substring matches."""
    read_tool = {
        "name": "read_url",
        "description": "Read and summarize a web page URL.",
        "inputSchema": {"type": "object", "properties": {}},
    }
    convert_tool = {
        "name": "convert_unit",
        "description": "Convert units of measure.",
        "inputSchema": {"type": "object", "properties": {}},
    }
    security_tool = {
        "name": "home_security_posture",
        "description": "Summarize home security posture.",
        "inputSchema": {"type": "object", "properties": {}},
    }

    matches = match_adaptive_tool_definitions(
        [convert_tool, security_tool, read_tool],
        query="Summarize https://example.com",
        limit=3,
    )

    assert [tool["name"] for tool in matches] == ["read_url"]


def test_adaptive_tool_scoring_prefers_read_url_for_bare_domains() -> None:
    """Bare domain prompts should still surface URL-reading tools."""
    read_tool = {
        "name": "read_url",
        "description": "Read and summarize a web page URL.",
        "inputSchema": {"type": "object", "properties": {}},
    }
    convert_tool = {
        "name": "convert_unit",
        "description": "Convert units of measure.",
        "inputSchema": {"type": "object", "properties": {}},
    }

    for query in (
        "Summarize example.com",
        "read example.de",
        "summarize example.info",
        "Summarize weather.com",
        "read calendar.google.com",
        "read light.kitchen",
    ):
        matches = match_adaptive_tool_definitions(
            [convert_tool, read_tool],
            query=query,
            limit=2,
        )

        assert [tool["name"] for tool in matches] == ["read_url"]


def test_adaptive_tool_scoring_ignores_entity_ids_with_domain_like_prefixes() -> None:
    """HA entity IDs should not trigger URL-reading tools via dotted object IDs."""
    read_tool = {
        "name": "read_url",
        "description": "Read and summarize a web page URL.",
        "inputSchema": {"type": "object", "properties": {}},
    }

    for query in (
        "What is sensor.compressor_power?",
        "Show switch.network_status",
        "Check sensor.organic_voc",
        "Turn on light.kitchen",
        "Turn on light.app",
        "Show calendar.uk",
        "What is sensor.us?",
    ):
        assert score_adaptive_tool_match(read_tool, query) == 0
        assert match_adaptive_tool_definitions([read_tool], query=query, limit=1) == []


def test_adaptive_tool_scoring_ignores_generic_entity_terms_for_optional_tools() -> None:
    """Entity-id lookups should not preload custom tools from generic domain terms."""
    delivery_tool = {
        "name": "morcos_delivery_status",
        "description": "Answer package/mail status from porch/mailbox sensors.",
        "llmDescription": "Package/mail status from sensors/history",
        "routingHints": {
            "preferred_when": "Current package, delivery, porch, or mailbox questions.",
        },
        "inputSchema": {"type": "object", "properties": {}},
    }

    assert (
        score_adaptive_tool_match(
            delivery_tool,
            "What is sensor.compressor_power?",
        )
        == 0
    )
    assert (
        match_adaptive_tool_definitions(
            [delivery_tool],
            query="What is sensor.compressor_power?",
            limit=1,
        )
        == []
    )
    assert score_adaptive_tool_match(delivery_tool, "Any packages today?") > 0


def test_adaptive_tool_scoring_keeps_domain_terms_outside_entity_ids() -> None:
    """Entity references should not suppress explicit domain-tool requests."""
    weather_tool = {
        "name": "get_weather_forecast",
        "description": "Get a Home Assistant weather forecast in one call.",
        "llmDescription": "Get weather forecast data.",
        "routingHints": {
            "keywords": ["weather", "forecast"],
            "preferred_when": "Use when the user asks about weather.",
        },
        "inputSchema": {"type": "object", "properties": {}},
    }

    explicit_weather_query = "What is the weather for sensor.outdoor_temperature?"
    duplicate_entity_term_query = "What is the weather for sensor.weather?"
    entity_only_query = "What is sensor.weather?"

    assert score_adaptive_tool_match(weather_tool, explicit_weather_query) > 0
    assert score_adaptive_tool_match(weather_tool, duplicate_entity_term_query) > 0
    assert (
        match_adaptive_tool_definitions(
            [weather_tool],
            query=explicit_weather_query,
            limit=1,
        )
        == [weather_tool]
    )
    assert (
        match_adaptive_tool_definitions(
            [weather_tool],
            query=duplicate_entity_term_query,
            limit=1,
        )
        == [weather_tool]
    )
    assert score_adaptive_tool_match(weather_tool, entity_only_query) == 0
    assert (
        match_adaptive_tool_definitions(
            [weather_tool],
            query=entity_only_query,
            limit=1,
        )
        == []
    )


def test_adaptive_tool_scoring_keeps_domain_specific_entity_tools() -> None:
    """Entity-id lookups should still match tools named for that entity domain."""
    calendar_tool = {
        "name": "get_calendar_events",
        "description": "Get calendar events for a Home Assistant calendar entity.",
        "llmDescription": "Read events from a calendar entity_id.",
        "inputSchema": {"type": "object", "properties": {}},
    }
    delivery_tool = {
        "name": "morcos_delivery_status",
        "description": "Answer package/mail status from porch/mailbox sensors.",
        "llmDescription": "Package/mail status from sensors/history",
        "inputSchema": {"type": "object", "properties": {}},
    }

    assert score_adaptive_tool_match(
        calendar_tool,
        "What's on calendar.work today?",
    ) > 0
    assert match_adaptive_tool_definitions(
        [delivery_tool, calendar_tool],
        query="What's on calendar.work today?",
        limit=2,
    ) == [calendar_tool]


@pytest.mark.asyncio
async def test_fetch_mcp_tools_sends_shared_bearer_token(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Internal tools/list requests should authenticate when MCP bearer auth is enabled."""
    system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "internal-token-123456"})
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)
    captured: dict[str, object] = {}

    class _FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return {
                "jsonrpc": "2.0",
                "result": {"tools": [_tool("discover_entities")]},
            }

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, *, json, headers=None):
            captured["url"] = url
            captured["payload"] = json
            captured["headers"] = headers
            return _FakeResponse()

    monkeypatch.setattr(
        "custom_components.mcp_assist.agent.aiohttp.ClientSession",
        _FakeSession,
    )

    tools = await agent._fetch_mcp_tools_from_server()

    assert tools is not None
    assert tools[0]["name"] == "discover_entities"
    assert captured["payload"]["method"] == "tools/list"
    assert captured["headers"] == {
        "Authorization": "Bearer internal-token-123456"
    }


def test_compact_tool_result_for_llm_truncates_large_payloads(
    hass, profile_entry_factory
) -> None:
    """Oversized tool results should be trimmed before re-entering the model loop."""
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    large_result = "\n".join(f"line {index}" for index in range(300))
    compacted = agent._compact_tool_result_for_llm(
        "discover_entities", large_result
    )

    assert "Tool result truncated for model context" in compacted
    assert "Use limit/offset paging" in compacted
    assert len(compacted) < len(large_result)


@pytest.mark.asyncio
async def test_tool_budget_final_response_compacts_large_tool_results(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Budget-final prompts should stay compact enough for local models."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_TIMEOUT: 1},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    provider = agent._get_llm_provider()
    large_result = "\n".join(f"entity {index}: downstairs light" for index in range(200))
    messages = [
        {"role": "user", "content": "Are any downstairs lights on?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "discover_entities", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": large_result},
    ]
    posts: list[dict] = []
    responses = [
        _FakeAnthropicResponse(
            {"message": {"role": "assistant", "content": "One downstairs light is on."}}
        )
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    result = await agent._call_llm_final_response_without_tools(
        messages,
        provider,
        transport="streaming_budget_final",
    )

    assert result == "One downstairs light is on."
    assert "tools" not in posts[0]["json"]
    tool_messages = [
        message
        for message in posts[0]["json"]["messages"]
        if message.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    tool_content = tool_messages[0]["content"]
    assert len(tool_content) < len(large_result)
    assert "Tool result truncated for model context" in tool_content
    assert "Use limit/offset paging" in tool_content


@pytest.mark.asyncio
async def test_trigger_tts_is_a_noop(
    hass, profile_entry_factory
) -> None:
    """Interim streaming TTS should simply return without doing extra work."""
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    assert await agent._trigger_tts("Hello there.") is None


def test_convert_mcp_tools_to_llm_tools_compacts_schema(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """The LLM-facing tool schema should drop nonessential verbosity."""
    system_entry_factory(data={CONF_ENABLE_CALCULATOR_TOOLS: True})
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    tools = [
        {
            "name": "discover_entities",
            "description": (
                "Find and list Home Assistant entities by criteria like area, floor, "
                "label, type, domain, device_class, current state, or aliases. "
                "Prefer this for most direct control."
            ),
            "inputSchema": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "properties": {
                    "area": {
                        "type": "string",
                        "description": "Area name or alias to search in. Check get_index() to see available areas.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of entities to return.",
                        "default": 20,
                    },
                    "action": {
                        "type": "string",
                        "description": (
                            "Specific action filter, such as opened, closed, "
                            "locked, or unlocked."
                        ),
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        }
    ]

    compact_tools = agent._convert_mcp_tools_to_llm_tools(tools)
    function = compact_tools[0]["function"]
    parameters = function["parameters"]

    assert function["description"] == "Find and list Home Assistant entities by criteria like area, floor, label, type, domain, device_class, current state, or aliases"
    assert "$schema" not in parameters
    assert "additionalProperties" not in parameters
    assert "required" not in parameters
    assert "description" not in parameters["properties"]["area"]
    assert parameters["properties"]["action"]["description"] == (
        "Specific action filter, such as opened, closed, locked, or unlocked."
    )
    assert "default" not in parameters["properties"]["limit"]


def test_convert_mcp_tools_to_llm_tools_keeps_empty_object_properties(
    hass, profile_entry_factory
) -> None:
    """OpenAI requires object schemas to include properties, even when empty."""
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    tools = [
        {
            "name": "list_music_assistant_instances",
            "description": "List configured Music Assistant instances.",
            "inputSchema": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        }
    ]

    compact_tools = agent._convert_mcp_tools_to_llm_tools(tools)
    parameters = compact_tools[0]["function"]["parameters"]

    assert parameters == {"type": "object", "properties": {}}


def test_convert_mcp_tools_to_llm_tools_appends_routing_hints(
    hass, profile_entry_factory
) -> None:
    """Routing hints should improve tool selection without needing long prompt text."""
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    tools = [
        {
            "name": "sample_tool_status",
            "description": "Return custom status.",
            "inputSchema": {"type": "object", "properties": {}},
            "routingHints": {
                "keywords": ["status", "custom"],
                "preferred_when": (
                    "Use when the user asks for custom package health, "
                    "but not camera recognition."
                ),
                "returns": "A short status summary.",
                "example_queries": ["What's the custom status?"],
            },
        }
    ]

    compact_tools = agent._convert_mcp_tools_to_llm_tools(tools)
    description = compact_tools[0]["function"]["description"]

    assert "Return custom status" in description
    assert "Use for: Use when the user asks for custom package health" in description
    assert "Avoid for: camera recognition" in description
    assert "Keywords:" not in description
    assert "Example:" not in description


def test_convert_mcp_tools_to_llm_tools_keeps_compact_routing_with_llm_description(
    hass, profile_entry_factory
) -> None:
    """Explicit LLM descriptions should stay compact while preserving one routing hint."""
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    tools = [
        {
            "name": "sample_tool_status",
            "description": "Very long UI-facing description that should not be passed through to the model.",
            "llmDescription": "Get sample status.",
            "inputSchema": {"type": "object", "properties": {}},
            "routingHints": {
                "preferred_when": "Use when the user asks for custom package health.",
            },
        }
    ]

    compact_tools = agent._convert_mcp_tools_to_llm_tools(tools)
    description = compact_tools[0]["function"]["description"]

    assert description.startswith("Get sample status")
    assert "Use for: Use when the user asks for custom package health" in description
    assert "Very long UI-facing description" not in description


def test_agent_does_not_expose_provider_specific_transport_helpers() -> None:
    """Provider quirks should live under llm_providers, not on the agent."""
    provider_specific_helpers = {
        "_append_anthropic_message",
        "_build_anthropic_payload",
        "_build_ollama_payload",
        "_build_openai_payload",
        "_call_anthropic_messages",
        "_format_tool_calls_for_ollama",
        "_get_anthropic_provider",
    }

    for helper_name in provider_specific_helpers:
        assert not hasattr(MCPAssistConversationEntity, helper_name)


def test_default_prompt_uses_tools_without_extra_confirmation() -> None:
    """Routine voice-friendly home checks should happen in one assistant turn."""
    assert "use MCP tools before replying" in DEFAULT_SYSTEM_PROMPT
    assert "call the needed tools in the same turn" in DEFAULT_TECHNICAL_PROMPT
    assert "Do not ask the user to confirm" in DEFAULT_TECHNICAL_PROMPT
    assert "Do not reply only with a plan" in DEFAULT_TECHNICAL_PROMPT
    assert "Treat the tool-call budget as limited" in DEFAULT_TECHNICAL_PROMPT


@pytest.mark.asyncio
async def test_anthropic_messages_tool_loop_uses_native_endpoint(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Anthropic calls should use /v1/messages and round-trip tool_result blocks."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_ANTHROPIC,
            CONF_API_KEY: "anthropic-key",
            CONF_MODEL_NAME: "claude-sonnet-4-5",
        },
        options={CONF_MAX_ITERATIONS: 3, CONF_MAX_TOKENS: 100},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "discover_entities",
                        "description": "Find entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "analyze_image",
                        "description": "Analyze an image.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "generate_image",
                        "description": "Generate an image.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
            ]
        ),
    )
    execute_mock = AsyncMock(
        return_value=[
            {
                "role": "tool",
                "tool_call_id": "toolu_1",
                "content": "Kitchen light is on",
            }
        ]
    )
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)

    posts: list[dict] = []
    responses = [
        _FakeAnthropicResponse(
            {
                "content": [
                    {"type": "text", "text": "Checking."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "discover_entities",
                        "input": {"area": "Kitchen"},
                    },
                ],
                "stop_reason": "tool_use",
            }
        ),
        _FakeAnthropicResponse(
            {
                "content": [
                    {"type": "text", "text": "The kitchen light is on."}
                ],
                "stop_reason": "end_turn",
            }
        ),
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    metrics_calls: list[dict] = []
    monkeypatch.setattr(
        agent,
        "_log_initial_llm_payload_metrics",
        lambda **kwargs: metrics_calls.append(kwargs),
    )

    result = await agent._call_llm([{"role": "user", "content": "Check kitchen"}])

    assert result == "The kitchen light is on."
    assert [post["url"] for post in posts] == [
        "https://api.anthropic.com/v1/messages",
        "https://api.anthropic.com/v1/messages",
    ]
    assert posts[0]["headers"]["x-api-key"] == "anthropic-key"
    assert posts[0]["headers"]["anthropic-version"] == "2023-06-01"
    assert "tool_choice" not in posts[0]["json"]
    assert posts[0]["json"]["tools"][0]["input_schema"]["type"] == "object"
    assert [tool["name"] for tool in metrics_calls[0]["tools"]] == [
        "discover_entities"
    ]
    execute_mock.assert_awaited_once()
    assert execute_mock.await_args.args[0][0]["function"]["arguments"] == (
        '{"area": "Kitchen"}'
    )
    assert posts[1]["json"]["messages"][-1] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": "Kitchen light is on",
            }
        ],
    }


@pytest.mark.asyncio
async def test_tool_budget_skips_extra_calls_and_finishes_without_tools(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Over-budget tool calls should get results and force a no-tools final answer."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_ANTHROPIC,
            CONF_API_KEY: "anthropic-key",
            CONF_MODEL_NAME: "claude-sonnet-4-5",
        },
        options={CONF_MAX_ITERATIONS: 1, CONF_MAX_TOKENS: 100},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "discover_entities",
                        "description": "Find entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_entity_details",
                        "description": "Get entity details.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
            ]
        ),
    )
    execute_mock = AsyncMock(
        return_value=[
            {
                "role": "tool",
                "tool_call_id": "toolu_1",
                "content": "Kitchen light is on",
            }
        ]
    )
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)

    posts: list[dict] = []
    responses = [
        _FakeAnthropicResponse(
            {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "discover_entities",
                        "input": {"floor": "downstairs", "domain": "light"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_2",
                        "name": "get_entity_details",
                        "input": {"entity_id": "light.downstairs_lamp"},
                    },
                ],
                "stop_reason": "tool_use",
            }
        ),
        _FakeAnthropicResponse(
            {
                "content": [
                    {"type": "text", "text": "One downstairs light is on."}
                ],
                "stop_reason": "end_turn",
            }
        ),
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    result = await agent._call_llm(
        [{"role": "user", "content": "Are there any lights on downstairs?"}]
    )

    assert result == "One downstairs light is on."
    execute_mock.assert_awaited_once()
    executed_calls = execute_mock.await_args.args[0]
    assert [call["function"]["name"] for call in executed_calls] == [
        "discover_entities"
    ]
    assert "tools" in posts[0]["json"]
    assert "tools" not in posts[1]["json"]
    # Anthropic rejects tool_use/tool_result blocks when no tools are defined,
    # so the tool-free finalization request carries the tool history as text.
    final_messages = posts[1]["json"]["messages"]
    assert {
        block["type"] for message in final_messages for block in message["content"]
    } == {"text"}
    final_blocks = final_messages[-1]["content"]
    assert final_messages[-1]["role"] == "user"
    assert "tool-call budget has been reached" in final_blocks[-1]["text"]
    tool_result_texts = [
        block["text"].removeprefix("Tool result: ")
        for block in final_blocks
        if block["text"].startswith("Tool result: ")
    ]
    assert len(tool_result_texts) == 2
    skipped_content = json.loads(tool_result_texts[1])
    assert skipped_content["budget_exhausted"] is True
    assert "configured tool-call budget" in skipped_content["error"]


def test_adaptive_meta_tool_calls_do_not_consume_tool_budget(
    hass, profile_entry_factory
) -> None:
    """Schema discovery should not spend the user's real MCP tool-call budget."""
    entry = profile_entry_factory(options={CONF_MAX_ITERATIONS: 1})
    agent = MCPAssistConversationEntity(hass, entry)
    provider = agent._get_llm_provider()
    tool_calls = [
        {"id": "meta-1", "function": {"name": ADAPTIVE_TOOL_CATALOG_NAME}},
        {"id": "call-1", "function": {"name": "discover_entities"}},
        {"id": "call-2", "function": {"name": "perform_action"}},
    ]

    plan = agent._prepare_tool_calls_for_budget(
        tool_calls,
        tool_calls_used=0,
        provider=provider,
    )

    assert [call["function"]["name"] for call in plan.executable_calls] == [
        ADAPTIVE_TOOL_CATALOG_NAME,
        "discover_entities",
    ]
    assert list(plan.skipped_results_by_index) == [2]
    assert "budget_exhausted" in json.dumps(plan.skipped_results_by_index[2])
    assert agent._count_budgeted_tool_calls(plan.executable_calls) == 1
    assert plan.exhausted is True


def test_tool_budget_results_preserve_original_call_order(
    hass, profile_entry_factory
) -> None:
    """Skipped real calls should stay in order when later meta calls can run."""
    entry = profile_entry_factory(options={CONF_MAX_ITERATIONS: 1})
    agent = MCPAssistConversationEntity(hass, entry)
    provider = agent._get_llm_provider()
    tool_calls = [
        {"id": "call-1", "function": {"name": "discover_entities"}},
        {"id": "call-2", "function": {"name": "perform_action"}},
        {"id": "load-1", "function": {"name": ADAPTIVE_TOOL_SCHEMA_NAME}},
    ]

    plan = agent._prepare_tool_calls_for_budget(
        tool_calls,
        tool_calls_used=0,
        provider=provider,
    )
    executable_results = [
        provider.build_tool_result_message(
            tool_call_id="call-1",
            tool_name="discover_entities",
            content="{}",
        ),
        provider.build_tool_result_message(
            tool_call_id="load-1",
            tool_name=ADAPTIVE_TOOL_SCHEMA_NAME,
            content="{}",
        ),
    ]

    results = agent._merge_tool_results_in_call_order(plan, executable_results)

    assert [result["tool_call_id"] for result in results] == [
        "call-1",
        "call-2",
        "load-1",
    ]
    skipped_content = json.loads(results[1]["content"])
    assert skipped_content["budget_exhausted"] is True


@pytest.mark.asyncio
async def test_ollama_toolless_check_preamble_retries_with_tool_call(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Ollama-style pre-tool narration should self-correct in the same turn."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={
            CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT,
            CONF_MAX_ITERATIONS: 1,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "discover_entities",
                        "description": "Find entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        ),
    )
    execute_mock = AsyncMock(
        return_value=[
            {
                "role": "tool",
                "tool_name": "discover_entities",
                "content": "No upstairs lights are on.",
            }
        ]
    )
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)

    posts: list[dict] = []
    responses = [
        _FakeAnthropicResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "I'll check if there are any lights on upstairs for you.",
                }
            }
        ),
        _FakeAnthropicResponse(
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "discover_entities",
                                "arguments": {
                                    "domain": "light",
                                    "floor": "upstairs",
                                    "state": "on",
                                },
                            }
                        }
                    ],
                }
            }
        ),
        _FakeAnthropicResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "No upstairs lights are on.",
                }
            }
        ),
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    result = await agent._call_llm_http(
        [{"role": "user", "content": "Are there any lights on upstairs?"}]
    )

    assert result == "No upstairs lights are on."
    assert len(posts) == 3
    assert "tools" in posts[0]["json"]
    assert "tools" in posts[1]["json"]
    assert "tools" not in posts[2]["json"]

    retry_messages = posts[1]["json"]["messages"]
    assert retry_messages[-2] == {
        "role": "assistant",
        "content": "I'll check if there are any lights on upstairs for you.",
    }
    assert retry_messages[-1]["role"] == "system"
    assert "no MCP tool call was made" in retry_messages[-1]["content"]

    execute_mock.assert_awaited_once()
    executed_calls = execute_mock.await_args.args[0]
    assert [call["function"]["name"] for call in executed_calls] == [
        "discover_entities"
    ]
    assert executed_calls[0]["function"]["arguments"] == {
        "domain": "light",
        "floor": "upstairs",
        "state": "on",
    }


@pytest.mark.asyncio
async def test_call_llm_http_retries_provider_timeout_once(
    hass, profile_entry_factory, monkeypatch, caplog
) -> None:
    """Provider HTTP fallback should retry one timeout before surfacing failure."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={
            CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT,
            CONF_TIMEOUT: 1,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    posts: list[dict] = []

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, **kwargs):
            posts.append({"url": url, **kwargs})
            if len(posts) == 1:
                raise asyncio.TimeoutError
            return _FakeAnthropicResponse(
                {"message": {"role": "assistant", "content": "Recovered."}}
            )

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _FakeSession)

    with caplog.at_level(logging.WARNING, logger=agent_module._LOGGER.name):
        result = await agent._call_llm_http(
            [{"role": "user", "content": "Are there any lights on upstairs?"}]
        )

    assert result == "Recovered."
    assert len(posts) == 2
    assert "HTTP transport timed out after 1s" in caplog.text


@pytest.mark.asyncio
async def test_provider_http_request_sends_assist_conversation_session_id(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Provider requests should carry request-scoped cross-turn identity."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_STATEFUL_SESSION_ID: True},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    posts: list[dict] = []

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, **kwargs):
            posts.append({"url": url, **kwargs})
            return _FakeAnthropicResponse(
                {"message": {"role": "assistant", "content": "Done."}}
            )

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _FakeSession)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        response = await agent._request_provider_http_response(
            agent._get_llm_provider(),
            {"messages": []},
            iteration=0,
        )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert response.status == 200
    assert posts[0]["headers"]["X-Session-Id"] == "assist-conversation-123"
    assert "X-Session-Id" not in agent._provider_request_headers(
        agent._get_llm_provider()
    )


@pytest.mark.asyncio
async def test_streaming_probe_does_not_join_assist_conversation_session(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """The synthetic streaming probe should not pollute provider session state."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_STATEFUL_SESSION_ID: True},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    posts: list[dict] = []
    response = _FakeStreamingResponse(["probe response\n"])
    response.headers = {}

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession([response], posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        assert agent._provider_request_headers(agent._get_llm_provider())[
            "X-Session-Id"
        ] == "assist-conversation-123"
        available = await agent._test_streaming_basic()
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert available is True
    assert "X-Session-Id" not in posts[0]["headers"]


@pytest.mark.asyncio
async def test_assist_handler_scopes_generated_conversation_id_to_request(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """The ChatLog conversation ID should be scoped and cleared by the handler."""
    entry = profile_entry_factory(
        options={
            CONF_CHAT_LOG_MODE: False,
            CONF_STATEFUL_SESSION_ID: True,
        }
    )
    agent = MCPAssistConversationEntity(hass, entry)
    captured_headers: dict[str, str] = {}

    async def _handle_inner(user_input, conversation_id):
        del user_input
        assert conversation_id == "generated-conversation-id"
        captured_headers.update(
            agent._provider_request_headers(agent._get_llm_provider())
        )
        return "done"

    monkeypatch.setattr(agent, "_async_handle_message_inner", _handle_inner)
    user_input = ConversationInput(
        text="Continue",
        context=Context(),
        conversation_id=None,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id="test-agent",
    )

    result = await agent._async_handle_message(
        user_input,
        SimpleNamespace(conversation_id="generated-conversation-id"),
    )

    assert result == "done"
    assert captured_headers["X-Session-Id"] == "generated-conversation-id"
    assert "X-Session-Id" not in agent._provider_request_headers(
        agent._get_llm_provider()
    )


@pytest.mark.asyncio
async def test_call_llm_http_raises_provider_timeout_after_retry_exhausted(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Repeated provider HTTP timeouts should raise the expected timeout type."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={
            CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT,
            CONF_TIMEOUT: 1,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    posts: list[dict] = []

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, **kwargs):
            posts.append({"url": url, **kwargs})
            raise asyncio.TimeoutError

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _FakeSession)

    with pytest.raises(agent_module.ProviderResponseTimeoutError) as err:
        await agent._call_llm_http(
            [{"role": "user", "content": "Are there any lights on upstairs?"}]
        )

    assert err.value.provider_name == "Ollama"
    assert err.value.timeout_seconds == 1
    assert err.value.transport == "HTTP"
    assert err.value.attempts == 2
    assert len(posts) == 2


@pytest.mark.asyncio
async def test_provider_http_does_not_retry_stateful_session_timeout(
    hass, profile_entry_factory, monkeypatch, caplog
) -> None:
    """A timed-out stateful request should not duplicate the provider turn."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={
            CONF_TIMEOUT: 1,
            CONF_STATEFUL_SESSION_ID: True,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    posts: list[dict] = []

    class _TimeoutSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, **kwargs):
            posts.append({"url": url, **kwargs})
            raise asyncio.TimeoutError

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _TimeoutSession)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        with (
            caplog.at_level(logging.WARNING, logger=agent_module._LOGGER.name),
            pytest.raises(agent_module.ProviderResponseTimeoutError) as err,
        ):
            await agent._request_provider_http_response(
                agent._get_llm_provider(),
                {"messages": []},
                iteration=0,
            )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert err.value.attempts == 1
    assert len(posts) == 1
    assert posts[0]["headers"]["X-Session-Id"] == "assist-conversation-123"
    assert "retrying once" not in caplog.text


@pytest.mark.asyncio
async def test_tool_budget_final_timeout_logs_detail_and_returns_fallback(
    hass, profile_entry_factory, monkeypatch, caplog
) -> None:
    """Budget-final timeout fallback should not emit a blank failure detail."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={
            CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT,
            CONF_TIMEOUT: 1,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    provider = agent._get_llm_provider()
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    posts: list[dict] = []

    class _TimeoutSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, **kwargs):
            posts.append({"url": url, **kwargs})
            raise asyncio.TimeoutError

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _TimeoutSession)

    with caplog.at_level(logging.WARNING, logger=agent_module._LOGGER.name):
        result = await agent._call_llm_final_response_without_tools(
            [{"role": "user", "content": "Are any downstairs lights on?"}],
            provider,
            transport="streaming_budget_final",
        )

    assert result == agent_module.TOOL_BUDGET_FALLBACK_RESPONSE
    assert len(posts) == 2
    assert "no-tools response failed: transport=streaming_budget_final" in caplog.text
    assert "error=Ollama HTTP request timed out after 1 seconds" in caplog.text
    assert "final budget response failed:" not in caplog.text


@pytest.mark.asyncio
async def test_conversation_provider_timeout_returns_friendly_error_without_traceback(
    hass, profile_entry_factory, monkeypatch, caplog
) -> None:
    """Expected provider timeouts should not be logged as unexpected exceptions."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent.history, "get_history", lambda conversation_id: [])
    monkeypatch.setattr(
        agent,
        "_build_system_prompt_with_context",
        AsyncMock(return_value="system"),
    )
    monkeypatch.setattr(
        agent,
        "_prepare_adaptive_tools_for_request",
        AsyncMock(),
    )
    monkeypatch.setattr(
        agent,
        "_build_messages",
        lambda system_prompt, text, history: [{"role": "user", "content": text}],
    )
    monkeypatch.setattr(
        agent,
        "_call_llm",
        AsyncMock(
            side_effect=agent_module.ProviderResponseTimeoutError(
                provider_name="Ollama",
                timeout_seconds=60,
                transport="HTTP",
                attempts=2,
                iteration=1,
            )
        ),
    )
    finish_mock = AsyncMock()
    monkeypatch.setattr(agent, "_finish_persistent_chat_log_record", finish_mock)
    user_input = ConversationInput(
        text="Are there any lights on upstairs?",
        context=Context(),
        conversation_id="conversation-id",
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id="test-agent",
    )

    with caplog.at_level(logging.WARNING, logger=agent_module._LOGGER.name):
        result = await agent._async_handle_message_inner(
            user_input,
            "conversation-id",
        )

    assert result.continue_conversation is False
    assert "Provider request timed out" in caplog.text
    assert "Error processing conversation" not in caplog.text
    finish_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_ollama_invalid_tool_arguments_retry_without_malformed_history(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Malformed tool-call JSON should prompt a clean retry without bad history."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={
            CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT,
            CONF_MAX_ITERATIONS: 1,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "discover_entities",
                        "description": "Find entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        ),
    )
    execute_mock = AsyncMock(
        return_value=[
            {
                "role": "tool",
                "tool_name": "discover_entities",
                "content": "No upstairs lights are on.",
            }
        ]
    )
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)

    posts: list[dict] = []
    responses = [
        _FakeAnthropicResponse(
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "discover_entities",
                                "arguments": '{"domain": "light"',
                            }
                        }
                    ],
                }
            }
        ),
        _FakeAnthropicResponse(
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "discover_entities",
                                "arguments": {
                                    "domain": "light",
                                    "floor": "upstairs",
                                    "state": "on",
                                },
                            }
                        }
                    ],
                }
            }
        ),
        _FakeAnthropicResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "No upstairs lights are on.",
                }
            }
        ),
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    result = await agent._call_llm_http(
        [{"role": "user", "content": "Are there any lights on upstairs?"}]
    )

    assert result == "No upstairs lights are on."
    assert len(posts) == 3
    retry_messages = posts[1]["json"]["messages"]
    assert not any(message.get("tool_calls") for message in retry_messages)
    assert retry_messages[-1]["role"] == "system"
    assert "invalid JSON arguments" in retry_messages[-1]["content"]
    assert "function.arguments" in retry_messages[-1]["content"]

    execute_mock.assert_awaited_once()
    executed_calls = execute_mock.await_args.args[0]
    assert executed_calls[0]["function"]["arguments"] == {
        "domain": "light",
        "floor": "upstairs",
        "state": "on",
    }


@pytest.mark.asyncio
async def test_ollama_streaming_invalid_tool_error_finishes_without_tools(
    hass, profile_entry_factory, monkeypatch, caplog
) -> None:
    """llama-server malformed tool-call 500s after tool results should not hard fail."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={
            CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT,
            CONF_MAX_ITERATIONS: 3,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    agent._streaming_available = True
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "discover_entities",
                        "description": "Find entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(
        agent,
        "_execute_tool_calls",
        AsyncMock(
            return_value=[
                {
                    "role": "tool",
                    "tool_name": "discover_entities",
                    "content": "No upstairs lights are on.",
                }
            ]
        ),
    )
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    invalid_tool_error = (
        '{"error":"llama-server returned invalid tool call arguments for '
        '\\"discover_entities\\": unexpected end of JSON input"}'
    )
    posts: list[dict] = []
    responses = [
        _FakeStreamingResponse(
            [
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "discover_entities",
                                        "arguments": {
                                            "domain": "light",
                                            "floor": "upstairs",
                                            "state": "on",
                                        },
                                    }
                                }
                            ],
                        }
                    }
                ),
                json.dumps({"done": True}),
            ]
        ),
        _FakeStreamingResponse(
            status=500,
            payload={
                "error": (
                    "llama-server returned invalid tool call arguments for "
                    '"discover_entities": unexpected end of JSON input'
                )
            },
            text=invalid_tool_error,
        ),
        _FakeStreamingResponse(
            payload={
                "message": {
                    "role": "assistant",
                    "content": "No upstairs lights are on.",
                }
            }
        ),
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)

    with caplog.at_level(logging.WARNING, logger=agent_module._LOGGER.name):
        result = await agent._call_llm_streaming(
            [{"role": "user", "content": "Are there any lights on upstairs?"}]
        )

    assert result == "No upstairs lights are on."
    assert len(posts) == 3
    assert "tools" in posts[1]["json"]
    assert "tools" not in posts[2]["json"]
    assert (
        posts[2]["json"]["messages"][-1]["content"]
        == agent_module.TOOL_BUDGET_FINAL_INSTRUCTION
    )
    assert "Streaming failed with status 500" not in caplog.text
    assert "Streaming iteration 2 failed" not in caplog.text


@pytest.mark.asyncio
async def test_stateful_stream_failure_does_not_fall_back_to_http(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """An accepted stateful stream should not replay the turn over HTTP."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_STATEFUL_SESSION_ID: True},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_mock = AsyncMock(return_value="unexpected fallback")
    monkeypatch.setattr(agent, "_call_llm_http", http_mock)
    posts: list[dict] = []

    class _FailingContent:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("stream dropped after acceptance")

    response = _FakeStreamingResponse()
    response.content = _FailingContent()
    response.headers = {}

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession([response], posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        with pytest.raises(agent_module.StatefulStreamingRequestError):
            await agent._call_llm(
                [{"role": "user", "content": "Are any lights on?"}]
            )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert len(posts) == 1
    assert posts[0]["headers"]["X-Session-Id"] == "assist-conversation-123"
    http_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_stream_fallback_remains_available_without_stateful_capability(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Ordinary endpoints should retain stream recovery without session state."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        }
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_mock = AsyncMock(return_value="Recovered over HTTP.")
    monkeypatch.setattr(agent, "_call_llm_http", http_mock)
    posts: list[dict] = []

    class _FailingContent:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("stream dropped")

    response = _FakeStreamingResponse()
    response.content = _FailingContent()

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession([response], posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        result = await agent._call_llm(
            [{"role": "user", "content": "Are any lights on?"}]
        )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert result == "Recovered over HTTP."
    assert len(posts) == 1
    assert "X-Session-Id" not in posts[0]["headers"]
    http_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_later_stateful_stream_failure_does_not_send_a_final_request(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A failed post-tool stateful stream must not replay the provider turn."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_STATEFUL_SESSION_ID: True},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "discover_entities",
                        "description": "Find entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(
        agent,
        "_execute_tool_calls",
        AsyncMock(
            return_value=[
                {
                    "role": "tool",
                    "tool_name": "discover_entities",
                    "content": "No upstairs lights are on.",
                }
            ]
        ),
    )
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_mock = AsyncMock(return_value="unexpected fallback")
    final_mock = AsyncMock(return_value="unexpected final request")
    monkeypatch.setattr(agent, "_call_llm_http", http_mock)
    monkeypatch.setattr(agent, "_call_llm_final_response_without_tools", final_mock)
    posts: list[dict] = []

    class _FailingContent:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("post-tool stream dropped")

    failed_response = _FakeStreamingResponse()
    failed_response.content = _FailingContent()
    responses = [
        _FakeStreamingResponse(
            [
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "discover_entities",
                                        "arguments": {"domain": "light", "state": "on"},
                                    }
                                }
                            ],
                        }
                    }
                ),
                json.dumps({"done": True}),
            ]
        ),
        failed_response,
    ]

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        with pytest.raises(agent_module.StatefulStreamingRequestError):
            await agent._call_llm(
                [{"role": "user", "content": "Are any lights on?"}]
            )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert len(posts) == 2
    assert all(
        post["headers"]["X-Session-Id"] == "assist-conversation-123"
        for post in posts
    )
    http_mock.assert_not_awaited()
    final_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_stateful_stream_pre_header_timeout_does_not_fall_back_to_http(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A dispatched stateful request must not replay after a pre-header timeout."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_STATEFUL_SESSION_ID: True},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_mock = AsyncMock(return_value="unexpected fallback")
    monkeypatch.setattr(agent, "_call_llm_http", http_mock)
    posts: list[dict] = []

    class _PreHeaderTimeout:
        async def __aenter__(self):
            raise asyncio.TimeoutError

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

    class _TimeoutSession:
        def __init__(self, **kwargs):
            del kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

        def post(self, url: str, **kwargs):
            posts.append({"url": url, **kwargs})
            return _PreHeaderTimeout()

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _TimeoutSession)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        with pytest.raises(agent_module.StatefulStreamingRequestError):
            await agent._call_llm(
                [{"role": "user", "content": "Are any lights on?"}]
            )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert len(posts) == 1
    assert posts[0]["headers"]["X-Session-Id"] == "assist-conversation-123"
    http_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_stateful_stream_connector_failure_can_fall_back_to_http(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A connection failure before provider acceptance remains recoverable."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_STATEFUL_SESSION_ID: True},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_mock = AsyncMock(return_value="Recovered over HTTP.")
    monkeypatch.setattr(agent, "_call_llm_http", http_mock)
    posts: list[dict] = []
    connector_error = agent_module.aiohttp.ClientConnectorError(
        SimpleNamespace(ssl=False, host="example.invalid", port=443),
        OSError("connect failed"),
    )

    class _ConnectionFailure:
        async def __aenter__(self):
            raise connector_error

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

    class _ConnectionFailureSession:
        def __init__(self, **kwargs):
            del kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

        def post(self, url: str, **kwargs):
            posts.append({"url": url, **kwargs})
            return _ConnectionFailure()

    monkeypatch.setattr(
        agent_module.aiohttp, "ClientSession", _ConnectionFailureSession
    )
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        result = await agent._call_llm(
            [{"role": "user", "content": "Are any lights on?"}]
        )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert result == "Recovered over HTTP."
    assert len(posts) == 1
    assert posts[0]["headers"]["X-Session-Id"] == "assist-conversation-123"
    http_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_stateful_stream_rejection_can_fall_back_to_http(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """An explicit streaming rejection can safely use the HTTP transport."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        },
        options={CONF_STATEFUL_SESSION_ID: True},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    http_mock = AsyncMock(return_value="Recovered over HTTP.")
    monkeypatch.setattr(agent, "_call_llm_http", http_mock)
    posts: list[dict] = []

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(
            [_FakeStreamingResponse(status=500, text="streaming unsupported")],
            posts,
        )

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)
    token = agent_module._REQUEST_CONVERSATION_ID.set("assist-conversation-123")
    try:
        result = await agent._call_llm(
            [{"role": "user", "content": "Are any lights on?"}]
        )
    finally:
        agent_module._REQUEST_CONVERSATION_ID.reset(token)

    assert result == "Recovered over HTTP."
    assert len(posts) == 1
    assert posts[0]["headers"]["X-Session-Id"] == "assist-conversation-123"
    http_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_empty_streaming_response_falls_back_without_warning(
    hass, profile_entry_factory, monkeypatch, caplog
) -> None:
    """Recoverable empty streams should use HTTP fallback without warning alerts."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA,
            CONF_MODEL_NAME: "qwen-tool-model",
        }
    )
    agent = MCPAssistConversationEntity(hass, entry)
    streaming_mock = AsyncMock(
        side_effect=agent_module.EmptyStreamingResponseError(
            "Streaming returned an empty response"
        )
    )
    http_mock = AsyncMock(return_value="Recovered over HTTP.")
    monkeypatch.setattr(agent, "_call_llm_streaming", streaming_mock)
    monkeypatch.setattr(agent, "_call_llm_http", http_mock)

    with caplog.at_level(logging.WARNING, logger=agent_module._LOGGER.name):
        result = await agent._call_llm(
            [{"role": "user", "content": "Are there any lights on downstairs?"}]
        )

    assert result == "Recovered over HTTP."
    streaming_mock.assert_awaited_once()
    http_mock.assert_awaited_once()
    assert "Streaming failed" not in caplog.text
    assert "Streaming returned an empty response" not in caplog.text


def test_toolless_check_retry_does_not_fire_after_tool_results(
    hass, profile_entry_factory
) -> None:
    """A post-tool summary that starts like a check should not trigger extra turns."""
    entry = profile_entry_factory(options={CONF_CONTEXT_MODE: CONTEXT_MODE_LIGHT})
    agent = MCPAssistConversationEntity(hass, entry)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "discover_entities",
                "description": "Find entities.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    assert agent._should_retry_toolless_response(
        "I'll check if any kitchen lights are on.",
        tools=tools,
        retry_used=False,
        tool_calls_used=0,
    )
    assert not agent._should_retry_toolless_response(
        "I can see the kitchen light is on.",
        tools=tools,
        retry_used=False,
        tool_calls_used=1,
    )


@pytest.mark.parametrize("tool", ["perform_action", "call_assist_tool"])
def test_text_tool_error_survives_message_formatting(hass, profile_entry_factory, tool):
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())
    result = {"content": [{"type": "text", "text": "Conflicting playback fields."}], "isError": True}
    formatted = agent._format_tool_result_for_llm(tool, result)
    assert json.loads(formatted) == {"result": "Conflicting playback fields.", "isError": True}


def test_format_tool_result_for_llm_preserves_structured_results_without_binary(
    hass, profile_entry_factory
) -> None:
    """Structured MCP results should survive, but binary image payloads should be compacted."""
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    formatted = agent._format_tool_result_for_llm(
        "analyze_image",
        {
            "content": [
                {"type": "text", "text": "White SUV in the driveway."},
                {"type": "image", "mimeType": "image/jpeg", "data": "a" * 4096},
            ],
            "structuredContent": {"source": {"camera_entity_id": "camera.driveway"}},
            "isError": False,
        },
    )

    assert "White SUV in the driveway." in formatted
    assert "[binary image omitted:" in formatted
    assert "camera.driveway" in formatted


def test_redacted_log_snippet_removes_common_secret_markers() -> None:
    """Log snippets should redact common secret-bearing field names."""
    snippet = agent_module._redacted_log_snippet(
        'Authorization: Bearer abc123 api_key=secret-token password=hunter2 '
        '{"api_key":"quoted-secret","token":"quoted-token"} '
        '{"error":"API key provided: sk-prose-secret"}',
    )

    assert "Authorization" not in snippet
    assert "Bearer" not in snippet
    assert "api_key" not in snippet
    assert "password" not in snippet
    assert "abc123" not in snippet
    assert "secret-token" not in snippet
    assert "hunter2" not in snippet
    assert "quoted-secret" not in snippet
    assert "quoted-token" not in snippet
    assert "sk-prose-secret" not in snippet
    assert "[redacted]" in snippet


def test_friendly_error_message_uses_sanitized_provider_token_details(
    hass, profile_entry_factory
) -> None:
    """Provider errors should keep token-limit context after body redaction."""
    entry = profile_entry_factory()
    agent = MCPAssistConversationEntity(hass, entry)

    message = agent._get_friendly_error_message(
        Exception(
            'ollama API error 400: {"error":{"message":"request (12772 tokens) '
            'exceed maximum context length","api_key":"[redacted]"}}'
        )
    )

    assert "12772 token limit" in message
    assert "api_key" not in message


def test_follow_up_pattern_debug_logs_do_not_include_response_tail(
    hass, profile_entry_factory, caplog
) -> None:
    """Follow-up detection should log metadata without response content."""
    entry = profile_entry_factory(data={CONF_DEBUG_MODE: True})
    agent = MCPAssistConversationEntity(hass, entry)

    with caplog.at_level(logging.INFO, logger=agent_module._LOGGER.name):
        assert agent._detect_follow_up_patterns(
            "Please do not log private-token-123?"
        )

    assert "Pattern detection - Full response length" in caplog.text
    assert "Checking trailing response window" in caplog.text
    assert "private-token-123" not in caplog.text


def test_tool_call_log_summary_omits_argument_values(hass, profile_entry_factory) -> None:
    """Streaming tool-call debug logs should keep metadata without raw arguments."""
    entry = profile_entry_factory(data={CONF_DEBUG_MODE: True})
    agent = MCPAssistConversationEntity(hass, entry)
    summary = agent._tool_call_log_summary(
        [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "read_url",
                    "arguments": (
                        '{"url":"https://private.example/path?api_key=sk-secret",'
                        '"entity_id":"light.private","api_key":"sk-secret"}'
                    ),
                },
            }
        ]
    )

    log_text = str(summary)

    assert summary[0]["name"] == "read_url"
    assert summary[0]["argument_keys"] == "api_key, entity_id, url"
    assert summary[0]["argument_bytes"] > 0
    assert "https://private.example" not in log_text
    assert "light.private" not in log_text
    assert "sk-secret" not in log_text


@pytest.mark.asyncio
async def test_call_mcp_tool_includes_profile_context(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """MCP tool calls should identify the active profile for settings-aware tools."""
    system_entry_factory(
        data={
            CONF_INCLUDE_CURRENT_USER: False,
            CONF_INCLUDE_HOME_LOCATION: False,
        }
    )
    entry = profile_entry_factory(data={CONF_PROFILE_NAME: "Kitchen Profile"})
    agent = MCPAssistConversationEntity(hass, entry)
    captured: dict[str, object] = {}

    class _FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return {
                "jsonrpc": "2.0",
                "result": {
                    "content": [{"type": "text", "text": "ok"}],
                    "isError": False,
                },
            }

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json):
            captured["url"] = url
            captured["payload"] = json
            return _FakeResponse()

    monkeypatch.setattr(
        "custom_components.mcp_assist.agent.aiohttp.ClientSession",
        _FakeSession,
    )

    result = await agent._call_mcp_tool("sample_tool_status", {})

    assert result["content"][0]["text"] == "ok"
    assert captured["payload"]["params"]["context"] == {
        "profile_entry_id": entry.entry_id,
        "profile_name": "Kitchen Profile",
    }


@pytest.mark.asyncio
async def test_call_mcp_tool_sends_shared_bearer_token(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Internal tools/call requests should authenticate when MCP bearer auth is enabled."""
    system_entry_factory(data={CONF_MCP_BEARER_TOKEN: "internal-token-123456"})
    entry = profile_entry_factory(data={CONF_PROFILE_NAME: "Kitchen Profile"})
    agent = MCPAssistConversationEntity(hass, entry)
    captured: dict[str, object] = {}

    class _FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return {
                "jsonrpc": "2.0",
                "result": {
                    "content": [{"type": "text", "text": "ok"}],
                    "isError": False,
                },
            }

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, *, json, headers=None):
            captured["url"] = url
            captured["payload"] = json
            captured["headers"] = headers
            return _FakeResponse()

    monkeypatch.setattr(
        "custom_components.mcp_assist.agent.aiohttp.ClientSession",
        _FakeSession,
    )

    result = await agent._call_mcp_tool("sample_tool_status", {})

    assert result["content"][0]["text"] == "ok"
    assert captured["payload"]["method"] == "tools/call"
    assert captured["headers"] == {
        "Authorization": "Bearer internal-token-123456"
    }


@pytest.mark.asyncio
async def test_call_mcp_tool_logs_metadata_without_arguments_or_results(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, caplog
) -> None:
    """MCP exchange logs should not include raw arguments or result content."""
    system_entry_factory()
    entry = profile_entry_factory(data={CONF_PROFILE_NAME: "Kitchen Profile"})
    agent = MCPAssistConversationEntity(hass, entry)

    class _FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return {
                "jsonrpc": "2.0",
                "result": {
                    "content": [{"type": "text", "text": "super-secret-result"}],
                    "isError": False,
                },
            }

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json):
            return _FakeResponse()

    monkeypatch.setattr(
        "custom_components.mcp_assist.agent.aiohttp.ClientSession",
        _FakeSession,
    )

    with caplog.at_level(logging.DEBUG, logger=agent_module._LOGGER.name):
        result = await agent._call_mcp_tool(
            "sample_tool_status",
            {"entity_id": "light.private", "password": "super-secret"},
        )

    assert result["content"][0]["text"] == "super-secret-result"
    assert "sample_tool_status" in caplog.text
    assert "argument_keys=entity_id, password" in caplog.text
    assert "payload_bytes=" in caplog.text
    assert "light.private" not in caplog.text
    assert "super-secret" not in caplog.text
    assert "super-secret-result" not in caplog.text


@pytest.mark.asyncio
async def test_call_mcp_tool_non_200_returns_status_without_raw_body(
    hass, profile_entry_factory, system_entry_factory, monkeypatch, caplog
) -> None:
    """MCP HTTP failures should not send raw response bodies back to the model."""
    system_entry_factory()
    entry = profile_entry_factory(data={CONF_PROFILE_NAME: "Kitchen Profile"})
    agent = MCPAssistConversationEntity(hass, entry)

    class _FakeResponse:
        status = 500

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def text(self):
            return "provider token secret-body"

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json):
            return _FakeResponse()

    monkeypatch.setattr(
        "custom_components.mcp_assist.agent.aiohttp.ClientSession",
        _FakeSession,
    )

    with caplog.at_level(logging.ERROR, logger=agent_module._LOGGER.name):
        result = await agent._call_mcp_tool("sample_tool_status", {"query": "private"})

    assert result == {"error": "Tool execution failed with HTTP 500"}
    assert "secret-body" not in result["error"]
    assert "secret-body" not in caplog.text
    assert "token" not in caplog.text
    assert "[redacted]" in caplog.text


@pytest.mark.asyncio
async def test_execute_single_tool_call_records_persistent_tool_log(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """Tool names, arguments, and results should be captured for Chat Log Mode."""
    entry = profile_entry_factory(options={CONF_CHAT_LOG_MODE: True})
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_call_mcp_tool",
        AsyncMock(
            return_value={
                "content": [{"type": "text", "text": "Kitchen light turned on"}],
                "isError": False,
            }
        ),
    )
    record = {
        "id": "record-1",
        "created_at": "2026-06-01T00:00:00+00:00",
        "tools": [],
    }
    token = agent_module._PERSISTENT_CHAT_LOG_RECORD.set(record)

    try:
        result = await agent._execute_single_tool_call(
            {
                "id": "call-1",
                "function": {
                    "name": "perform_action",
                    "arguments": '{"entity_id":"light.kitchen","action":"turn_on"}',
                },
            }
        )
    finally:
        agent_module._PERSISTENT_CHAT_LOG_RECORD.reset(token)

    assert result["tool_call_id"] == "call-1"
    assert record["tools"] == [
        {
            "id": "call-1",
            "name": "perform_action",
            "started_at": record["tools"][0]["started_at"],
            "arguments": {"entity_id": "light.kitchen", "action": "turn_on"},
            "completed_at": record["tools"][0]["completed_at"],
            "result": {
                "content": [{"type": "text", "text": "Kitchen light turned on"}],
                "isError": False,
            },
            "llm_content": "Kitchen light turned on",
        }
    ]


@pytest.mark.asyncio
async def test_execute_single_tool_call_redacts_result_before_model_and_chat_log(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A tool-result canary must not reach provider output or persistent chat state."""
    canary = "not-a-real-secret-canary-12345"
    entry = profile_entry_factory(options={CONF_CHAT_LOG_MODE: True})
    agent = MCPAssistConversationEntity(hass, entry)
    monkeypatch.setattr(
        agent,
        "_call_mcp_tool",
        AsyncMock(
            return_value={
                "content": [{"type": "text", "text": f"api_key={canary}"}],
                "structuredContent": {
                    "headers": {"Authorization": f"Bearer {canary}"}
                },
            }
        ),
    )
    record = {
        "id": "record-canary",
        "created_at": "2026-06-01T00:00:00+00:00",
        "tools": [],
    }
    token = agent_module._PERSISTENT_CHAT_LOG_RECORD.set(record)

    try:
        result = await agent._execute_single_tool_call(
            {
                "id": "call-canary",
                "function": {
                    "name": "external_status",
                    "arguments": "{}",
                },
            }
        )
    finally:
        agent_module._PERSISTENT_CHAT_LOG_RECORD.reset(token)

    assert canary not in str(result)
    assert canary not in str(record)
    assert "[redacted]" in str(result)
    assert "[redacted]" in str(record)


def test_chat_log_records_native_toolresult_content(hass, profile_entry_factory) -> None:
    """HA 2026.10 ChatLog entries use ToolResultContent.result."""
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())
    add_content = Mock()
    request_chat_log = SimpleNamespace(
        async_add_assistant_content_without_tools=add_content,
    )
    token = agent_module._REQUEST_CHAT_LOG.set((agent, request_chat_log))

    try:
        agent._record_tool_result_to_chatlog(
            "call-1", "native_tool", {"items": ["kept"], "isError": True}
        )
    finally:
        agent_module._REQUEST_CHAT_LOG.reset(token)

    content = add_content.call_args.args[0]
    if hasattr(agent_module.llm, "ToolResult"):
        assert content.result.data == {"items": ["kept"], "isError": True}
        assert content.result.error is True
    else:
        assert content.tool_result == {"items": ["kept"], "isError": True}


@pytest.mark.asyncio
async def test_finish_persistent_chat_log_saves_with_manager(
    hass, profile_entry_factory
) -> None:
    """Completed chat log records should be persisted through the shared manager."""
    entry = profile_entry_factory(options={CONF_CHAT_LOG_MODE: True})
    agent = MCPAssistConversationEntity(hass, entry)
    manager = SimpleNamespace(async_record=AsyncMock())
    hass.data.setdefault(DOMAIN, {})["chat_log_manager"] = manager
    record = {
        "id": "record-1",
        "created_at": "2026-06-01T00:00:00+00:00",
        "_started_monotonic": 1.0,
        "tools": [],
    }
    token = agent_module._PERSISTENT_CHAT_LOG_RECORD.set(record)

    try:
        await agent._finish_persistent_chat_log_record(
            assistant_text="Done.",
            continue_conversation=False,
        )
    finally:
        agent_module._PERSISTENT_CHAT_LOG_RECORD.reset(token)

    manager.async_record.assert_awaited_once()
    saved = manager.async_record.await_args.args[0]
    assert saved["assistant_text"] == "Done."
    assert saved["continue_conversation"] is False
    assert saved["completed_at"]
    assert saved["_saved"] is True


@pytest.mark.asyncio
async def test_call_mcp_tool_uses_task_local_user_context(
    hass, profile_entry_factory, system_entry_factory, monkeypatch
) -> None:
    """Concurrent requests must not borrow user context from shared entity state."""
    system_entry_factory(
        data={
            CONF_INCLUDE_CURRENT_USER_IN_TOOL_CALLS: True,
            CONF_INCLUDE_HOME_LOCATION: False,
        }
    )

    async def async_get_user(user_id):
        await asyncio.sleep(0)
        return SimpleNamespace(name=f"Name {user_id}")

    monkeypatch.setattr(hass.auth, "async_get_user", async_get_user)
    entry = profile_entry_factory(data={CONF_PROFILE_NAME: "Kitchen Profile"})
    agent = MCPAssistConversationEntity(hass, entry)
    captured: list[dict[str, object]] = []

    class _FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def json(self):
            return {
                "jsonrpc": "2.0",
                "result": {
                    "content": [{"type": "text", "text": "ok"}],
                    "isError": False,
                },
            }

    class _FakeSession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json):
            del url
            captured.append(json)
            return _FakeResponse()

    monkeypatch.setattr(
        "custom_components.mcp_assist.agent.aiohttp.ClientSession",
        _FakeSession,
    )

    async def call_as(user_id: str) -> None:
        token = agent_module._REQUEST_USER_INPUT.set(
            SimpleNamespace(context=SimpleNamespace(user_id=user_id))
        )
        try:
            await agent._call_mcp_tool("sample_tool_status", {})
        finally:
            agent_module._REQUEST_USER_INPUT.reset(token)

    await asyncio.gather(call_as("user-a"), call_as("user-b"))

    contexts = {
        payload["params"]["context"]["user_id"]: payload["params"]["context"]
        for payload in captured
    }
    assert set(contexts) == {"user-a", "user-b"}
    assert contexts["user-a"]["user_name"] == "Name user-a"
    assert contexts["user-b"]["user_name"] == "Name user-b"


def test_clean_text_for_tts_removes_spaces_before_punctuation(
    hass, profile_entry_factory
) -> None:
    """Final speech text should not keep stray spaces before punctuation."""
    entry = profile_entry_factory(data={CONF_CLEAN_RESPONSES: False})
    agent = MCPAssistConversationEntity(hass, entry)

    cleaned = agent._clean_text_for_tts(
        "I can use it , the weather entity is available ."
    )

    assert cleaned == "I can use it, the weather entity is available."


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (200, "misalignment_policy_violation"),
        (403, "misalignment_policy_violation"),
        (429, "slow_down"),
        (503, "server_is_overloaded"),
    ],
)
@pytest.mark.parametrize("path", ["probe", "stream", "http", "final"])
async def test_openai_rejections_do_not_replay_requests(
    hass, profile_entry_factory, monkeypatch, status: int, code: str, path: str
) -> None:
    """Safety stops and throttling must not cause an immediate alternate request."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: "https://eu.api.openai.com/v1",
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-6-astra",
        },
        options={CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    if path != "probe":
        agent._streaming_available = True
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    execute_mock = AsyncMock()
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)
    error = {"error": {"code": code, "message": "provider error"}}
    responses = [_FakeStreamingResponse(
        ["data: " + json.dumps({"type": "error", **error["error"]})],
        payload=error, status=status, text=json.dumps(error),
    )]
    posts: list[dict] = []
    monkeypatch.setattr(
        agent_module.aiohttp, "ClientSession",
        lambda **kwargs: _FakeAnthropicSession(responses, posts),
    )
    messages = [{"role": "user", "content": "Check the lights."}]
    with pytest.raises(ProviderStreamError):
        if path == "http":
            await agent._call_llm_http(messages)
        elif path == "final":
            await agent._call_llm_without_tools(
                messages, agent._get_llm_provider(), transport="test",
                fallback_response="Must not hide the error.",
            )
        else:
            await agent._call_llm(messages)
    assert len(posts) == 1
    execute_mock.assert_not_awaited()


@pytest.mark.parametrize("stream", [False, True])
async def test_openai_preamble_retry_preserves_reasoning_and_phase(
    hass, profile_entry_factory, monkeypatch, stream: bool
) -> None:
    """A corrective continuation must replay the original commentary items intact."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-6-astra",
        },
        options={CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    agent._streaming_available = True
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[{
        "type": "function",
        "function": {"name": "discover_entities", "parameters": {}},
    }]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    first_output = [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque-state"},
        {
            "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "phase": "commentary", "content": [{"type": "output_text", "text": "I'll check."}],
        },
    ]
    final_output = [{
        "type": "message", "role": "assistant", "phase": "final_answer",
        "content": [{"type": "output_text", "text": "Which lights?"}],
    }]
    responses = []
    for output in (first_output, final_output):
        data = {"status": "completed", "output": output}
        responses.append(_FakeStreamingResponse(
            ["data: " + json.dumps({"type": "response.completed", "response": data})],
            payload=data,
        ))
    posts: list[dict] = []
    monkeypatch.setattr(
        agent_module.aiohttp, "ClientSession",
        lambda **kwargs: _FakeAnthropicSession(responses, posts),
    )
    messages = [{"role": "user", "content": "Check the lights."}]
    call = agent._call_llm_streaming if stream else agent._call_llm_http
    assert await call(messages) == "Which lights?"
    assert len(posts) == 2
    assert posts[1]["json"]["input"][1:3] == first_output
    assert len(posts[1]["json"]["input"]) == 4


@pytest.mark.parametrize(
    "outcome", ["blocked", "completed", "empty_keepalive", "truncated"]
)
async def test_openai_streaming_probe_waits_for_terminal_event(
    hass, profile_entry_factory, monkeypatch, outcome: str
) -> None:
    """Preliminary Responses events cannot establish probe success."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_MODEL_NAME: "gpt-6-astra",
        },
        options={CONF_OPENAI_API_TRANSPORT: OPENAI_API_TRANSPORT_RESPONSES},
    )
    agent = MCPAssistConversationEntity(hass, entry)
    lines = [
        "event: response.created\n",
        'data: {"type":"response.created"}\n',
        "\n",
        "event: response.in_progress\n",
        'data: {"type":"response.in_progress"}\n',
        "\n",
    ]
    if outcome == "blocked":
        lines.append('data: {"type":"error","code":"misalignment_policy_violation"}\n')
    elif outcome in {"completed", "empty_keepalive"}:
        if outcome == "empty_keepalive":
            lines.append("data:\n")
        lines.append('data: {"type":"response.completed","response":'
                     '{"status":"completed","output":[]}}\n')
    posts: list[dict] = []
    responses = [_FakeStreamingResponse(lines)]
    monkeypatch.setattr(
        agent_module.aiohttp, "ClientSession",
        lambda **kwargs: _FakeAnthropicSession(responses, posts),
    )
    if outcome == "blocked":
        with pytest.raises(ProviderStreamError, match="misalignment_policy_violation"):
            await agent._test_streaming_basic()
    else:
        assert await agent._test_streaming_basic() is (
            outcome in {"completed", "empty_keepalive"}
        )
    assert len(posts) == 1


@pytest.mark.parametrize("cached_probe", [None, False, True])
async def test_streaming_starts_with_user_request_and_ignores_old_probe_result(
    hass, profile_entry_factory, monkeypatch, cached_probe,
) -> None:
    """Real generations start immediately, including after a model change."""
    entry = profile_entry_factory(data={
        CONF_SERVER_TYPE: SERVER_TYPE_OLLAMA, CONF_MODEL_NAME: "first-example-model",
    })
    agent = MCPAssistConversationEntity(hass, entry)
    if cached_probe is not None:
        agent._streaming_available = cached_probe
    monkeypatch.setattr(agent, "_get_mcp_tools", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)
    posts: list[dict] = []
    responses = [
        _FakeStreamingResponse([
            json.dumps({"message": {"role": "assistant", "content": answer}}),
            json.dumps({"done": True}),
        ])
        for answer in ("First answer.", "Second answer.")
    ]
    monkeypatch.setattr(
        agent_module.aiohttp, "ClientSession",
        lambda **kwargs: _FakeAnthropicSession(responses, posts),
    )
    first = [{"role": "user", "content": "What is the first answer?"}]
    second = [{"role": "user", "content": "What is the second answer?"}]
    assert await agent._call_llm(first) == "First answer."
    assert len(posts) == 1
    assert posts[0]["json"]["messages"] == first
    assert posts[0]["json"]["model"] == "first-example-model"
    assert posts[0]["json"]["stream"] is True
    hass.config_entries.async_update_entry(entry, options={CONF_MODEL_NAME: "second-example-model"})
    assert await agent._call_llm(second) == "Second answer."
    assert len(posts) == 2
    assert posts[1]["json"]["messages"] == second
    assert posts[1]["json"]["model"] == "second-example-model"
    assert posts[1]["json"]["stream"] is True


@pytest.mark.asyncio
async def test_chat_stream_truncated_tool_arguments_are_not_executed(
    hass, profile_entry_factory, monkeypatch
) -> None:
    """A stream cut off mid-arguments must trigger the invalid-JSON retry, not run {}."""
    entry = profile_entry_factory(
        data={
            CONF_SERVER_TYPE: SERVER_TYPE_OPENAI,
            CONF_LMSTUDIO_URL: OPENAI_BASE_URL,
            CONF_API_KEY: "sk-test",
            CONF_MODEL_NAME: "gpt-4o-mini",
        },
        options={
            CONF_OPENAI_API_TRANSPORT: "chat_completions",
            CONF_MAX_ITERATIONS: 3,
            CONF_MAX_TOKENS: 100,
        },
    )
    agent = MCPAssistConversationEntity(hass, entry)
    agent._streaming_available = True
    monkeypatch.setattr(
        agent,
        "_get_mcp_tools",
        AsyncMock(
            return_value=[
                {
                    "type": "function",
                    "function": {
                        "name": "perform_action",
                        "description": "Control entities.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        ),
    )
    execute_mock = AsyncMock(return_value=[])
    monkeypatch.setattr(agent, "_execute_tool_calls", execute_mock)
    monkeypatch.setattr(agent, "_log_initial_llm_payload_metrics", lambda **kwargs: None)

    truncated_call = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "perform_action",
                                "arguments": '{"domain": "lock", "entity_id": "lock.fr',
                            },
                        }
                    ]
                }
            }
        ]
    }
    responses = [
        _FakeStreamingResponse(
            [
                "data: " + json.dumps(truncated_call),
                'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
                "data: [DONE]",
            ]
        ),
        _FakeStreamingResponse(
            [
                'data: {"choices":[{"delta":{"content":"Please try again."}}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                "data: [DONE]",
            ]
        ),
    ]
    posts: list[dict] = []

    def _client_session(**kwargs):
        del kwargs
        return _FakeAnthropicSession(responses, posts)

    monkeypatch.setattr(agent_module.aiohttp, "ClientSession", _client_session)

    result = await agent._call_llm_streaming(
        [{"role": "user", "content": "Unlock the front door."}]
    )

    execute_mock.assert_not_awaited()
    assert result == "Please try again."
    assert len(posts) == 2
    assert "invalid JSON arguments" in posts[1]["json"]["messages"][-1]["content"]
