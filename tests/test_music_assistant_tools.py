"""Tests for built-in Music Assistant tools."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest
from homeassistant.core import SupportsResponse
from homeassistant.helpers import entity_registry as er
from tests.ha_test_compat import MockConfigEntry

from custom_components.mcp_assist.tools.packages.music_assistant.music_assistant import MusicAssistantTool


def _add_music_assistant_entry(
    hass,
    *,
    entry_id: str = "ma_entry",
    title: str = "Music Assistant",
) -> MockConfigEntry:
    """Add a Music Assistant config entry for response-service tests."""
    entry = MockConfigEntry(
        domain="music_assistant",
        entry_id=entry_id,
        title=title,
    )
    entry.add_to_hass(hass)
    return entry


def _stub_target_resolution(
    tool: MusicAssistantTool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    entity_id: str = "media_player.kitchen",
    name: str = "Kitchen Speaker",
) -> None:
    """Stub Music Assistant target resolution for focused service-call tests."""

    async def resolve_targets(**_kwargs: Any) -> tuple[list[str], str]:
        return [entity_id], f"Resolved Music Assistant players: {name}"

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve_targets)
    monkeypatch.setattr(tool, "_friendly_names_for_entities", lambda _ids: [name])


def _stub_playback_services(hass, response):
    """Record local search/play/shuffle calls without contacting a provider."""
    calls = []

    async def search_service(call):
        calls.append(("search", dict(call.data)))
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(call)
        return response

    async def play_service(call):
        calls.append(("play", dict(call.data)))

    async def shuffle_service(call):
        calls.append(("shuffle", dict(call.data)))

    hass.services.async_register(
        "music_assistant", "search", search_service,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register("music_assistant", "play_media", play_service)
    hass.services.async_register("media_player", "shuffle_set", shuffle_service)
    return calls


@pytest.mark.parametrize("name", ["Moonbeam FM", "Moonbeem FM", "Moonbeam FM Radio"])
@pytest.mark.parametrize("nested", [False, True])
async def test_play_music_assistant_resolves_name_before_playback(hass, monkeypatch, name, nested):
    """A shortened or slightly misspelled fictional station resolves to its URI."""
    entry = _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    items = [
        {"name": "Other Sounds Radio", "uri": "library://radio/9", "media_type": "radio"},
        {"name": "Moonbeam FM Radio", "uri": "radiobrowser://radio/22",
         "media_type": "radio", "favorite": False},
        {"name": "Moonbeam FM Radio", "uri": "library://radio/2", "media_type": "radio"},
    ]
    calls = _stub_playback_services(hass, {"radio": {"items": items} if nested else items})

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": name, "shuffle": True, "enqueue": "replace",
    })

    assert result["isError"] is False
    assert calls == [
        ("search", {"config_entry_id": entry.entry_id, "name": name,
                    "media_type": "radio", "limit": 20}),
        ("play", {"media_id": "library://radio/2", "media_type": "radio",
                  "enqueue": "replace", "entity_id": ["media_player.kitchen"]}),
        ("shuffle", {"shuffle": True, "entity_id": ["media_player.kitchen"]}),
    ]


@pytest.mark.parametrize("response", [
    {"radio": []},
    {"radio": [{"name": "Distant Echo Radio", "uri": "library://radio/9"}]},
    {"radio": [{"name": "Moonbeam FMX", "uri": "library://radio/1"},
               {"name": "Moonbeam FM", "uri": "library://radio/2"}]},
    {"radio": [{"name": "Moonbeem FM", "uri": "library://radio/1"},
               {"name": "Moonbeem FMS", "uri": "library://radio/2"}]},
    {"radio": [{"name": "Moonbeam FM", "uri": "radiobrowser://radio/1"},
               {"name": "Moonbeam FM", "uri": "radiobrowser://radio/2"}]},
    {"radio": [{"name": "Moonbeam FM Radio"}]},
    {"radio": [{"name": "Moonbeam FM Radio", "uri": "Moonbeam FM"}]},
    {"radio": [{"name": "Moonbeam FM Radio", "uri": "library://radio/1",
                "media_type": "playlist"}]},
    {"radio": ["Moonbeam FM Radio"]},
    {"radio": {"items": "invalid"}},
    {"error": "search unavailable"},
    {"radio": [] , "provider": {"error": "partial results"}},
    [],
    None,
    RuntimeError("Search unavailable"),
])
async def test_play_music_assistant_fails_closed_on_uncertain_search(
    hass, monkeypatch, response
):
    """Empty, weak, ambiguous, malformed, truncated, and failed searches never play."""
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, response)

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": "Moonbeam FM", "shuffle": True,
    })

    assert result["isError"] is True
    assert "canonical URI" in result["content"][0]["text"]
    assert [service for service, _data in calls] == ["search"]


@pytest.mark.parametrize("media_id, expected", [
    ("library://radio/2", "library://radio/2"),
    ("spotify://track/example", "spotify://track/example"),
    ("https://example.invalid/stream", "https://example.invalid/stream"),
    (["filesystem_local://radio/Left;Right"], "filesystem_local://radio/Left;Right"),
    ("42", "42"),
    (["library://radio/1", "library://radio/2"], ["library://radio/1", "library://radio/2"]),
    ("library://radio/1;library://radio/2",
     ["library://radio/1", "library://radio/2"]),
])
async def test_play_music_assistant_preserves_direct_identifiers(
    hass, monkeypatch, media_id, expected
):
    """Explicit URIs, numeric IDs, and multi-item requests retain direct playback."""
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": media_id,
    })

    assert result["isError"] is False
    assert calls == [("play", {"media_id": expected, "media_type": "radio",
                                "entity_id": ["media_player.kitchen"]})]


@pytest.mark.parametrize("media_type", ["audiobook", "podcast"])
async def test_play_music_assistant_searches_spoken_media(hass, monkeypatch, media_type):
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    uri = f"example_provider://{media_type}/Spoken\u00a0Word\u200f"
    calls = _stub_playback_services(hass, {f"{media_type}s": [{"name": "Coast", "uri": uri}]})
    result = await tool.handle_call("play_music_assistant", {"media_type": media_type, "media_id": "Coast"})
    assert result["isError"] is False
    assert [name for name, _ in calls] == ["search", "play"]
    assert calls[-1][1]["media_id"] == uri


async def test_play_music_assistant_uses_folder_uri_without_search(hass, monkeypatch):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)
    uri = "filesystem_local--example://folder/Jazz Standards 👩\u200d🎤"
    for identifier in ("Coast", uri):
        result = await tool.handle_call("play_music_assistant", {"media_type": "folder", "media_id": identifier})
        assert result["isError"] is (identifier != uri)
    assert calls == [("play", {"media_type": "folder", "media_id": uri, "entity_id": ["media_player.kitchen"]})]


@pytest.mark.parametrize("character", ["\n", "\x00", "\x85", "\ud800", "\u2028", "\u2029"])
def test_music_assistant_uri_rejects_controls_and_line_breaks(character):
    assert not MusicAssistantTool._is_canonical_music_assistant_uri(f"library://track/a{character}b")


@pytest.mark.parametrize("available", [True, False])
async def test_shuffle_failure_reports_playback_already_started(hass, monkeypatch, available):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)

    async def fail_shuffle(call):
        raise ValueError("shuffle unavailable")

    progress = []
    monkeypatch.setattr(tool, "_publish_progress", lambda stage, *a, **kw: progress.append((stage, kw)))
    hass.services.async_remove("media_player", "shuffle_set")
    if available:
        hass.services.async_register("media_player", "shuffle_set", fail_shuffle)

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "track", "media_id": "library://track/2", "shuffle": True,
    })
    assert [service for service, _ in calls] == ["play"]
    message = result["content"][0]["text"].lower()
    assert result["isError"] is True
    assert "started" in message and "library://track/2" in message
    assert "media_player.kitchen" in message
    assert progress[-1][0] == "tool_complete"
    assert progress[-1][1]["success"] is False
    assert ("retry only the shuffle" if available else "shuffle is unavailable") in message
    assert "do not repeat playback" in message


async def test_play_music_assistant_resolves_each_human_readable_list_item(
    hass, monkeypatch
):
    """Every name in a multi-item request is searched before the list is played."""
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    responses = {
        "Moonbeam FM": {"radio": [
            {"name": "Moonbeam FM", "uri": "library://radio/2"},
        ]},
        "Sunrise FM": {"radio": [
            {"name": "Sunrise FM", "uri": "library://radio/3"},
        ]},
    }
    calls = _stub_playback_services(hass, lambda call: responses[call.data["name"]])

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": ["Moonbeam FM", "Sunrise FM"],
    })

    assert result["isError"] is False
    assert [service for service, _data in calls] == ["search", "search", "play"]
    assert calls[2][1]["media_id"] == ["library://radio/2", "library://radio/3"]


async def test_play_music_assistant_prefers_favorite_duplicate_station(hass, monkeypatch):
    """Equivalent provider copies collapse to one station and prefer the favorite URI."""
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, {"radio": [
        {"name": "Moonbeam FM Radio", "uri": "radiobrowser://radio/22",
         "favorite": False},
        {"name": "Moonbeam FM", "uri": "library://radio/2", "favorite": True},
    ]})

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": "Moonbeam FM",
    })

    assert result["isError"] is False
    assert [service for service, _data in calls] == ["search", "play"]
    assert calls[1][1]["media_id"] == "library://radio/2"


async def test_play_music_assistant_never_prefers_a_constraint_mismatch(
    hass, monkeypatch
):
    """Favorite status cannot revive a same-name result rejected by constraints."""
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, {"radio": [
        {"name": "Moonbeam FM", "uri": "library://radio/2", "favorite": False,
         "artists": [{"name": "Example Broadcaster"}]},
        {"name": "Moonbeam FM", "uri": "radiobrowser://radio/22", "favorite": True,
         "artists": [{"name": "Different Broadcaster"}]},
    ]})

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": "Moonbeam FM",
        "artist": "Example Broadcaster",
    })

    assert result["isError"] is False
    assert [service for service, _data in calls] == ["search", "play"]
    assert calls[1][1]["media_id"] == "library://radio/2"


@pytest.mark.parametrize("missing_artist", [False, True])
async def test_play_music_assistant_verifies_artist_and_album_constraints(
    hass, monkeypatch, missing_artist
):
    """Search constraints must also be evidenced by the selected media item's metadata."""
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    item = {"name": "Paper Stars", "uri": "library://track/2", "media_type": "track",
            "album": {"name": "Folded Sky"}}
    if not missing_artist:
        item["artists"] = [{"name": "The Example Band"}]
    calls = _stub_playback_services(hass, {"tracks": [item]})

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "track", "media_id": "Paper Stars", "artist": "The Example Band",
        "album": "Folded Sky",
    })

    assert result["isError"] is missing_artist
    assert calls[0][1]["artist"] == "The Example Band"
    assert calls[0][1]["album"] == "Folded Sky"
    assert [service for service, _data in calls] == (
        ["search"] if missing_artist else ["search", "play"]
    )


async def test_play_music_assistant_search_uses_target_instance(hass, monkeypatch):
    """Multiple configured servers are disambiguated using the selected player's entry."""
    entry = _add_music_assistant_entry(hass)
    _add_music_assistant_entry(hass, entry_id="ma_other", title="Other")
    registry = er.async_get(hass)
    entity = registry.async_get_or_create(
        "media_player", "music_assistant", "example", config_entry=entry,
    )
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch, entity_id=entity.entity_id)
    item = {"name": "Moonbeam FM", "uri": "library://radio/2"}
    calls = _stub_playback_services(hass, {"radio": [item, item]})

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": "Moonbeam FM",
    })

    assert result["isError"] is False
    assert calls[0][1]["config_entry_id"] == entry.entry_id


async def test_play_music_assistant_without_search_does_not_fall_back(hass, monkeypatch):
    """An unavailable search service cannot send a guessed name to playback."""
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)
    hass.services.async_remove("music_assistant", "search")

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "radio", "media_id": "Moonbeam FM",
    })

    assert result["isError"] is True
    assert calls == []


@pytest.mark.asyncio
async def test_control_music_assistant_player_routes_pause_to_media_player_service(
    hass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pause should use the Music Assistant resolver and media_player pause service."""
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = []

    async def pause_service(call):
        calls.append(dict(call.data))

    hass.services.async_register("media_player", "media_pause", pause_service)

    result = await tool.handle_call(
        "control_music_assistant_player",
        {"action": "pause", "media_player": "Kitchen"},
    )

    assert result["isError"] is False
    assert calls == [{"entity_id": ["media_player.kitchen"]}]
    assert "Completed Music Assistant pause" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_control_music_assistant_player_sets_volume_as_media_player_level(
    hass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """set_volume should accept 0-100 and call Home Assistant's 0-1 volume API."""
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = []

    async def volume_service(call):
        calls.append(dict(call.data))

    hass.services.async_register("media_player", "volume_set", volume_service)

    result = await tool.handle_call(
        "control_music_assistant_player",
        {
            "action": "set_volume",
            "media_player": "Kitchen",
            "volume_level": 42,
        },
    )

    assert result["isError"] is False
    assert calls == [
        {
            "entity_id": ["media_player.kitchen"],
            "volume_level": 0.42,
        }
    ]
    assert "Volume: 42%." in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_control_music_assistant_player_skips_from_current_position(
    hass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """skip should seek relative to the player's current playback position."""
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = []
    updated_at = datetime.now(timezone.utc) - timedelta(seconds=30)
    hass.states.async_set(
        "media_player.kitchen",
        "playing",
        {
            "friendly_name": "Kitchen Speaker",
            "media_position": 60,
            "media_position_updated_at": updated_at,
        },
    )

    async def seek_service(call):
        calls.append(dict(call.data))

    hass.services.async_register("media_player", "media_seek", seek_service)

    result = await tool.handle_call(
        "control_music_assistant_player",
        {
            "action": "skip",
            "media_player": "Kitchen",
            "seconds": -15,
        },
    )

    assert result["isError"] is False
    assert len(calls) == 1
    assert calls[0]["entity_id"] == "media_player.kitchen"
    assert calls[0]["seek_position"] >= 70


@pytest.mark.asyncio
async def test_transfer_music_assistant_queue_requires_distinct_single_targets(
    hass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queue transfer should resolve source and target players before service call."""
    tool = MusicAssistantTool(hass)
    calls = []

    async def resolve_targets(**kwargs: Any) -> tuple[list[str], str]:
        if kwargs.get("media_player") == "Kitchen":
            return ["media_player.kitchen"], "Resolved Music Assistant players: Kitchen"
        if kwargs.get("media_player") == "Office":
            return ["media_player.office"], "Resolved Music Assistant players: Office"
        return [], ""

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve_targets)
    monkeypatch.setattr(
        tool,
        "_friendly_names_for_entities",
        lambda ids: [
            "Kitchen Speaker" if entity_id == "media_player.kitchen" else "Office Speaker"
            for entity_id in ids
        ],
    )

    async def transfer_service(call):
        calls.append(dict(call.data))

    hass.services.async_register(
        "music_assistant",
        "transfer_queue",
        transfer_service,
    )

    result = await tool.handle_call(
        "transfer_music_assistant_queue",
        {
            "source_media_player": "Kitchen",
            "media_player": "Office",
            "auto_play": True,
        },
    )

    assert result["isError"] is False
    assert calls == [
        {
            "entity_id": "media_player.office",
            "source_player": "media_player.kitchen",
            "auto_play": True,
        }
    ]
    assert "Transferred Music Assistant queue" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_transfer_music_assistant_queue_allows_inferred_source(
    hass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queue transfer may omit source so Music Assistant can infer the active queue."""
    tool = MusicAssistantTool(hass)
    service_calls = []
    resolver_calls = []

    async def resolve_targets(**kwargs: Any) -> tuple[list[str], str]:
        resolver_calls.append(kwargs)
        if kwargs.get("media_player") == "Office":
            return ["media_player.office"], "Resolved Music Assistant players: Office"
        return [], ""

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve_targets)
    monkeypatch.setattr(
        tool,
        "_friendly_names_for_entities",
        lambda ids: ["Office Speaker" for _entity_id in ids],
    )

    async def transfer_service(call):
        service_calls.append(dict(call.data))

    hass.services.async_register(
        "music_assistant",
        "transfer_queue",
        transfer_service,
    )

    result = await tool.handle_call(
        "transfer_music_assistant_queue",
        {
            "media_player": "Office",
        },
    )

    assert result["isError"] is False
    assert service_calls == [{"entity_id": "media_player.office"}]
    assert resolver_calls == [
        {
            "area": None,
            "floor": None,
            "label": None,
            "media_player": "Office",
        }
    ]
    assert "Transferred active Music Assistant queue to Office Speaker" in result["content"][0]["text"]


def test_music_assistant_search_and_library_schemas_include_library_media_types(
    hass,
) -> None:
    """Search and library discovery should expose Music Assistant library types."""
    tool = MusicAssistantTool(hass)
    definitions = {definition["name"]: definition for definition in tool.get_tool_definitions()}

    search_schema = definitions["search_music_assistant"]["inputSchema"]["properties"][
        "media_type"
    ]
    library_schema = definitions["get_music_assistant_library"]["inputSchema"][
        "properties"
    ]["media_type"]
    playback_schema = definitions["play_music_assistant"]["inputSchema"]["properties"][
        "media_type"
    ]

    search_types = set(search_schema["oneOf"][0]["enum"])
    search_array_types = set(search_schema["oneOf"][1]["items"]["enum"])
    library_types = set(library_schema["enum"])
    playback_types = set(playback_schema["enum"])

    assert {"audiobook", "podcast", "playlist"}.issubset(search_types)
    assert {"audiobooks", "podcasts", "playlists"}.issubset(search_types)
    assert search_types == search_array_types
    assert {"audiobook", "podcast", "playlist"}.issubset(library_types)
    assert {"audiobooks", "podcasts", "playlists"}.issubset(library_types)
    assert playback_types == {"track", "album", "artist", "playlist", "radio",
                              "audiobook", "podcast", "folder"}
    assert "podcasts" not in playback_types


@pytest.mark.asyncio
async def test_get_music_assistant_library_supports_podcast_media_type(hass) -> None:
    """Library browsing should pass podcast media types to Music Assistant."""
    entry = _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    calls = []

    async def get_library_service(call):
        calls.append(dict(call.data))
        return {"items": [{"name": "The Helpful Home"}]}

    hass.services.async_register(
        "music_assistant",
        "get_library",
        get_library_service,
        supports_response=SupportsResponse.ONLY,
    )

    result = await tool.handle_call(
        "get_music_assistant_library",
        {"media_type": "podcasts", "limit": 5, "offset": 2},
    )

    assert result["isError"] is False
    assert calls == [
        {
            "config_entry_id": entry.entry_id,
            "media_type": "podcast",
            "limit": 5,
            "offset": 2,
        }
    ]
    assert result["response"] == {"items": [{"name": "The Helpful Home"}]}


@pytest.mark.asyncio
async def test_search_music_assistant_supports_audiobook_and_podcast_filters(
    hass,
) -> None:
    """Search should normalize audiobook and podcast media type filters."""
    entry = _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    calls = []

    async def search_service(call):
        calls.append(dict(call.data))
        return {
            "podcast": {"items": [{"name": "The Helpful Home"}]},
            "audiobook": {"items": [{"name": "A Calm Manual"}]},
        }

    hass.services.async_register(
        "music_assistant",
        "search",
        search_service,
        supports_response=SupportsResponse.ONLY,
    )

    result = await tool.handle_call(
        "search_music_assistant",
        {
            "name": "home",
            "media_type": ["podcasts", "audiobooks", "podcast"],
            "library_only": True,
            "limit": 3,
        },
    )

    assert result["isError"] is False
    assert calls == [
        {
            "config_entry_id": entry.entry_id,
            "name": "home",
            "limit": 3,
            "media_type": ["podcast", "audiobook"],
            "library_only": True,
        }
    ]
    assert "The Helpful Home" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_search_music_assistant_can_search_within_native_media_result(
    hass, monkeypatch
) -> None:
    """A copied native media result scopes search to its Music Assistant player."""
    entry = _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    resolver = AsyncMock(return_value=(["media_player.office"], "Resolved Office"))
    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolver)
    responses = [{"media_player.office": {"result": [{"title": "Example track"}]}}]
    calls = []

    async def search_media_service(call):
        calls.append(dict(call.data))
        return responses[0]

    hass.services.async_register(
        "media_player",
        "search_media",
        search_media_service,
        supports_response=SupportsResponse.ONLY,
    )

    result = await tool.handle_call(
        "search_music_assistant",
        {
            "name": "track",
            "config_entry_id": entry.entry_id,
            "within_media_content_id": "artist/example",
            "within_media_content_type": "artist",
            "media_player": "Office",
        },
    )

    assert result["isError"] is False
    assert result["response"] == {
        "media_player.office": {"result": [{"title": "Example track"}]}
    }
    resolver.assert_awaited_once_with(
        area=None,
        floor=None,
        label=None,
        media_player="Office",
        config_entry_id=entry.entry_id,
    )
    expected_service_data = {
            "entity_id": ["media_player.office"],
            "search_query": "track",
            "media_content_id": "artist/example",
            "media_content_type": "artist",
        }
    assert calls == [expected_service_data]

    service_error = {"media_player.office": {"error": "search unavailable"}}
    responses[0] = service_error
    error_result = await tool.handle_call(
        "search_music_assistant",
        {
            "name": "track",
            "config_entry_id": entry.entry_id,
            "within_media_content_id": "artist/example",
            "within_media_content_type": "artist",
            "media_player": "Office",
        },
    )
    assert error_result["isError"] is True
    assert error_result["response"] == service_error
    assert "❌ Home Assistant returned an error" in error_result["content"][0]["text"]
    assert calls == [expected_service_data, expected_service_data]


@pytest.mark.parametrize("selector", [None, "media_player.office"])
async def test_contextual_search_uses_real_catalog_and_selected_instance(
    hass, monkeypatch, selector
):
    """Registry-backed searches keep only exposed players in the chosen instance."""
    entry = _add_music_assistant_entry(hass)
    other = _add_music_assistant_entry(hass, entry_id="ma_other", title="Other")
    registry = er.async_get(hass)
    for name, config_entry in [("office", entry), ("hidden", entry), ("other", other)]:
        entity = registry.async_get_or_create(
            "media_player", "music_assistant", name,
            suggested_object_id=name, config_entry=config_entry,
        )
        hass.states.async_set(entity.entity_id, "idle", {"friendly_name": name.title()})
    monkeypatch.setattr(
        "custom_components.mcp_assist.tools.packages.music_assistant.music_assistant.async_should_expose",
        lambda _hass, _assistant, entity_id: entity_id != "media_player.hidden",
    )
    tool = MusicAssistantTool(hass)
    calls = []
    response = {"media_player.office": {"result": [{
        "title": "Example Track", "media_content_id": "track/example",
        "media_content_type": "track",
    }]}}

    async def search_service(call):
        calls.append(dict(call.data))
        return response

    hass.services.async_register(
        "media_player", "search_media", search_service,
        supports_response=SupportsResponse.ONLY,
    )
    arguments = {
        "name": "track", "config_entry_id": entry.entry_id,
        "within_media_content_id": "artist/example",
        "within_media_content_type": "artist",
    }
    if selector:
        arguments["media_player"] = selector
    result = await tool.handle_call("search_music_assistant", arguments)
    assert result["isError"] is False
    assert result["response"] == response
    assert calls == [{
        "entity_id": ["media_player.office"], "search_query": "track",
        "media_content_id": "artist/example", "media_content_type": "artist",
    }]

    arguments["media_player"] = "media_player.other"
    rejected = await tool.handle_call("search_music_assistant", arguments)
    assert rejected["isError"] is True
    assert len(calls) == 1


# --- Per-user (Music Assistant 2.11) scoping -------------------------------------------

import sys  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from enum import StrEnum  # noqa: E402
from types import ModuleType, SimpleNamespace  # noqa: E402

from homeassistant.config_entries import ConfigEntryState  # noqa: E402
from homeassistant.core import Context  # noqa: E402

from custom_components.mcp_assist.request_context import (  # noqa: E402
    REQUEST_HA_CONTEXT,
    HAContextScope,
)
from custom_components.mcp_assist.tools.packages.music_assistant import (  # noqa: E402
    music_assistant as ma_module,
)


@contextmanager
def _as_user(user_id: str | None, tool_name: str = "search_music_assistant"):
    """Run like MCP Assist's in-process dispatch for the given HA user."""
    token = REQUEST_HA_CONTEXT.set(HAContextScope(Context(user_id=user_id), tool_name))
    try:
        yield
    finally:
        REQUEST_HA_CONTEXT.reset(token)


class _UserNotFoundError(Exception):
    pass


class _InvalidCommand(Exception):
    pass


class _InvalidDataError(Exception):
    pass


class _InsufficientPermissions(Exception):
    pass


class _AlbumType(StrEnum):
    """Stand-in for music_assistant_models.enums.AlbumType."""

    ALBUM = "album"
    SINGLE = "single"
    EP = "ep"
    COMPILATION = "compilation"


def _install_fake_music_assistant_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide the small client/model surface the per-user library path imports."""
    schemas = ModuleType("homeassistant.components.music_assistant.schemas")
    schemas.LIBRARY_RESULTS_SCHEMA = lambda value: value
    schemas.media_item_dict_from_mass_item = lambda _mass, item: dict(item)
    auth = ModuleType("music_assistant_models.auth")
    auth.AuthProviderType = SimpleNamespace(HOME_ASSISTANT=SimpleNamespace(value="homeassistant"))
    enums = ModuleType("music_assistant_models.enums")
    enums.AlbumType = _AlbumType
    errors = ModuleType("music_assistant_models.errors")
    errors.UserNotFoundError = _UserNotFoundError
    errors.InvalidCommand = _InvalidCommand
    errors.InvalidDataError = _InvalidDataError
    for name, module in {
        "homeassistant.components.music_assistant.schemas": schemas,
        "music_assistant_models": ModuleType("music_assistant_models"),
        "music_assistant_models.auth": auth,
        "music_assistant_models.enums": enums,
        "music_assistant_models.errors": errors,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def loaded_ma_entry(hass):
    """Add a Music Assistant entry that looks loaded, then unmark it before teardown."""
    entries = []

    def _factory(*, schema_version, get_library_tracks):
        entry = _add_music_assistant_entry(hass)
        entry.mock_state(hass, ConfigEntryState.LOADED)
        entry.runtime_data = SimpleNamespace(
            mass=SimpleNamespace(
                server_info=SimpleNamespace(schema_version=schema_version),
                music=SimpleNamespace(get_library_tracks=get_library_tracks),
            )
        )
        entries.append(entry)
        return entry

    yield _factory
    for entry in entries:
        entry.mock_state(hass, ConfigEntryState.NOT_LOADED)


def _register_shared_library_service(hass, calls):
    async def get_library(call):
        calls.append((dict(call.data), call.context.user_id))
        return {"items": [{"name": "Shared Song", "uri": "library://track/1"}]}

    hass.services.async_register(
        "music_assistant", "get_library", get_library,
        supports_response=SupportsResponse.ONLY,
    )


async def test_music_assistant_services_run_as_the_dispatching_user(hass, monkeypatch):
    """Native identity is forwarded only inside MCP Assist's own dispatch scope."""
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    seen = []

    async def search(call):
        seen.append(call.context.user_id)
        return {"tracks": []}

    hass.services.async_register(
        "music_assistant", "search", search, supports_response=SupportsResponse.ONLY
    )
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 11)

    with _as_user("user-a"):
        scoped = await tool.handle_call("search_music_assistant", {"name": "Song"})
    shared = await tool.handle_call("search_music_assistant", {"name": "Song"})
    with _as_user(None):
        satellite = await tool.handle_call("search_music_assistant", {"name": "Song"})

    assert seen == ["user-a", None, None]
    assert scoped["user_scope"]["scope"] == "user_or_shared"
    assert "User scope:" in scoped["content"][0]["text"].splitlines()[1]
    assert shared["user_scope"]["scope"] == "shared"
    assert shared["user_scope"]["reason"] == "no_home_assistant_user"
    assert satellite["user_scope"]["reason"] == "no_home_assistant_user"


async def test_search_reports_shared_scope_on_older_home_assistant(hass, monkeypatch):
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)

    async def search(call):
        return {"tracks": []}

    hass.services.async_register(
        "music_assistant", "search", search, supports_response=SupportsResponse.ONLY
    )
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 10)
    with _as_user("user-a"):
        result = await tool.handle_call("search_music_assistant", {"name": "Song"})
    assert result["user_scope"] == {
        "scope": "shared",
        "reason": "home_assistant_unsupported",
        "detail": result["user_scope"]["detail"],
    }


async def test_play_music_assistant_reports_user_scope(hass, monkeypatch):
    _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    played = []

    async def play(call):
        played.append(call.context.user_id)

    hass.services.async_register("music_assistant", "play_media", play)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 8)
    with _as_user("user-a", "play_music_assistant"):
        result = await tool.handle_call(
            "play_music_assistant",
            {"media_type": "track", "media_id": "library://track/7"},
        )
    assert played == ["user-a"]
    assert not result["isError"]
    assert result["user_scope"]["scope"] == "user_or_shared"


async def test_library_reads_the_requesting_users_own_favorites(hass, monkeypatch, loaded_ma_entry):
    _install_fake_music_assistant_modules(monkeypatch)
    calls = []

    async def get_library_tracks(**kwargs):
        calls.append(kwargs)
        return [{"name": "My Song", "uri": "library://track/9", "favorite": True}]

    loaded_ma_entry(schema_version=133, get_library_tracks=get_library_tracks)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    with _as_user("user-a", "get_music_assistant_library"):
        result = await tool.handle_call(
            "get_music_assistant_library", {"media_type": "track", "favorite": True}
        )

    assert shared_calls == []
    assert calls == [{
        "favorite": True,
        "search": None,
        "limit": 25,
        "offset": 0,
        "order_by": "name",
        "user": {"provider": "homeassistant", "user_id": "user-a", "required": True},
    }]
    assert result["user_scope"]["scope"] == "user"
    assert result["response"]["items"][0]["name"] == "My Song"
    assert "My Song" in result["content"][0]["text"]


async def test_library_falls_back_to_shared_view_for_unlinked_users(hass, monkeypatch, loaded_ma_entry):
    _install_fake_music_assistant_modules(monkeypatch)

    async def get_library_tracks(**kwargs):
        raise _UserNotFoundError("no link")

    loaded_ma_entry(schema_version=133, get_library_tracks=get_library_tracks)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    with _as_user("user-a", "get_music_assistant_library"):
        result = await tool.handle_call("get_music_assistant_library", {"media_type": "track"})

    assert [data.get("username") for data, _user in shared_calls] == [None]
    assert result["user_scope"]["scope"] == "shared"
    assert result["user_scope"]["reason"] == "no_linked_music_assistant_user"
    assert "Shared Song" in result["content"][0]["text"]


async def test_library_permission_denial_never_widens_to_shared_view(hass, monkeypatch, loaded_ma_entry):
    _install_fake_music_assistant_modules(monkeypatch)

    async def get_library_tracks(**kwargs):
        raise _InsufficientPermissions("denied")

    loaded_ma_entry(schema_version=133, get_library_tracks=get_library_tracks)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    with _as_user("user-a", "get_music_assistant_library"):
        result = await tool.handle_call("get_music_assistant_library", {"media_type": "track"})

    assert shared_calls == []
    assert result["isError"] is True
    assert "❌ Error" in result["content"][0]["text"]
    assert "user_scope" not in result


@pytest.mark.parametrize("schema_version", [None, 65])
async def test_library_uses_shared_service_before_music_assistant_2_11(
    hass, monkeypatch, loaded_ma_entry, schema_version
):
    _install_fake_music_assistant_modules(monkeypatch)
    calls = []

    async def get_library_tracks(**kwargs):
        calls.append(kwargs)
        return []

    loaded_ma_entry(schema_version=schema_version, get_library_tracks=get_library_tracks)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    with _as_user("user-a", "get_music_assistant_library"):
        result = await tool.handle_call("get_music_assistant_library", {"media_type": "track"})

    assert calls == []
    assert len(shared_calls) == 1
    assert result["user_scope"]["reason"] == "music_assistant_unsupported"


async def test_library_without_a_user_keeps_the_shared_service(hass, monkeypatch, loaded_ma_entry):
    _install_fake_music_assistant_modules(monkeypatch)
    calls = []

    async def get_library_tracks(**kwargs):
        calls.append(kwargs)
        return []

    loaded_ma_entry(schema_version=133, get_library_tracks=get_library_tracks)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    result = await tool.handle_call("get_music_assistant_library", {"media_type": "track"})

    assert calls == []
    assert shared_calls[0][1] is None
    assert result["user_scope"]["reason"] == "no_home_assistant_user"


async def test_agent_dispatches_music_assistant_in_process_with_native_identity(
    hass, profile_entry_factory, system_entry_factory
):
    """The model's own calls carry the native user; nothing is read from HTTP context."""
    import asyncio
    from custom_components.mcp_assist.agent import MCPAssistConversationEntity
    from custom_components.mcp_assist.const import CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT
    from custom_components.mcp_assist.request_context import current_ha_context

    system_entry_factory(data={CONF_ENABLE_MUSIC_ASSISTANT_SUPPORT: True})
    agent = MCPAssistConversationEntity(hass, profile_entry_factory())
    captured = []

    async def handle(params):
        await asyncio.sleep(0)
        captured.append(current_ha_context().user_id)
        return {"content": [{"type": "text", "text": "ok"}]}

    hass.data.setdefault("mcp_assist", {})["shared_mcp_server"] = SimpleNamespace(
        handle_tool_call=handle
    )

    async def call_as(user_id):
        await agent._call_mcp_tool(
            "search_music_assistant", {"name": "Song"},
            SimpleNamespace(context=Context(user_id=user_id)),
        )

    await asyncio.gather(call_as("user-a"), call_as("user-b"))
    assert sorted(captured) == ["user-a", "user-b"]
    assert REQUEST_HA_CONTEXT.get() is None


def _ma_client_with_albums(calls):
    async def get_library_albums(**kwargs):
        calls.append(kwargs)
        return [{"name": "My EP", "uri": "library://album/3"}]

    return get_library_albums


async def test_library_album_type_filter_stays_in_the_users_view(
    hass, monkeypatch, loaded_ma_entry
):
    _install_fake_music_assistant_modules(monkeypatch)
    calls = []
    entry = loaded_ma_entry(schema_version=133, get_library_tracks=None)
    entry.runtime_data.mass.music.get_library_albums = _ma_client_with_albums(calls)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    with _as_user("user-a", "get_music_assistant_library"):
        result = await tool.handle_call(
            "get_music_assistant_library", {"media_type": "album", "album_type": "EP"}
        )

    assert shared_calls == []
    assert calls[0]["album_types"] == [_AlbumType.EP]
    assert calls[0]["user"]["user_id"] == "user-a"
    assert result["user_scope"]["scope"] == "user"


async def _add_user(hass, *, admin: bool, allowed: set[str]):
    from homeassistant.auth.models import Group

    policy = {"entities": {"entity_ids": {entity_id: True for entity_id in allowed}}}
    user = await hass.auth.async_create_user("Listener", group_ids=[])
    user.groups = [Group(name="Listeners", policy=policy)]
    user.is_owner = admin
    assert user.is_admin is admin
    return user


def _register_transfer_service(hass, calls):
    async def transfer(call):
        calls.append(dict(call.data))

    hass.services.async_register("music_assistant", "transfer_queue", transfer)


async def _resolve_named(**kwargs):
    value = kwargs.get("media_player")
    return [value], f"Resolved {value}"


@pytest.mark.parametrize("source", ["media_player.den", None])
async def test_transfer_requires_control_of_the_source_queue(hass, monkeypatch, source):
    """Music Assistant clears the source queue, so the user must control it too."""
    tool = MusicAssistantTool(hass)
    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", _resolve_named)
    monkeypatch.setattr(tool, "_friendly_names_for_entities", lambda ids: list(ids))
    monkeypatch.setattr(
        tool,
        "_get_music_assistant_player_catalog",
        lambda: [{"entity_id": "media_player.den"}, {"entity_id": "media_player.kitchen"}],
    )
    calls = []
    _register_transfer_service(hass, calls)
    user = await _add_user(hass, admin=False, allowed={"media_player.kitchen"})
    args = {"media_player": "media_player.kitchen"}
    if source:
        args["source_media_player"] = source

    with _as_user(user.id, "transfer_music_assistant_queue"):
        result = await tool.handle_call("transfer_music_assistant_queue", args)

    assert calls == []
    assert result["isError"] is True


async def test_transfer_allows_a_source_the_user_controls(hass, monkeypatch):
    tool = MusicAssistantTool(hass)
    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", _resolve_named)
    monkeypatch.setattr(tool, "_friendly_names_for_entities", lambda ids: list(ids))
    calls = []
    _register_transfer_service(hass, calls)
    user = await _add_user(
        hass, admin=False, allowed={"media_player.kitchen", "media_player.den"}
    )

    with _as_user(user.id, "transfer_music_assistant_queue"):
        result = await tool.handle_call(
            "transfer_music_assistant_queue",
            {"media_player": "media_player.kitchen", "source_media_player": "media_player.den"},
        )

    assert not result["isError"]
    assert calls == [{"entity_id": "media_player.kitchen", "source_player": "media_player.den"}]


async def test_library_falls_back_when_the_bundled_client_lacks_user(
    hass, monkeypatch, loaded_ma_entry
):
    """Home Assistant 2026.7 and older bundle a client whose library calls lack user."""
    _install_fake_music_assistant_modules(monkeypatch)
    calls = []

    async def get_library_tracks(favorite=None, search=None, limit=None, offset=None,
                                 order_by=None, provider=None):
        calls.append("called")
        return []

    loaded_ma_entry(schema_version=133, get_library_tracks=get_library_tracks)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    with _as_user("user-a", "get_music_assistant_library"):
        result = await tool.handle_call("get_music_assistant_library", {"media_type": "track"})

    assert calls == []
    assert len(shared_calls) == 1
    assert not result["isError"]
    assert result["user_scope"]["reason"] == "music_assistant_unsupported"


async def test_transfer_lets_an_admin_omit_the_source(hass, monkeypatch):
    tool = MusicAssistantTool(hass)
    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", _resolve_named)
    monkeypatch.setattr(tool, "_friendly_names_for_entities", lambda ids: list(ids))
    calls = []
    _register_transfer_service(hass, calls)
    user = await _add_user(hass, admin=True, allowed=set())

    with _as_user(user.id, "transfer_music_assistant_queue"):
        result = await tool.handle_call(
            "transfer_music_assistant_queue", {"media_player": "media_player.kitchen"}
        )

    assert not result["isError"]
    assert calls == [{"entity_id": "media_player.kitchen"}]


async def test_play_reports_both_scopes_when_lookup_is_shared(hass, monkeypatch):
    """Home Assistant 2026.8 to 2026.10 plays as the user but looks names up shared."""
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)

    async def resolve(media_id, media_type, player_ids, args):
        return "library://track/7"

    async def play(call):
        return None

    monkeypatch.setattr(tool, "_resolve_playback_media", resolve)
    hass.services.async_register("music_assistant", "play_media", play)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 9)
    with _as_user("user-a", "play_music_assistant"):
        result = await tool.handle_call(
            "play_music_assistant", {"media_type": "track", "media_id": "My Song"}
        )

    assert not result["isError"]
    assert result["user_scope"]["scope"] == "user_or_shared"
    assert result["user_scope"]["lookup_scope"] == "shared"
    assert result["user_scope"]["lookup_reason"] == "home_assistant_unsupported"


@pytest.mark.parametrize(("schema_version", "expected"), [(65, "shared"), (133, "user_or_shared")])
async def test_play_reports_shared_on_music_assistant_before_2_11(
    hass, monkeypatch, loaded_ma_entry, schema_version, expected
):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    loaded_ma_entry(schema_version=schema_version, get_library_tracks=None)

    async def play(call):
        return None

    hass.services.async_register("music_assistant", "play_media", play)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 11)
    with _as_user("user-a", "play_music_assistant"):
        result = await tool.handle_call(
            "play_music_assistant",
            {"media_type": "track", "media_id": "library://track/7"},
        )

    assert not result["isError"]
    assert result["user_scope"]["scope"] == expected


def _loaded_entry_with_schema(hass, schema_version, entry_id):
    entry = _add_music_assistant_entry(hass, entry_id=entry_id)
    entry.mock_state(hass, ConfigEntryState.LOADED)
    entry.runtime_data = SimpleNamespace(
        mass=SimpleNamespace(server_info=SimpleNamespace(schema_version=schema_version))
    )
    return entry


@pytest.mark.parametrize(
    ("loaded", "unloaded", "selected", "expected"),
    [
        ([], [], None, False),
        ([None], [], None, False),
        (["text"], [], None, False),
        ([65], [], None, True),
        ([65, 133], [], None, False),
        ([65], [133], None, True),
        ([65, 133], [], 0, True),
        ([65, 133], [], 1, False),
    ],
)
async def test_servers_lack_users_only_when_every_server_in_scope_is_old(
    hass, loaded, unloaded, selected, expected
):
    entries = [
        _loaded_entry_with_schema(hass, version, f"ma_loaded_{index}")
        for index, version in enumerate(loaded)
    ]
    for index, version in enumerate(unloaded):
        entry = _add_music_assistant_entry(hass, entry_id=f"ma_unloaded_{index}")
        entry.runtime_data = SimpleNamespace(
            mass=SimpleNamespace(server_info=SimpleNamespace(schema_version=version))
        )
    tool = MusicAssistantTool(hass)
    try:
        entry_id = entries[selected].entry_id if selected is not None else None
        assert tool._music_assistant_servers_lack_users(entry_id) is expected
    finally:
        for entry in entries:
            entry.mock_state(hass, ConfigEntryState.NOT_LOADED)


@pytest.mark.parametrize(("target", "expected"), [("ma_old", "shared"), ("ma_new", "user_or_shared")])
async def test_search_scope_follows_the_server_it_used(hass, monkeypatch, target, expected):
    entries = [
        _loaded_entry_with_schema(hass, 65, "ma_old"),
        _loaded_entry_with_schema(hass, 133, "ma_new"),
    ]
    tool = MusicAssistantTool(hass)

    async def search(call):
        return {"tracks": []}

    hass.services.async_register(
        "music_assistant", "search", search, supports_response=SupportsResponse.ONLY
    )
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 11)
    try:
        with _as_user("user-a"):
            result = await tool.handle_call(
                "search_music_assistant", {"name": "Song", "config_entry_id": target}
            )
    finally:
        for entry in entries:
            entry.mock_state(hass, ConfigEntryState.NOT_LOADED)
    assert not result["isError"]
    assert result["user_scope"]["scope"] == expected


@pytest.mark.parametrize(
    ("within_id", "within_type", "expected"),
    [
        ("library://album/1", "album", "shared"),
        ("library://playlist/1", "playlist", "shared"),
        ("library://artist/1", "artist", "user_or_shared"),
    ],
)
async def test_contextual_album_and_playlist_searches_report_shared(
    hass, monkeypatch, within_id, within_type, expected
):
    """Home Assistant searches album and playlist contents without the user."""
    entry = _add_music_assistant_entry(hass)
    tool = MusicAssistantTool(hass)
    resolver = AsyncMock(return_value=(["media_player.office"], "Resolved Office"))
    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolver)

    async def search_media_service(call):
        return {"media_player.office": {"result": []}}

    hass.services.async_register(
        "media_player", "search_media", search_media_service,
        supports_response=SupportsResponse.ONLY,
    )
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 12)
    with _as_user("user-a", "search_music_assistant"):
        result = await tool.handle_call(
            "search_music_assistant",
            {
                "name": "track",
                "config_entry_id": entry.entry_id,
                "within_media_content_id": within_id,
                "within_media_content_type": within_type,
                "media_player": "Office",
            },
        )

    assert result["isError"] is False
    assert result["user_scope"]["scope"] == expected


async def test_shared_library_fallback_sends_album_type_as_a_list(hass):
    """Home Assistant's get_library schema takes a list of album types."""
    _add_music_assistant_entry(hass)
    calls = []
    _register_shared_library_service(hass, calls)
    tool = MusicAssistantTool(hass)

    result = await tool.handle_call(
        "get_music_assistant_library", {"media_type": "album", "album_type": "ep"}
    )

    assert not result["isError"]
    assert calls[0][0]["album_type"] == ["ep"]


async def test_play_scope_uses_the_targeted_players_server(hass, monkeypatch):
    """An unrelated 2.11 server does not make a pre-2.11 player look per-user."""
    entries = [
        _loaded_entry_with_schema(hass, 65, "ma_old"),
        _loaded_entry_with_schema(hass, 133, "ma_new"),
    ]
    er.async_get(hass).async_get_or_create(
        "media_player", "music_assistant", "old_kitchen",
        config_entry=entries[0], suggested_object_id="old_kitchen",
    )
    tool = MusicAssistantTool(hass)

    async def resolve(**kwargs):
        return ["media_player.old_kitchen"], "Resolved Old Kitchen"

    async def play(call):
        return None

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve)
    hass.services.async_register("music_assistant", "play_media", play)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 11)
    try:
        with _as_user("user-a", "play_music_assistant"):
            result = await tool.handle_call(
                "play_music_assistant",
                {"media_type": "track", "media_id": "library://track/7",
                 "media_player": "media_player.old_kitchen"},
            )
    finally:
        for entry in entries:
            entry.mock_state(hass, ConfigEntryState.NOT_LOADED)
    assert not result["isError"]
    assert result["user_scope"]["scope"] == "shared"
    assert result["user_scope"]["reason"] == "music_assistant_unsupported"


async def test_album_type_is_ignored_outside_album_reads(hass, monkeypatch, loaded_ma_entry):
    _install_fake_music_assistant_modules(monkeypatch)
    calls = []

    async def get_library_tracks(**kwargs):
        calls.append(kwargs)
        return []

    loaded_ma_entry(schema_version=133, get_library_tracks=get_library_tracks)
    shared_calls = []
    _register_shared_library_service(hass, shared_calls)
    tool = MusicAssistantTool(hass)

    with _as_user("user-a", "get_music_assistant_library"):
        result = await tool.handle_call(
            "get_music_assistant_library", {"media_type": "track", "album_type": "ep"}
        )

    assert shared_calls == []
    assert "album_types" not in calls[0]
    assert result["user_scope"]["scope"] == "user"


def _player_on_server(hass, schema_version, entry_id="ma_native"):
    entry = _loaded_entry_with_schema(hass, schema_version, entry_id)
    er.async_get(hass).async_get_or_create(
        "media_player", "music_assistant", f"{entry_id}_kitchen",
        config_entry=entry, suggested_object_id="kitchen",
    )
    return entry


@pytest.mark.parametrize(
    ("version", "schema_version", "enqueue", "native"),
    [
        ((2026, 12), 133, None, True),
        ((2026, 12), 133, "replace", True),
        ((2026, 12), 51, "play", True),
        ((2026, 12), 100, None, False),
        ((2026, 12), 50, None, False),
        ((2026, 12), 133, "add", True),
        ((2026, 12), 133, "next", True),
        ((2026, 12), 100, "next", False),
        ((2026, 11), 133, None, False),
    ],
)
async def test_play_passes_shuffle_natively_when_supported(
    hass, monkeypatch, version, schema_version, enqueue, native
):
    entry = _player_on_server(hass, schema_version)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", version[0])
    monkeypatch.setattr(ma_module, "MINOR_VERSION", version[1])
    args = {"media_type": "playlist", "media_id": "library://playlist/3", "shuffle": True}
    if enqueue:
        args["enqueue"] = enqueue
    try:
        result = await tool.handle_call("play_music_assistant", args)
    finally:
        entry.mock_state(hass, ConfigEntryState.NOT_LOADED)

    assert result["isError"] is False
    assert "shuffle set to on" in result["content"][0]["text"].lower()
    if native:
        assert [name for name, _ in calls] == ["play"]
        assert calls[0][1]["shuffle"] is True
    else:
        assert [name for name, _ in calls] == ["play", "shuffle"]
        assert "shuffle" not in calls[0][1]


@pytest.mark.parametrize(("minor", "supported"), [(10, False), (11, True), (12, True)])
async def test_play_passes_start_item_on_supported_home_assistant(
    hass, monkeypatch, minor, supported
):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", minor)

    result = await tool.handle_call("play_music_assistant", {
        "media_type": "podcast", "media_id": "example_podcasts://podcast/1",
        "start_item": " latest ",
    })

    assert result["isError"] is (not supported)
    if supported:
        assert calls[0][1]["start_item"] == "latest"
        assert "Started from: latest" in result["content"][0]["text"]
    else:
        assert calls == []
        assert "2026.11" in result["content"][0]["text"]


@pytest.mark.parametrize(
    "media_id",
    [
        "spotify--a1B2c3://playlist/abc",
        "radio_playlist://track/example_provider--x1/42",
        "https://music.example.com/album/example",
        "example_podcasts://podcast/https://feeds.example.com/show.xml",
    ],
)
async def test_play_passes_any_provider_uri_without_search(hass, monkeypatch, media_id):
    """Provider instances, plugin URIs, and URLs play as given, whatever is installed."""
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)

    result = await tool.handle_call(
        "play_music_assistant", {"media_type": "playlist", "media_id": media_id}
    )

    assert result["isError"] is False
    assert [name for name, _ in calls] == ["play"]
    assert calls[0][1]["media_id"] == media_id


def _register_queue_service(hass, calls, *, current_index=2):
    async def get_queue(call):
        data = dict(call.data)
        calls.append(data)
        entity_id = data["entity_id"]
        entity_id = entity_id[0] if isinstance(entity_id, list) else entity_id
        queue = {
            "queue_id": "q1",
            "items": 6,
            "current_index": current_index,
            "current_item": {"name": "Current Song"},
            "next_item": {"name": "Next Song"},
        }
        if data.get("limit"):
            queue["queue_items"] = [
                {"name": f"Song {index}"}
                for index in range(data["offset"], min(6, data["offset"] + data["limit"]))
            ]
        return {entity_id: queue}

    hass.services.async_register(
        "music_assistant", "get_queue", get_queue, supports_response=SupportsResponse.ONLY
    )


async def test_queue_summary_counts_items_reported_as_a_number(hass, monkeypatch):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = []
    _register_queue_service(hass, calls)

    result = await tool.handle_call("get_music_assistant_queue", {"media_player": "Kitchen"})

    text = result["content"][0]["text"]
    assert result["isError"] is False
    assert "6 queued items" in text and "next: Next Song" in text
    assert [call.get("limit") for call in calls] == [None]
    assert "user_scope" not in result


@pytest.mark.parametrize(
    ("args", "expected_offset"),
    [({"limit": 3}, 3), ({"limit": 3, "offset": 0}, 0), ({"offset": 1}, 1)],
)
async def test_queue_lists_upcoming_items_on_home_assistant_2026_12(
    hass, monkeypatch, args, expected_offset
):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = []
    _register_queue_service(hass, calls)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 12)

    with _as_user("user-a", "get_music_assistant_queue"):
        result = await tool.handle_call("get_music_assistant_queue", args)

    assert result["isError"] is False
    assert len(calls) == (2 if "offset" not in args else 1)
    assert calls[-1] == {
        "entity_id": "media_player.kitchen",
        "limit": args.get("limit", ma_module.QUEUE_ITEMS_DEFAULT_LIMIT),
        "offset": expected_offset,
    }
    queue = result["response"]["media_player.kitchen"]
    assert queue["queue_items_offset"] == expected_offset
    assert queue["queue_items"][0]["name"] == f"Song {expected_offset}"
    assert f"listed from position {expected_offset}" in result["content"][0]["text"]
    assert result["user_scope"]["scope"] == "user_or_shared"


async def test_queue_items_degrade_to_details_on_older_home_assistant(hass, monkeypatch):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = []
    _register_queue_service(hass, calls)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 11)

    result = await tool.handle_call("get_music_assistant_queue", {"limit": 5})

    assert result["isError"] is False
    assert len(calls) == 1 and "limit" not in calls[0]
    assert "needs Home Assistant 2026.12" in result["content"][0]["text"]
    assert "queue_items" not in result["response"]["media_player.kitchen"]


async def test_one_player_without_a_queue_keeps_the_others(hass, monkeypatch):
    tool = MusicAssistantTool(hass)

    async def resolve(**_kwargs):
        return ["media_player.kitchen", "media_player.den"], ""

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve)
    monkeypatch.setattr(
        tool, "_friendly_names_for_entities",
        lambda ids: [entity_id.split(".")[1].title() for entity_id in ids],
    )
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 12)

    async def get_queue(call):
        entity_id = call.data["entity_id"]
        if entity_id != "media_player.kitchen":
            raise ValueError("no active queue")
        queue = {"queue_id": "q1", "items": 1, "current_index": 0,
                 "current_item": {"name": "Only Song"}}
        if call.data.get("limit"):
            queue["queue_items"] = []
        return {entity_id: queue}

    hass.services.async_register(
        "music_assistant", "get_queue", get_queue, supports_response=SupportsResponse.ONLY
    )
    result = await tool.handle_call("get_music_assistant_queue", {"limit": 2})

    text = result["content"][0]["text"]
    assert result["isError"] is False
    assert "current: Only Song" in text
    assert "queue could not be read for Den" in text
    assert list(result["response"]) == ["media_player.kitchen"]

    async def resolve_den(**_kwargs):
        return ["media_player.den"], ""

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve_den)
    result = await tool.handle_call("get_music_assistant_queue", {"limit": 2})
    assert result["isError"] is True
    assert "could not be read for Den" in result["content"][0]["text"]


async def test_select_source_reports_each_players_outcome(hass, monkeypatch):
    tool = MusicAssistantTool(hass)

    async def resolve(**_kwargs):
        return ["media_player.kitchen", "media_player.den"], ""

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve)
    monkeypatch.setattr(
        tool, "_friendly_names_for_entities",
        lambda ids: [entity_id.split(".")[1].title() for entity_id in ids],
    )
    for entity_id in ("media_player.kitchen", "media_player.den"):
        hass.states.async_set(entity_id, "idle", {"source_list": ["Spotify Connect"]})
    calls = []

    async def select_source(call):
        calls.append(call.data["entity_id"])
        if call.data["entity_id"] == ["media_player.den"]:
            raise ValueError("player offline")

    hass.services.async_register("media_player", "select_source", select_source)
    result = await tool.handle_call(
        "control_music_assistant_player",
        {"action": "select_source", "source": "Spotify Connect"},
    )

    text = result["content"][0]["text"]
    assert calls == [["media_player.kitchen"], ["media_player.den"]]
    assert result["isError"] is True
    assert "Den: player offline" in text
    assert "Already switched: Kitchen" in text


def _register_select_source(hass, calls):
    async def select_source(call):
        calls.append(dict(call.data))

    hass.services.async_register("media_player", "select_source", select_source)


async def test_select_source_switches_to_a_listed_plugin_source(hass, monkeypatch):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    hass.states.async_set(
        "media_player.kitchen", "idle",
        {"source_list": ["Music Assistant Queue", "Spotify Connect", "Input: Bluetooth"]},
    )
    calls = []
    _register_select_source(hass, calls)

    result = await tool.handle_call(
        "control_music_assistant_player",
        {"action": "select_source", "source": " spotify connect "},
    )

    assert result["isError"] is False
    assert calls == [{"source": "Spotify Connect", "entity_id": ["media_player.kitchen"]}]
    assert "Spotify Connect" in result["content"][0]["text"]


@pytest.mark.parametrize("source", ["AirPlay Receiver", ""])
async def test_select_source_rejects_unlisted_sources(hass, monkeypatch, source):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    hass.states.async_set(
        "media_player.kitchen", "idle", {"source_list": ["Music Assistant Queue"]}
    )
    calls = []
    _register_select_source(hass, calls)

    result = await tool.handle_call(
        "control_music_assistant_player", {"action": "select_source", "source": source}
    )

    text = result["content"][0]["text"]
    assert calls == []
    assert result["isError"] is True
    assert text.startswith("❌ Error")
    if source:
        assert "Kitchen Speaker: Music Assistant Queue" in text


async def test_queue_listing_retries_when_the_queue_moves(hass, monkeypatch):
    """Items always come from the same queue snapshot as the details shown with them."""
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 12)
    calls = []

    async def get_queue(call):
        data = dict(call.data)
        calls.append(data)
        # The first details read is stale; the queue has moved to a new one since.
        queue_id, index = ("q-old", 1) if len(calls) == 1 else ("q-new", 4)
        queue = {"queue_id": queue_id, "items": 9, "current_index": index,
                 "current_item": {"name": f"{queue_id} current"}}
        if data.get("limit"):
            queue["queue_items"] = [{"name": f"{queue_id} song {data['offset']}"}]
        return {"media_player.kitchen": queue}

    hass.services.async_register(
        "music_assistant", "get_queue", get_queue, supports_response=SupportsResponse.ONLY
    )
    result = await tool.handle_call("get_music_assistant_queue", {"limit": 1})

    assert [call.get("offset") for call in calls] == [None, 2, 5]
    queue = result["response"]["media_player.kitchen"]
    assert queue["queue_id"] == "q-new"
    assert queue["queue_items"] == [{"name": "q-new song 5"}]
    assert queue["queue_items_offset"] == 5


async def test_queue_text_lists_tracks_and_notes_before_the_response(hass, monkeypatch):
    tool = MusicAssistantTool(hass)

    async def resolve(**_kwargs):
        return ["media_player.kitchen", "media_player.den"], ""

    monkeypatch.setattr(tool, "_resolve_music_assistant_player_targets", resolve)
    monkeypatch.setattr(
        tool, "_friendly_names_for_entities",
        lambda ids: [entity_id.split(".")[1].title() for entity_id in ids],
    )
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 12)

    async def get_queue(call):
        if call.data["entity_id"] != "media_player.kitchen":
            raise ValueError("no active queue")
        queue = {"queue_id": "q1", "items": 9, "current_index": 1}
        if call.data.get("limit"):
            queue["queue_items"] = [
                {"name": f"Song {index}", "media_item": {"uri": "x" * 500}}
                for index in range(2, 2 + call.data["limit"])
            ]
        return {"media_player.kitchen": queue}

    hass.services.async_register(
        "music_assistant", "get_queue", get_queue, supports_response=SupportsResponse.ONLY
    )
    result = await tool.handle_call("get_music_assistant_queue", {"limit": 10})

    text = result["content"][0]["text"]
    preamble = text.split("Response:")[0]
    assert "queue could not be read for Den" in preamble
    assert "  2. Song 2" in preamble and "  11. Song 11" in preamble


async def test_select_source_refuses_unavailable_players(hass, monkeypatch):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    hass.states.async_set(
        "media_player.kitchen", "unavailable", {"source_list": ["Spotify Connect"]}
    )
    calls = []
    _register_select_source(hass, calls)

    result = await tool.handle_call(
        "control_music_assistant_player",
        {"action": "select_source", "source": "Spotify Connect"},
    )

    assert calls == []
    assert result["isError"] is True
    assert "Kitchen Speaker: unavailable" in result["content"][0]["text"]


async def test_native_shuffle_off_on_a_radio_playlist_is_not_claimed(hass, monkeypatch):
    entry = _player_on_server(hass, 133)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    _stub_playback_services(hass, None)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 12)
    try:
        result = await tool.handle_call("play_music_assistant", {
            "media_type": "playlist", "media_id": "radio_playlist://track/example/1",
            "shuffle": False,
        })
    finally:
        entry.mock_state(hass, ConfigEntryState.NOT_LOADED)

    text = result["content"][0]["text"]
    assert result["isError"] is False
    assert "Shuffle set to off" not in text
    assert "always shuffles radio playlists" in text


async def test_queued_play_is_not_reported_as_started(hass, monkeypatch):
    entry = _player_on_server(hass, 133)
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    calls = _stub_playback_services(hass, None)
    monkeypatch.setattr(ma_module, "MAJOR_VERSION", 2026)
    monkeypatch.setattr(ma_module, "MINOR_VERSION", 12)
    try:
        result = await tool.handle_call("play_music_assistant", {
            "media_type": "playlist", "media_id": "library://playlist/3",
            "enqueue": "add", "start_item": "Example Song", "shuffle": False,
        })
    finally:
        entry.mock_state(hass, ConfigEntryState.NOT_LOADED)

    text = result["content"][0]["text"]
    assert result["isError"] is False
    assert calls[0][1]["shuffle"] is False
    assert text.startswith("✅ Queued ")
    assert "Started" not in text
    assert "Queued from: Example Song" in text
    assert "Shuffle set to off" not in text
    assert "shuffle may stay on" in text


async def test_select_source_does_not_confirm_a_player_that_went_unavailable(
    hass, monkeypatch
):
    tool = MusicAssistantTool(hass)
    _stub_target_resolution(tool, monkeypatch)
    hass.states.async_set("media_player.kitchen", "idle", {"source_list": ["Spotify Connect"]})

    async def select_source(call):
        hass.states.async_set(
            "media_player.kitchen", "unavailable", {"source_list": ["Spotify Connect"]}
        )

    hass.services.async_register("media_player", "select_source", select_source)
    result = await tool.handle_call(
        "control_music_assistant_player",
        {"action": "select_source", "source": "Spotify Connect"},
    )

    text = result["content"][0]["text"]
    assert result["isError"] is True
    assert "switch not confirmed" in text
    assert "Already switched" not in text
