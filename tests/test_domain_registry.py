"""Tests for the Home Assistant domain registry helpers."""

from __future__ import annotations

from homeassistant.components.media_player import MEDIA_PLAYER_PLAY_MEDIA_SCHEMA
from homeassistant.components.media_player.const import MediaType
from homeassistant.helpers import config_validation as cv
import pytest

from custom_components.mcp_assist.domain_registry import (
    normalize_play_media_data,
    get_response_services,
    map_action_to_service,
    validate_domain_action,
    validate_service_parameters,
)


def test_map_action_to_service_supports_aliases() -> None:
    """Action aliases should map to the correct domain service."""
    assert map_action_to_service("calendar", "create") == "create_event"
    assert map_action_to_service("todo", "cleanup") == "remove_completed_items"
    assert map_action_to_service("vacuum", "dock") == "return_to_base"


def test_map_action_to_service_prefers_domain_specific_aliases() -> None:
    """Domain aliases must win over generic ones (stop != turn_off here)."""
    assert map_action_to_service("media_player", "stop") == "media_stop"
    assert map_action_to_service("media_player", "play") == "media_play"
    assert map_action_to_service("cover", "stop") == "stop_cover"
    assert map_action_to_service("cover", "lift") == "open_cover"
    assert map_action_to_service("cover", "drop") == "close_cover"
    assert map_action_to_service("valve", "open") == "open_valve"
    assert map_action_to_service("valve", "close") == "close_valve"
    assert map_action_to_service("valve", "stop") == "stop_valve"
    assert map_action_to_service("lawn_mower", "start") == "start_mowing"
    assert map_action_to_service("lawn_mower", "home") == "dock"
    assert map_action_to_service("timer", "stop") == "cancel"


def test_map_action_to_service_generic_aliases_require_supported_service() -> None:
    """Generic on/off aliases only apply when the domain has that service."""
    assert map_action_to_service("light", "activate") == "turn_on"
    assert map_action_to_service("switch", "stop") == "turn_off"
    assert map_action_to_service("script", "start") == "turn_on"
    # lawn_mower has no turn_off; the action must not be mapped to it.
    assert map_action_to_service("lawn_mower", "stop") == "stop"
    # Unknown domains keep the generic mapping as a best-effort fallback.
    assert map_action_to_service("not_a_real_domain", "start") == "turn_on"


def test_validate_domain_action_resolves_domain_aliases() -> None:
    """validate_domain_action should accept aliased actions end to end."""
    valid, service = validate_domain_action("media_player", "stop")
    assert valid is True
    assert service == "media_stop"

    valid, service = validate_domain_action("valve", "open")
    assert valid is True
    assert service == "open_valve"

    valid, service = validate_domain_action("lawn_mower", "start")
    assert valid is True
    assert service == "start_mowing"


def test_validate_domain_action_rejects_read_only_domains() -> None:
    """Read-only domains should provide a helpful error."""
    valid, message = validate_domain_action("sensor", "turn_on")

    assert valid is False
    assert "read-only" in message


def test_validate_domain_action_suggests_similar_domains() -> None:
    """Invalid domains should guide the caller toward a valid choice."""
    valid, message = validate_domain_action("lights", "turn_on")

    assert valid is False
    assert "Did you mean" in message


def test_validate_service_parameters_for_calendar_modes() -> None:
    """Calendar event creation should enforce exactly one scheduling mode."""
    valid, message = validate_service_parameters(
        "calendar",
        "create_event",
        {"summary": "Dentist"},
    )
    assert valid is False
    assert "Missing calendar time fields" in message

    valid, message = validate_service_parameters(
        "calendar",
        "create_event",
        {
            "summary": "Dentist",
            "start_date": "2026-04-12",
            "end_date": "2026-04-12",
            "start_date_time": "2026-04-12T15:00:00",
            "end_date_time": "2026-04-12T16:00:00",
        },
    )
    assert valid is False
    assert "only one scheduling mode" in message


def test_validate_service_parameters_for_todo_updates() -> None:
    """Todo helpers should validate mutually exclusive and required fields."""
    valid, message = validate_service_parameters(
        "todo",
        "add_item",
        {"item": "Milk", "due_date": "2026-04-12", "due_datetime": "2026-04-12T08:00:00"},
    )
    assert valid is False
    assert "only one of due_date or due_datetime" in message

    valid, message = validate_service_parameters(
        "todo",
        "update_item",
        {"item": "Milk"},
    )
    assert valid is False
    assert "requires at least one update field" in message


def test_get_response_services_uses_registry_metadata() -> None:
    """Response-returning services should come from registry metadata."""
    assert "browse_media" in get_response_services("media_player")
    assert "get_events" in get_response_services("calendar")


@pytest.mark.parametrize("shape", ["flat", "aliases", "selector"])
def test_generic_playback_preserves_native_types_and_options(shape):
    schema = cv.make_entity_service_schema(MEDIA_PLAYER_PLAY_MEDIA_SCHEMA)
    for media_type in [*MediaType, "application/vnd.apple.mpegurl"]:
        native = {"media_content_id": "example://media/1", "media_content_type": str(media_type)}
        aliases = {"media_id": native["media_content_id"], "media_type": str(media_type)}
        payload = {
            "flat": native,
            "aliases": aliases,
            "selector": {"media": {**native, "metadata": {}, "title": "Example"}},
        }[shape]
        options = {"announce": True, "extra": {"title": "Example"}}
        data = normalize_play_media_data("media_player", {**payload, **options})
        validated = schema({"entity_id": "media_player.speaker", **data})
        assert validated["media_content_type"] == native["media_content_type"]
        assert validated["media_content_id"] == native["media_content_id"]
        assert validated["announce"] is True
        assert validated["extra"] == options["extra"]


@pytest.mark.parametrize("option", [{"announce": True}, {"extra": {}}])
def test_music_assistant_rejects_generic_playback_options(option):
    with pytest.raises(ValueError, match="media_player.play_media"):
        normalize_play_media_data("music_assistant", {"media_id": "1", **option})
