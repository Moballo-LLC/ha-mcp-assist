"""Built-in Music Assistant packaged tools for MCP Assist."""

from __future__ import annotations

import asyncio
import copy
import importlib
import inspect
from datetime import date, datetime, time
from difflib import SequenceMatcher
import json
import logging
import re
from collections.abc import Collection
from typing import Any, Dict, List, Tuple
import unicodedata

from homeassistant.auth.permissions.const import POLICY_CONTROL
from homeassistant.components.homeassistant import async_should_expose
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import MAJOR_VERSION, MINOR_VERSION
from homeassistant.core import Context
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)

try:
    from homeassistant.helpers import floor_registry as fr
except ImportError:  # pragma: no cover - older Home Assistant versions
    fr = None

try:
    from homeassistant.helpers import label_registry as lr
except ImportError:  # pragma: no cover - older Home Assistant versions
    lr = None

from ....const import DOMAIN, MAX_ENTITIES_PER_DISCOVERY
from ....discovery import EntityDiscovery
from ....registry_compat import is_music_assistant_entity
from ....request_context import current_ha_scope

_LOGGER = logging.getLogger(__name__)

PLAYBACK_SEARCH_LIMIT = 20
# Music Assistant 2.11 resolves per-user sources, so lookups can take longer.
PLAYBACK_SEARCH_TIMEOUT = 25
PLAYBACK_NAME_LIST_LIMIT = 5
PLAYBACK_NAME_LIST_TIMEOUT = 40
USER_LIBRARY_TIMEOUT = 30
# First Music Assistant API schema whose client sends a Home Assistant-linked user
# on music item commands (Music Assistant 2.11; 2.10 stops at schema 65).
USER_LIBRARY_MIN_SCHEMA = 101
# First Home Assistant releases whose music_assistant integration acts as the
# Home Assistant user attached to the service call.
CALLER_SCOPED_SERVICE_MIN_HA = {
    "play_media": (2026, 8),
    "search": (2026, 11),
    "search_media": (2026, 11),
    "get_queue": (2026, 12),
}
# Home Assistant releases whose music_assistant services accept these fields.
QUEUE_ITEMS_MIN_HA = (2026, 12)
PLAY_START_ITEM_MIN_HA = (2026, 11)
PLAY_SHUFFLE_MIN_HA = (2026, 12)
# music-assistant-client refuses play_media shuffle below this server schema.
PLAY_SHUFFLE_MIN_SCHEMA = 51
# Enqueue options that start playback right away. Before Music Assistant 2.11 only
# these take a native shuffle; 2.11 also shuffles a batch queued next or added.
PLAY_NOW_ENQUEUE_OPTIONS = ("play", "replace")
QUEUE_ONLY_ENQUEUE_OPTIONS = ("add", "next", "replace_next")
QUEUE_ITEMS_DEFAULT_LIMIT = 10
QUEUE_ITEMS_MAX_LIMIT = 50
SOURCE_LIST_MAX_ITEMS = 25
MUSIC_ASSISTANT_SCHEMAS_MODULE = ".".join(
    ("homeassistant", "components", "music_assistant", "schemas")
)
USER_SCOPE_USER = "user"
USER_SCOPE_USER_OR_SHARED = "user_or_shared"
USER_SCOPE_SHARED = "shared"
PLAYBACK_MATCH_THRESHOLD = 0.90
PLAYBACK_MATCH_MARGIN = 0.08
MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPES = (
    "track",
    "album",
    "artist",
    "playlist",
    "radio",
    "audiobook",
    "podcast",
)
MUSIC_ASSISTANT_PLAYBACK_MEDIA_TYPES = (*MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPES, "folder")
MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_SET = set(MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPES)
MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_TEXT = ", ".join(MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPES)
MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_ALIASES = {
    "tracks": "track",
    "albums": "album",
    "artists": "artist",
    "playlists": "playlist",
    "radios": "radio",
    "radio station": "radio",
    "radio stations": "radio",
    "stations": "radio",
    "audiobooks": "audiobook",
    "podcasts": "podcast",
}
MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_INPUTS = (
    *MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPES,
    *MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_ALIASES,
)

MUSIC_ASSISTANT_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_music_assistant_players",
        "description": "List Music Assistant media_player entities only. Use this to inspect or disambiguate valid Music Assistant playback targets by name, area, floor, or label without mixing in unrelated media_player entities.",
        "llmDescription": "List Music Assistant players by area, floor, label, or name.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "area": {
                    "type": "string",
                    "description": "Optional area name or alias to filter Music Assistant players. If the value matches a floor name or alias instead, it will search that floor.",
                },
                "floor": {
                    "type": "string",
                    "description": "Optional floor name or alias to filter Music Assistant players.",
                },
                "label": {
                    "type": "string",
                    "description": "Optional label name to filter Music Assistant players.",
                },
                "name_contains": {
                    "type": "string",
                    "description": "Optional text to match against Music Assistant player names, aliases, related device names, area aliases, and floor aliases.",
                },
                "limit": {
                    "type": "integer",
                    "description": f"Maximum number of Music Assistant players to return (default: 20, max: {MAX_ENTITIES_PER_DISCOVERY})",
                    "default": 20,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "play_music_assistant",
        "description": "Play music using the Home Assistant Music Assistant integration. This resolves only Music Assistant players, supports area/floor/label targeting, and is safer than generic media_player playback when Music Assistant is in use.",
        "llmDescription": "Play music on Music Assistant players.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "media_type": {
                    "type": "string",
                    "enum": list(MUSIC_ASSISTANT_PLAYBACK_MEDIA_TYPES),
                    "description": "The type of content to play.",
                },
                "media_id": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "A canonical Music Assistant URI, name, or list of media identifiers. Human-readable names are searched first and play only when each result matches confidently; otherwise use search_music_assistant to choose a URI.",
                },
                "artist": {
                    "type": "string",
                    "description": "Optional artist name to narrow track/album playback.",
                },
                "album": {
                    "type": "string",
                    "description": "Optional album name to narrow track playback.",
                },
                "media_description": {
                    "type": "string",
                    "description": "Optional natural-language description of the requested media for logging and result summaries.",
                },
                "area": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional area name or alias, resolved only to Music Assistant players in that area.",
                },
                "floor": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional floor name or alias, resolved only to Music Assistant players on that floor.",
                },
                "label": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional label name, resolved only to Music Assistant players carrying that label context.",
                },
                "media_player": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional Music Assistant player entity_id, friendly name, or alias. Only Music Assistant players are matched.",
                },
                "shuffle": {
                    "type": "boolean",
                    "description": "Optional. true plays shuffled, false plays in order.",
                },
                "start_item": {
                    "type": "string",
                    "description": (
                        "Optional track or episode to start an album, playlist, or podcast "
                        "from: its URI or ID. Playlists and podcasts also match part of its "
                        "name. Use latest for a podcast's newest episode."
                    ),
                },
                "radio_mode": {
                    "type": "boolean",
                    "description": (
                        "Optional. true starts a Music Assistant radio of similar music seeded "
                        "by the selection; the selection itself may not play first. Omit it to "
                        "play exactly the requested item."
                    ),
                },
                "enqueue": {
                    "type": "string",
                    "enum": ["play", "replace", "next", "replace_next", "add"],
                    "description": "Optional queue behavior for Music Assistant playback.",
                },
            },
            "required": ["media_type", "media_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_music_assistant_instances",
        "description": "List configured Music Assistant integration instances. Use this when multiple Music Assistant servers are configured and you need a specific instance for library discovery.",
        "llmDescription": "List configured Music Assistant instances.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_music_assistant",
        "description": "Search the Music Assistant library and providers using a resolved Music Assistant instance. Prefer this over generic service calls when you want LLM-friendly music discovery results and automatic instance resolution.",
        "llmDescription": "Search Music Assistant for tracks, artists, albums, playlists, radio, audiobooks, or podcasts.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The track, artist, album, playlist, radio station, audiobook, or podcast name to search for.",
                },
                "media_type": {
                    "oneOf": [
                        {
                            "type": "string",
                            "enum": list(MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_INPUTS),
                        },
                        {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": list(MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_INPUTS),
                            },
                        },
                    ],
                    "description": "Optional Music Assistant media type or list of media types to narrow the search.",
                },
                "artist": {
                    "type": "string",
                    "description": "Optional artist constraint for track or album searches.",
                },
                "album": {
                    "type": "string",
                    "description": "Optional album constraint for track searches.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Optional result limit per media type (default: 10, max: 50).",
                    "default": 10,
                },
                "library_only": {
                    "type": "boolean",
                    "description": "When true, limit results to items already in the Music Assistant library.",
                },
                "config_entry_id": {
                    "type": "string",
                    "description": "Optional Music Assistant config entry ID. Use this when multiple Music Assistant instances exist.",
                },
                "within_media_content_id": {
                    "type": "string",
                    "description": "Optional media_content_id copied from a prior media_player.search_media result. When provided, search inside that result instead of running a global Music Assistant search.",
                },
                "within_media_content_type": {
                    "type": "string",
                    "description": "Optional media_content_type copied from the same prior search result. Required with within_media_content_id.",
                },
                "media_player": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                    "description": "Optional Music Assistant player entity, name, or alias used for contextual media search.",
                },
                "area": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                    "description": "Optional area selector for contextual media search.",
                },
                "floor": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                    "description": "Optional floor selector for contextual media search.",
                },
                "label": {
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                    "description": "Optional label selector for contextual media search.",
                },
                "instance": {
                    "type": "string",
                    "description": "Optional Music Assistant instance title/name. Use list_music_assistant_instances first if needed.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_music_assistant_library",
        "description": "Browse or filter the Music Assistant library using a resolved Music Assistant instance. Use this for curated discovery like favorite artists, random tracks, or filtered library views.",
        "llmDescription": "Browse or filter the Music Assistant library.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "media_type": {
                    "type": "string",
                    "enum": list(MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_INPUTS),
                    "description": "The library media type to list.",
                },
                "search": {
                    "type": "string",
                    "description": "Optional filter text to narrow the library results.",
                },
                "favorite": {
                    "type": "boolean",
                    "description": (
                        "Optional favorite filter. true lists favorites. On Music Assistant "
                        "2.11+ false lists disliked items; omit it to list everything."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "Optional maximum number of results to return (default: 25, max: 100).",
                    "default": 25,
                },
                "offset": {
                    "type": "integer",
                    "description": "Optional pagination offset.",
                    "default": 0,
                },
                "order_by": {
                    "type": "string",
                    "description": "Optional Music Assistant sort field.",
                },
                "album_artists_only": {
                    "type": "boolean",
                    "description": "Optional Music Assistant album_artists_only flag for artist library views.",
                },
                "album_type": {
                    "type": "string",
                    "description": "Optional Music Assistant album_type filter for album library views.",
                },
                "config_entry_id": {
                    "type": "string",
                    "description": "Optional Music Assistant config entry ID. Use this when multiple Music Assistant instances exist.",
                },
                "instance": {
                    "type": "string",
                    "description": "Optional Music Assistant instance title/name. Use list_music_assistant_instances first if needed.",
                },
            },
            "required": ["media_type"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_music_assistant_queue",
        "description": "Read the current Music Assistant queue for specific Music Assistant players. This resolves only Music Assistant players and returns queue details for one or more target players.",
        "llmDescription": "Read the current Music Assistant queue.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "area": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional area name or alias to resolve Music Assistant players.",
                },
                "floor": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional floor name or alias to resolve Music Assistant players.",
                },
                "label": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional label name to resolve Music Assistant players.",
                },
                "media_player": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional Music Assistant player entity_id, friendly name, or alias.",
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Optional number of queue items to list (1-{QUEUE_ITEMS_MAX_LIMIT}). "
                        "Lists upcoming items after the current one unless offset is set."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": "Optional queue position to list from (0 is the first item). Needs limit.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "control_music_assistant_player",
        "description": "Control Music Assistant playback, queue settings, and volume for resolved Music Assistant players. Use this instead of generic media_player services when the target is managed by Music Assistant.",
        "llmDescription": "Pause, resume, skip, stop, seek, adjust volume, mute, shuffle, repeat, clear Music Assistant queues, or switch a player's source.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "pause",
                        "resume",
                        "toggle",
                        "stop",
                        "next",
                        "previous",
                        "seek",
                        "skip",
                        "set_volume",
                        "volume_up",
                        "volume_down",
                        "mute",
                        "shuffle",
                        "repeat",
                        "clear_queue",
                        "select_source",
                    ],
                    "description": "The Music Assistant control action to perform.",
                },
                "area": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional area name or alias to resolve Music Assistant players.",
                },
                "floor": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional floor name or alias to resolve Music Assistant players.",
                },
                "label": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional label name to resolve Music Assistant players.",
                },
                "media_player": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional Music Assistant player entity_id, friendly name, or alias.",
                },
                "position": {
                    "type": "integer",
                    "description": "Required for seek. Absolute playback position in seconds from the start of the current item.",
                },
                "seconds": {
                    "type": "integer",
                    "description": "Optional for skip. Relative seconds to move from the current playback position. Defaults to 10 and can be negative.",
                    "default": 10,
                },
                "volume_level": {
                    "type": "integer",
                    "description": "Required for set_volume. Target volume from 0 to 100.",
                },
                "muted": {
                    "type": "boolean",
                    "description": "Required for mute. True to mute, false to unmute.",
                },
                "shuffle": {
                    "type": "boolean",
                    "description": "Required for shuffle. True to enable shuffle, false to disable it.",
                },
                "repeat": {
                    "type": "string",
                    "enum": ["off", "one", "all"],
                    "description": "Required for repeat. Repeat mode to apply to the queue.",
                },
                "source": {
                    "type": "string",
                    "description": (
                        "Required for select_source. A name from the player's source_list, "
                        "such as a Music Assistant plugin source or an input."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "transfer_music_assistant_queue",
        "description": "Transfer a Music Assistant queue from one Music Assistant player to another resolved Music Assistant player.",
        "llmDescription": "Move the active Music Assistant queue from one player to another.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "source_media_player": {
                    "type": "string",
                    "description": "Source Music Assistant player entity_id, friendly name, or alias whose queue should move.",
                },
                "area": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional target area name or alias to resolve one Music Assistant player.",
                },
                "floor": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional target floor name or alias to resolve one Music Assistant player.",
                },
                "label": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional target label name to resolve one Music Assistant player.",
                },
                "media_player": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Target Music Assistant player entity_id, friendly name, or alias.",
                },
                "auto_play": {
                    "type": "boolean",
                    "description": "Optional Music Assistant auto_play flag for the transferred queue.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
]

MUSIC_ASSISTANT_TOOL_NAMES = {
    str(tool_definition["name"]) for tool_definition in MUSIC_ASSISTANT_TOOL_DEFINITIONS
}


def describe_music_assistant_item(item: Any) -> str | None:
    """Build a compact description for a Music Assistant media item."""
    if not isinstance(item, dict):
        return str(item) if item is not None else None

    name = item.get("name") or item.get("title") or item.get("uri")
    artist = item.get("artist")
    if isinstance(artist, dict):
        artist = artist.get("name")
    elif isinstance(artist, list) and artist:
        first_artist = artist[0]
        artist = first_artist.get("name") if isinstance(first_artist, dict) else str(first_artist)

    if name and artist and str(artist).strip().casefold() not in str(name).casefold():
        return f"{artist} - {name}"
    if name:
        return str(name)
    return None


def summarize_music_assistant_collection_response(response: Any) -> List[str]:
    """Summarize Music Assistant search/library payloads."""
    if not isinstance(response, dict):
        return []

    collections: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(response.get("items"), list):
        collections.append(("items", response))
    else:
        for key, value in response.items():
            if isinstance(value, dict) and isinstance(value.get("items"), list):
                collections.append((str(key), value))

    if not collections:
        return []

    lines = ["Summary:"]
    for key, payload in collections:
        items = payload.get("items") or []
        preview = describe_music_assistant_item(items[0]) if items else None
        line = f"- {key}: {len(items)} item{'s' if len(items) != 1 else ''}"
        if preview:
            line += f"; first: {preview}"
        lines.append(line)
    return lines


def summarize_music_assistant_queue_response(response: Any) -> List[str]:
    """Summarize Music Assistant queue payloads."""
    if not isinstance(response, dict):
        return []

    queue_payloads: List[Tuple[str, Dict[str, Any]]] = []
    if "items" in response or "current_item" in response:
        queue_payloads.append(("queue", response))
    else:
        for key, value in response.items():
            if isinstance(value, dict) and (
                "items" in value or "current_item" in value
            ):
                queue_payloads.append((str(key), value))

    if not queue_payloads:
        return []

    lines = ["Summary:"]
    for key, payload in queue_payloads:
        # Home Assistant reports items as a count; accept a list from older shapes too.
        items = payload.get("items")
        item_count = len(items) if isinstance(items, list) else items
        detail_parts = []
        if type(item_count) is int:
            detail_parts.append(f"{item_count} queued item{'s' if item_count != 1 else ''}")
        for label, field in (("current", "current_item"), ("next", "next_item")):
            preview = describe_music_assistant_item(payload.get(field))
            if preview:
                detail_parts.append(f"{label}: {preview}")
        queue_items = payload.get("queue_items")
        start = payload.get("queue_items_offset", 0)
        if isinstance(queue_items, list):
            detail_parts.append(f"{len(queue_items)} listed from position {start}")
        lines.append(f"- {key}: {'; '.join(detail_parts) or 'no queue details'}")
        if isinstance(queue_items, list) and type(start) is int:
            for position, item in enumerate(queue_items, start=start):
                lines.append(f"  {position}. {describe_music_assistant_item(item) or 'unknown item'}")
    return lines


def summarize_music_assistant_response(service: str, response: Any) -> List[str]:
    """Build concise summaries for Music Assistant response payloads."""
    if service in {"search", "get_library"}:
        return summarize_music_assistant_collection_response(response)
    if service == "get_queue":
        return summarize_music_assistant_queue_response(response)
    return []


def _media_search_response_has_error(response: Any) -> bool:
    """Recognize explicit service errors while preserving the full response."""
    if not isinstance(response, dict):
        return False
    if response.get("isError") is True:
        return True
    if "error" in response and (
        response.get("success") is False or "result" not in response
    ):
        return True
    return any(
        _media_search_response_has_error(value)
        for value in response.values()
        if isinstance(value, dict)
    )


class MusicAssistantTool:
    """Built-in packaged Music Assistant tools."""

    def __init__(self, hass) -> None:
        """Initialize the Music Assistant tool bundle."""
        self.hass = hass
        self.discovery = EntityDiscovery(hass)

    async def initialize(self) -> None:
        """Initialize the tool bundle."""
        return None

    async def async_shutdown(self) -> None:
        """Clean up tool resources."""
        return None

    def handles_tool(self, tool_name: str) -> bool:
        """Return whether this bundle handles a tool."""
        return tool_name in MUSIC_ASSISTANT_TOOL_NAMES

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return Music Assistant MCP tool definitions."""
        return copy.deepcopy(MUSIC_ASSISTANT_TOOL_DEFINITIONS)

    async def handle_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Handle a Music Assistant tool call."""
        if tool_name == "list_music_assistant_players":
            return await self.tool_list_music_assistant_players(arguments)
        if tool_name == "play_music_assistant":
            return await self.tool_play_music_assistant(arguments)
        if tool_name == "list_music_assistant_instances":
            return await self.tool_list_music_assistant_instances(arguments)
        if tool_name == "search_music_assistant":
            return await self.tool_search_music_assistant(arguments)
        if tool_name == "get_music_assistant_library":
            return await self.tool_get_music_assistant_library(arguments)
        if tool_name == "get_music_assistant_queue":
            return await self.tool_get_music_assistant_queue(arguments)
        if tool_name == "control_music_assistant_player":
            return await self.tool_control_music_assistant_player(arguments)
        if tool_name == "transfer_music_assistant_queue":
            return await self.tool_transfer_music_assistant_queue(arguments)
        return self._text_result(
            f"Unknown Music Assistant tool: {tool_name}",
            is_error=True,
        )

    async def tool_list_music_assistant_players(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """List Music Assistant players only."""
        self._publish_progress(
            "tool_start",
            "Listing Music Assistant players",
            tool="list_music_assistant_players",
            args=args,
        )

        try:
            players = await self._discover_music_assistant_players(
                area=args.get("area"),
                floor=args.get("floor"),
                label=args.get("label"),
                name_contains=args.get("name_contains"),
                limit=self._coerce_int_arg(
                    args.get("limit"),
                    default=20,
                    minimum=1,
                    maximum=MAX_ENTITIES_PER_DISCOVERY,
                ),
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}")

        self._publish_progress(
            "tool_complete",
            f"Music Assistant player listing complete: found {len(players)} players",
            tool="list_music_assistant_players",
            count=len(players),
        )

        if not players:
            return self._text_result("No exposed Music Assistant players matched that query.")

        payload = {"count": len(players), "players": players}
        header = f"Found {len(players)} Music Assistant player{'s' if len(players) != 1 else ''}."
        return self._text_result(
            header + "\n\n" + json.dumps(payload, indent=2, ensure_ascii=False)
        )

    async def tool_play_music_assistant(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Play media using the Music Assistant integration."""
        if not self.hass.services.has_service("music_assistant", "play_media"):
            return self._text_result(
                "The Home Assistant Music Assistant integration is not available or does not expose music_assistant.play_media.",
                is_error=True,
            )

        media_type = str(args.get("media_type") or "").strip().lower()
        if media_type not in MUSIC_ASSISTANT_PLAYBACK_MEDIA_TYPES:
            return self._text_result(
                "❌ Error: media_type must be one of " + ", ".join(MUSIC_ASSISTANT_PLAYBACK_MEDIA_TYPES),
                is_error=True,
            )

        normalized_media_id = self._normalize_music_assistant_media_id(args.get("media_id"))
        if normalized_media_id in (None, "", []):
            return self._text_result("❌ Error: media_id is required.", is_error=True)
        requested_media_id = normalized_media_id

        start_item = args.get("start_item")
        start_item = start_item.strip() if isinstance(start_item, str) else ""
        if start_item and (MAJOR_VERSION, MINOR_VERSION) < PLAY_START_ITEM_MIN_HA:
            return self._text_result(
                "❌ Error: start_item needs Home Assistant 2026.11 or newer. "
                "Play without start_item, or play the track or episode itself.",
                is_error=True,
            )

        try:
            resolved_player_ids, resolution_text = await self._resolve_music_assistant_player_targets(
                area=args.get("area"),
                floor=args.get("floor"),
                label=args.get("label"),
                media_player=args.get("media_player"),
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}", is_error=True)

        try:
            if isinstance(normalized_media_id, str) and not (
                self._is_canonical_music_assistant_uri(normalized_media_id)
                or normalized_media_id.isdecimal()
            ):
                normalized_media_id = await self._resolve_playback_media(
                    normalized_media_id, media_type, resolved_player_ids, args
                )
            elif isinstance(normalized_media_id, list):
                names_to_resolve = [
                    item
                    for item in normalized_media_id
                    if not (
                        self._is_canonical_music_assistant_uri(item)
                        or item.isdecimal()
                    )
                ]
                if len(names_to_resolve) > PLAYBACK_NAME_LIST_LIMIT:
                    raise ValueError(
                        "Too many human-readable media names to resolve safely. "
                        "Use search_music_assistant to choose canonical URIs first."
                    )
                resolved_media_ids = []
                try:
                    async with asyncio.timeout(PLAYBACK_NAME_LIST_TIMEOUT):
                        for item in normalized_media_id:
                            resolved_media_ids.append(
                                await self._resolve_playback_media(
                                    item, media_type, resolved_player_ids, args
                                )
                                if item in names_to_resolve
                                else item
                            )
                except TimeoutError as err:
                    raise ValueError(
                        "Music Assistant list search timed out. "
                        "Use search_music_assistant to choose canonical URIs first."
                    ) from err
                normalized_media_id = resolved_media_ids
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}", is_error=True)

        service_data: Dict[str, Any] = {
            "media_id": normalized_media_id,
            "media_type": media_type,
        }
        for key in ("artist", "album", "enqueue"):
            value = args.get(key)
            if isinstance(value, str):
                value = value.strip()
            if value not in (None, ""):
                service_data[key] = value

        radio_mode = args.get("radio_mode")
        if isinstance(radio_mode, bool):
            service_data["radio_mode"] = radio_mode
        if start_item:
            service_data["start_item"] = start_item

        shuffle = args.get("shuffle")
        shuffle_requested = isinstance(shuffle, bool)
        target_entry_ids = self._player_config_entry_ids(resolved_player_ids)
        native_shuffle = (
            shuffle_requested
            and (MAJOR_VERSION, MINOR_VERSION) >= PLAY_SHUFFLE_MIN_HA
            and (
                self._music_assistant_servers_reach_schema(
                    USER_LIBRARY_MIN_SCHEMA, target_entry_ids
                )
                or (
                    service_data.get("enqueue") in PLAY_NOW_ENQUEUE_OPTIONS
                    and self._music_assistant_servers_reach_schema(
                        PLAY_SHUFFLE_MIN_SCHEMA, target_entry_ids
                    )
                )
            )
        )
        if native_shuffle:
            # Music Assistant applies it with the new queue, before the first track.
            service_data["shuffle"] = shuffle
        media_description = str(args.get("media_description") or "").strip()

        self._publish_progress(
            "tool_start",
            "Starting Music Assistant playback",
            tool="play_music_assistant",
            media_type=media_type,
            target_count=len(resolved_player_ids),
        )

        try:
            await self._async_call_service(
                domain="music_assistant",
                service="play_media",
                service_data={**service_data, "entity_id": resolved_player_ids},
                blocking=True,
                return_response=False,
            )

        except Exception as err:
            error_msg = f"Music Assistant playback failed: {err}"
            _LOGGER.exception(error_msg)
            return self._text_result(f"❌ Error: {error_msg}", is_error=True)

        shuffle_error = None
        fallback_shuffle = shuffle_requested and not native_shuffle
        if fallback_shuffle and self.hass.services.has_service("media_player", "shuffle_set"):
            try:
                await self._async_call_service(
                    domain="media_player",
                    service="shuffle_set",
                    service_data={
                        "shuffle": shuffle,
                        "entity_id": resolved_player_ids,
                    },
                    blocking=True,
                    return_response=False,
                )
            except Exception:
                _LOGGER.exception("Shuffle failed after Music Assistant playback started")
                shuffle_error = "Setting shuffle failed. Retry only the shuffle action."
        elif fallback_shuffle:
            shuffle_error = "Shuffle is unavailable on this installation."

        self._publish_progress(
            "tool_complete",
            shuffle_error or "Music Assistant playback started",
            tool="play_music_assistant",
            success=shuffle_error is None,
            target_count=len(resolved_player_ids),
        )

        player_names = self._friendly_names_for_entities(resolved_player_ids)
        target_text = ", ".join(player_names)
        description_text = media_description or (
            ", ".join(requested_media_id)
            if isinstance(requested_media_id, list)
            else str(requested_media_id)
        )

        queued_only = service_data.get("enqueue") in QUEUE_ONLY_ENQUEUE_OPTIONS
        if queued_only:
            headline = f"✅ Queued {description_text} on {target_text} in Music Assistant."
        else:
            headline = (
                f"✅ Started Music Assistant playback for {description_text} on {target_text}."
            )
        text_parts = [headline, f"Media type: {media_type}"]
        if start_item:
            text_parts.append(f"{'Queued' if queued_only else 'Started'} from: {start_item}")
        if resolution_text:
            text_parts.append(resolution_text)
        if shuffle_error:
            text_parts.append("Playback targets: " + ", ".join(resolved_player_ids))
            text_parts.append(f"{shuffle_error} Do not repeat playback.")
        elif shuffle_requested:
            media_ids = normalized_media_id if isinstance(normalized_media_id, list) else [
                normalized_media_id
            ]
            dynamic = radio_mode is True or any(
                str(item).startswith("radio_playlist://") for item in media_ids
            )
            if native_shuffle and not shuffle and (dynamic or queued_only):
                # A radio mix that stays active keeps its locked shuffle.
                text_parts.append(
                    "Asked Music Assistant to play in order, but it always shuffles radio "
                    "playlists and radio mixes, so shuffle may stay on."
                )
            else:
                text_parts.append(f"Shuffle set to {'on' if shuffle else 'off'}.")

        player_entry_ids = self._player_config_entry_ids(resolved_player_ids) or None
        user_scope = self._service_user_scope("play_media", player_entry_ids)
        lookup_scope = self._service_user_scope("search", player_entry_ids)
        names_resolved = normalized_media_id != requested_media_id
        if (
            names_resolved
            and lookup_scope["scope"] == USER_SCOPE_SHARED
            and user_scope["scope"] != USER_SCOPE_SHARED
        ):
            # Home Assistant 2026.8 to 2026.10 starts playback as the user but
            # looks names up with the shared account, so report both.
            user_scope = {
                **user_scope,
                "lookup_scope": lookup_scope["scope"],
                "lookup_reason": lookup_scope["reason"],
                "detail": (
                    f"playback used the {user_scope['detail']} "
                    f"The name lookup used the {lookup_scope['detail']}"
                ),
            }
        return self._with_user_scope(
            self._text_result("\n".join(text_parts), is_error=shuffle_error is not None),
            user_scope,
        )

    @staticmethod
    def _is_canonical_music_assistant_uri(value: Any) -> bool:
        """Recognize explicit provider URIs and stream URLs, without guessing IDs."""
        if not isinstance(value, str):
            return False
        provider, separator, path = value.partition("://")
        return bool(
            separator and path and not path[0].isspace()
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9+._-]*", provider)
            and all(unicodedata.category(char) not in {"Cc", "Cs", "Zl", "Zp"} for char in path)
        )

    @staticmethod
    def _playback_match_text(value: str, media_type: str = "") -> str:
        """Normalize punctuation, accents, and generic words for the requested type."""
        text = unicodedata.normalize("NFKD", value.casefold())
        text = "".join(char for char in text if not unicodedata.combining(char))
        words = re.findall(r"[^\W_]+", text)
        generic_words = {media_type, f"{media_type}s"} if media_type else set()
        if media_type == "radio":
            generic_words.update(("station", "stations"))
        return " ".join(word for word in words if word not in generic_words)

    @staticmethod
    def _playback_match_score(query: str, candidate: str) -> float:
        """Allow small spelling differences while rejecting short fuzzy guesses."""
        if not query or not candidate:
            return 0.0
        if query == candidate:
            return 1.0
        if min(len(query), len(candidate)) < 6:
            return 0.0
        return SequenceMatcher(None, query, candidate, autojunk=False).ratio()

    async def _resolve_playback_media(
        self,
        name: str,
        media_type: str,
        player_ids: list[str],
        args: Dict[str, Any],
    ) -> str:
        """Search once and return only a clearly matching canonical media URI."""
        if media_type == "folder":
            raise ValueError("Folder names cannot be searched. Supply a Music Assistant folder URI.")
        guidance = "Use search_music_assistant to choose a canonical URI before playback."
        query = self._playback_match_text(name, media_type)
        if not query or len(name) > 256:
            raise ValueError(f"The media name is empty or too long to resolve. {guidance}")
        if not self.hass.services.has_service("music_assistant", "search"):
            raise ValueError(f"Music Assistant search is unavailable. {guidance}")

        entry_ids = self._player_config_entry_ids(player_ids)
        if len(entry_ids) > 1:
            raise ValueError(f"Playback targets span multiple Music Assistant instances. {guidance}")
        config_entry = self._resolve_music_assistant_instance(
            config_entry_id=next(iter(entry_ids), None)
        )
        service_data = {
            "config_entry_id": config_entry.entry_id,
            "name": name,
            "media_type": media_type,
            "limit": PLAYBACK_SEARCH_LIMIT,
        }
        for key in ("artist", "album"):
            if isinstance(args.get(key), str) and args[key].strip():
                service_data[key] = args[key].strip()
        try:
            async with asyncio.timeout(PLAYBACK_SEARCH_TIMEOUT):
                response = await self._async_call_service(
                    domain="music_assistant",
                    service="search",
                    service_data=service_data,
                    blocking=True,
                    return_response=True,
                )
        except Exception as err:
            raise ValueError(f"Music Assistant search failed. {guidance}") from err

        if not isinstance(response, dict) or _media_search_response_has_error(response):
            raise ValueError(f"Music Assistant returned an invalid search response. {guidance}")
        collection = response.get(media_type, response.get(f"{media_type}s"))
        if isinstance(collection, dict):
            collection = collection.get("items")
        if not isinstance(collection, list):
            raise ValueError(f"Music Assistant search was malformed. {guidance}")

        candidates: dict[str, dict[str, Any]] = {}
        for item in collection:
            if not isinstance(item, dict) or not (
                isinstance(item.get("name"), str)
                and item["name"].strip()
                and len(item["name"]) <= 256
                and self._is_canonical_music_assistant_uri(item.get("uri"))
                and item.get("media_type", media_type) == media_type
            ):
                raise ValueError(f"Music Assistant returned a malformed media item. {guidance}")
            normalized_name = self._playback_match_text(item["name"], media_type)
            score = self._playback_match_score(query, normalized_name)
            eligible = True
            for key in ("artist", "album"):
                if key not in service_data:
                    continue
                values = item.get("artists", item.get("artist")) if key == "artist" else item.get(key)
                values = values if isinstance(values, list) else [values]
                names = [value.get("name") if isinstance(value, dict) else value for value in values]
                constraint = self._playback_match_text(service_data[key])
                if not any(
                    isinstance(value, str)
                    and self._playback_match_score(
                        constraint, self._playback_match_text(value)
                    ) >= PLAYBACK_MATCH_THRESHOLD
                    for value in names
                ):
                    eligible = False
            candidate = {
                "uri": item["uri"],
                "name": normalized_name,
                "score": score,
                "eligible": eligible,
                "favorite": item.get("favorite") is True,
                "library": item["uri"].startswith("library://"),
            }
            existing = candidates.get(item["uri"])
            if existing is None or (
                candidate["eligible"], candidate["score"]
            ) > (
                existing["eligible"], existing["score"]
            ):
                candidates[item["uri"]] = candidate

        ranked = sorted(
            (
                candidate
                for candidate in candidates.values()
                if candidate["eligible"]
            ),
            key=lambda item: (-item["score"], item["uri"]),
        )
        if not ranked or ranked[0]["score"] < PLAYBACK_MATCH_THRESHOLD:
            raise ValueError(f"No high-confidence Music Assistant match was found. {guidance}")

        # Radio catalogs commonly return the same station from several providers.
        # Treat identical normalized station names as one semantic match, then prefer
        # the user's favorite/library representation without relying on provider order.
        if media_type == "radio":
            station_groups: dict[str, list[dict[str, Any]]] = {}
            for candidate in ranked:
                station_groups.setdefault(candidate["name"], []).append(candidate)
            semantic_matches = []
            for group in station_groups.values():
                if len(group) == 1:
                    semantic_matches.extend(group)
                    continue
                favorites = [item for item in group if item["favorite"]]
                libraries = [item for item in group if item["library"]]
                if len(favorites) == 1:
                    semantic_matches.append(favorites[0])
                elif not favorites and len(libraries) == 1:
                    semantic_matches.append(libraries[0])
                else:
                    # A shared display name is not identity evidence. Retain every
                    # unresolved station so the confidence-margin check fails closed.
                    semantic_matches.extend(group)
            ranked = sorted(
                semantic_matches,
                key=lambda item: (
                    -item["score"],
                    -int(item["favorite"]),
                    -int(item["library"]),
                    item["uri"],
                ),
            )

        if not ranked or ranked[0]["score"] < PLAYBACK_MATCH_THRESHOLD:
            raise ValueError(f"No high-confidence Music Assistant match was found. {guidance}")
        if len(ranked) > 1 and ranked[0]["score"] - ranked[1]["score"] < PLAYBACK_MATCH_MARGIN:
            raise ValueError(f"Music Assistant found ambiguous media matches. {guidance}")
        return ranked[0]["uri"]

    async def tool_list_music_assistant_instances(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """List configured Music Assistant instances."""
        del args

        instances = self._get_music_assistant_instances()
        if not instances:
            return self._text_result(
                "No Music Assistant config entries are currently configured in Home Assistant."
            )

        players = [
            dict(record["entity_info"])
            for record in self._get_music_assistant_player_catalog()
        ]
        player_counts: Dict[str, int] = {}
        for player in players:
            config_entry_id = player.get("config_entry_id")
            if config_entry_id:
                player_counts[config_entry_id] = player_counts.get(config_entry_id, 0) + 1

        payload = {
            "count": len(instances),
            "instances": [
                {
                    "config_entry_id": entry.entry_id,
                    "title": entry.title,
                    "player_count": player_counts.get(entry.entry_id, 0),
                }
                for entry in instances
            ],
        }
        return self._text_result(json.dumps(payload, indent=2, ensure_ascii=False))

    async def tool_search_music_assistant(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Search Music Assistant content."""
        name = str(args.get("name") or "").strip()
        if not name:
            return self._text_result("❌ Error: name is required for search_music_assistant.")

        try:
            config_entry = self._resolve_music_assistant_instance(
                config_entry_id=args.get("config_entry_id"),
                instance=args.get("instance"),
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}")

        within_id = str(args.get("within_media_content_id") or "").strip()
        within_type = str(args.get("within_media_content_type") or "").strip()
        if bool(within_id) != bool(within_type):
            return self._text_result(
                "❌ Error: within_media_content_id and within_media_content_type "
                "must be copied together from the same media search result.",
                is_error=True,
            )
        if within_id:
            return await self._search_music_assistant_within_result(
                args,
                config_entry_id=config_entry.entry_id,
                query=name,
                media_content_id=within_id,
                media_content_type=within_type,
            )

        service_data: Dict[str, Any] = {
            "config_entry_id": config_entry.entry_id,
            "name": name,
            "limit": self._coerce_int_arg(
                args.get("limit"), default=10, minimum=1, maximum=50
            ),
        }
        for key in ("artist", "album"):
            value = args.get(key)
            if isinstance(value, str):
                value = value.strip()
            if value not in (None, ""):
                service_data[key] = value
        media_type = args.get("media_type")
        normalized_media_type = self._normalize_music_assistant_media_type_filter(media_type)
        if media_type is not None and normalized_media_type is None:
            return self._text_result(
                f"❌ Error: media_type must be {MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_TEXT}, "
                "or a list of those values."
            )
        if normalized_media_type not in (None, [], ""):
            service_data["media_type"] = normalized_media_type
        if isinstance(args.get("library_only"), bool):
            service_data["library_only"] = args["library_only"]

        result = await self._call_music_assistant_response_service(
            service="search",
            service_data=service_data,
            summary_label=f"Music Assistant search for {name}",
        )
        return self._with_user_scope(
            result, self._service_user_scope("search", config_entry.entry_id)
        )

    async def _search_music_assistant_within_result(
        self,
        args: Dict[str, Any],
        *,
        config_entry_id: str,
        query: str,
        media_content_id: str,
        media_content_type: str,
    ) -> Dict[str, Any]:
        """Use HA's native media search service for a contextual MA search."""
        try:
            player_ids, resolution_text = await self._resolve_music_assistant_player_targets(
                area=args.get("area"),
                floor=args.get("floor"),
                label=args.get("label"),
                media_player=args.get("media_player"),
                config_entry_id=config_entry_id,
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}", is_error=True)

        if not self.hass.services.has_service("media_player", "search_media"):
            return self._text_result(
                "Home Assistant does not expose media_player.search_media.",
                is_error=True,
            )
        try:
            response = await self._async_call_service(
                "media_player",
                "search_media",
                {
                    "entity_id": player_ids,
                    "search_query": query,
                    "media_content_id": media_content_id,
                    "media_content_type": media_content_type,
                },
                blocking=True,
                return_response=True,
            )
        except Exception as err:
            _LOGGER.exception("Music Assistant contextual media search failed")
            return self._text_result(
                f"❌ Error: contextual Music Assistant search failed ({type(err).__name__}).",
                is_error=True,
            )

        serialized = self._serialize_service_response_value(response)
        result_error = _media_search_response_has_error(serialized)
        introduction = (
            "❌ Home Assistant returned an error for the contextual media search."
            if result_error
            else "✅ Searched within the selected Music Assistant result."
        )
        return self._with_user_scope(
            self._text_result(
                f"{introduction}\n{resolution_text}\n\nResponse:\n"
                + json.dumps(serialized, indent=2, ensure_ascii=False),
                is_error=result_error,
                response=serialized,
            ),
            self._contextual_search_user_scope(config_entry_id, media_content_id),
        )

    def _contextual_search_user_scope(
        self, config_entry_id: str, media_content_id: str
    ) -> Dict[str, str]:
        """Describe a contextual search; album and playlist contents stay shared."""
        if self._caller_context() is not None and any(
            marker in str(media_content_id) for marker in ("album/", "playlist/")
        ):
            return self._shared_user_scope(
                "home_assistant_unsupported",
                "shared Music Assistant account (Home Assistant searches album and "
                "playlist contents without the user).",
            )
        return self._service_user_scope("search_media", config_entry_id)

    async def tool_get_music_assistant_library(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Browse the Music Assistant library."""
        media_type = self._normalize_music_assistant_media_type_value(args.get("media_type"))
        if media_type is None:
            return self._text_result(
                f"❌ Error: media_type must be one of {MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_TEXT}."
            )

        try:
            config_entry = self._resolve_music_assistant_instance(
                config_entry_id=args.get("config_entry_id"),
                instance=args.get("instance"),
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}")

        service_data: Dict[str, Any] = {
            "config_entry_id": config_entry.entry_id,
            "media_type": media_type,
            "limit": self._coerce_int_arg(
                args.get("limit"), default=25, minimum=1, maximum=100
            ),
            "offset": self._coerce_int_arg(
                args.get("offset"), default=0, minimum=0, maximum=10000
            ),
        }
        for key in ("search", "order_by", "album_type"):
            if key == "album_type" and media_type != "album":
                # Home Assistant ignores album_type outside album reads.
                continue
            value = args.get(key)
            if isinstance(value, str):
                value = value.strip()
            if value not in (None, ""):
                service_data[key] = value
        for key in ("favorite", "album_artists_only"):
            if isinstance(args.get(key), bool):
                service_data[key] = args[key]

        summary_label = f"Music Assistant {media_type} library"
        try:
            response, user_scope = await self._get_library_as_caller(
                config_entry, service_data
            )
        except Exception as err:
            error_msg = f"Music Assistant get_library failed: {err}"
            _LOGGER.exception(error_msg)
            return self._text_result(f"❌ Error: {error_msg}", is_error=True)
        if response is not None:
            result = self._format_music_assistant_response(
                "get_library", response, summary_label
            )
        else:
            shared_data = dict(service_data)
            if "album_type" in shared_data:
                # Home Assistant's get_library schema takes a list of album types.
                shared_data["album_type"] = [shared_data["album_type"]]
            result = await self._call_music_assistant_response_service(
                service="get_library",
                service_data=shared_data,
                summary_label=summary_label,
            )
        return self._with_user_scope(result, user_scope)

    async def tool_get_music_assistant_queue(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Read Music Assistant queue details for target players."""
        if not self.hass.services.has_service("music_assistant", "get_queue"):
            return self._text_result(
                "The Home Assistant Music Assistant integration is not available or does not expose music_assistant.get_queue."
            )

        try:
            resolved_player_ids, resolution_text = await self._resolve_music_assistant_player_targets(
                area=args.get("area"),
                floor=args.get("floor"),
                label=args.get("label"),
                media_player=args.get("media_player"),
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}")

        items_requested = args.get("limit") is not None or args.get("offset") is not None
        limit = self._coerce_int_arg(
            args.get("limit"),
            default=QUEUE_ITEMS_DEFAULT_LIMIT,
            minimum=1,
            maximum=QUEUE_ITEMS_MAX_LIMIT,
        )
        offset = (
            None
            if args.get("offset") is None
            else self._coerce_int_arg(args.get("offset"), default=0, minimum=0, maximum=1_000_000)
        )
        items_supported = (MAJOR_VERSION, MINOR_VERSION) >= QUEUE_ITEMS_MIN_HA
        notes = []
        if items_requested and items_supported:
            # Read each player separately so one player without a queue does not
            # hide the others.
            result, listing_note = await self._list_music_assistant_queue_items(
                resolved_player_ids, limit, offset
            )
            if listing_note:
                notes.append(listing_note)
        else:
            result = await self._call_music_assistant_response_service(
                service="get_queue",
                service_data={"entity_id": resolved_player_ids},
                summary_label="Music Assistant queue",
            )
            # Error results from this helper carry no response payload.
            if items_requested and "response" in result and not result.get("isError"):
                notes.append(
                    "Listing queue items needs Home Assistant 2026.12 or newer. "
                    "Only the current and next items are shown."
                )
        queue_read = "response" in result and not result.get("isError")
        if resolution_text:
            notes.append(resolution_text)
        if notes and result.get("content"):
            # Keep notes ahead of the verbose response so truncation cannot drop them.
            head, separator, tail = result["content"][0]["text"].partition("\n")
            result["content"][0]["text"] = "\n".join([head, *notes]) + separator + tail

        if items_requested and items_supported and queue_read:
            player_entry_ids = self._player_config_entry_ids(resolved_player_ids) or None
            return self._with_user_scope(
                result, self._service_user_scope("get_queue", player_entry_ids)
            )
        return result

    async def _get_music_assistant_queue_for(
        self, player_id: str, limit: int = 0, offset: int = 0
    ) -> Dict[str, Any] | None:
        """Read one player's queue, with items when a limit is given."""
        service_data: Dict[str, Any] = {"entity_id": player_id}
        if limit:
            service_data.update(limit=limit, offset=offset)
        try:
            response = await self._async_call_service(
                domain="music_assistant",
                service="get_queue",
                service_data=service_data,
                blocking=True,
                return_response=True,
            )
        except Exception:
            _LOGGER.exception("Reading the Music Assistant queue failed")
            return None
        queue = response.get(player_id) if isinstance(response, dict) else None
        if not isinstance(queue, dict):
            return None
        if limit and not isinstance(queue.get("queue_items"), list):
            return None
        return queue

    async def _list_music_assistant_queue_items(
        self,
        player_ids: List[str],
        limit: int,
        offset: int | None,
    ) -> Tuple[Dict[str, Any], str | None]:
        """List queue items for each player, keeping details and items from one queue.

        Without an offset, the listing starts after each player's current item. Each
        player's entry is the listing response itself, so its details and items always
        describe the same queue.
        """
        details: Dict[str, Any] = {}
        failed = []
        for player_id in player_ids:
            listed = None
            start = offset if offset is not None else 0
            queue = None if offset is not None else await self._get_music_assistant_queue_for(
                player_id
            )
            if offset is None and queue is None:
                failed.append(player_id)
                continue
            # Retry once if the queue moved on between reading its position and its items.
            for _attempt in range(2):
                if offset is None:
                    current_index = queue.get("current_index")
                    start = current_index + 1 if type(current_index) is int else 0
                listed = await self._get_music_assistant_queue_for(player_id, limit, start)
                if listed is None or offset is not None or (
                    listed.get("queue_id") == queue.get("queue_id")
                    and listed.get("current_index") == queue.get("current_index")
                ):
                    break
                queue = listed
            else:
                listed = None
            if listed is None:
                failed.append(player_id)
                continue
            details[player_id] = {
                **self._serialize_service_response_value(listed),
                "queue_items_offset": start,
            }

        if not details:
            names = ", ".join(self._friendly_names_for_entities(failed))
            return self._text_result(
                f"❌ Error: The Music Assistant queue could not be read for {names}.",
                is_error=True,
            ), None
        result = self._format_music_assistant_response(
            "get_queue", details, "Music Assistant queue"
        )
        if failed:
            names = ", ".join(self._friendly_names_for_entities(failed))
            return result, f"The queue could not be read for {names}."
        return result, None

    async def tool_control_music_assistant_player(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Control playback, queue settings, or volume for Music Assistant players."""
        action = str(args.get("action") or "").strip().lower()
        if action not in {
            "pause",
            "resume",
            "toggle",
            "stop",
            "next",
            "previous",
            "seek",
            "skip",
            "set_volume",
            "volume_up",
            "volume_down",
            "mute",
            "shuffle",
            "repeat",
            "clear_queue",
            "select_source",
        }:
            return self._text_result(
                "❌ Error: action must be one of pause, resume, toggle, stop, next, previous, seek, skip, set_volume, volume_up, volume_down, mute, shuffle, repeat, clear_queue, or select_source."
            )

        try:
            resolved_player_ids, resolution_text = await self._resolve_music_assistant_player_targets(
                area=args.get("area"),
                floor=args.get("floor"),
                label=args.get("label"),
                media_player=args.get("media_player"),
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}")

        service = {
            "pause": "media_pause",
            "resume": "media_play",
            "toggle": "media_play_pause",
            "stop": "media_stop",
            "next": "media_next_track",
            "previous": "media_previous_track",
            "volume_up": "volume_up",
            "volume_down": "volume_down",
            "clear_queue": "clear_playlist",
        }.get(action)

        service_data: Dict[str, Any] = {}
        detail_text: str | None = None

        if action == "seek":
            if args.get("position") is None:
                return self._text_result("❌ Error: position is required for seek.")
            service = "media_seek"
            service_data["seek_position"] = self._coerce_int_arg(
                args.get("position"),
                default=0,
                minimum=0,
                maximum=24 * 60 * 60,
            )
            detail_text = f"Position: {service_data['seek_position']} seconds."
        elif action == "skip":
            service = "media_seek"
            seconds = self._coerce_int_arg(
                args.get("seconds"),
                default=10,
                minimum=-(24 * 60 * 60),
                maximum=24 * 60 * 60,
            )
            return await self._skip_music_assistant_players(
                resolved_player_ids=resolved_player_ids,
                seconds=seconds,
                resolution_text=resolution_text,
            )
        elif action == "select_source":
            return await self._select_music_assistant_source(
                resolved_player_ids=resolved_player_ids,
                source=args.get("source"),
                resolution_text=resolution_text,
            )
        elif action == "set_volume":
            if args.get("volume_level") is None:
                return self._text_result(
                    "❌ Error: volume_level is required for set_volume."
                )
            service = "volume_set"
            volume_percent = self._coerce_int_arg(
                args.get("volume_level"),
                default=0,
                minimum=0,
                maximum=100,
            )
            service_data["volume_level"] = volume_percent / 100
            detail_text = f"Volume: {volume_percent}%."
        elif action == "mute":
            if not isinstance(args.get("muted"), bool):
                return self._text_result("❌ Error: muted is required for mute.")
            service = "volume_mute"
            service_data["is_volume_muted"] = args["muted"]
            detail_text = f"Muted: {'yes' if args['muted'] else 'no'}."
        elif action == "shuffle":
            if not isinstance(args.get("shuffle"), bool):
                return self._text_result("❌ Error: shuffle is required for shuffle.")
            service = "shuffle_set"
            service_data["shuffle"] = args["shuffle"]
            detail_text = f"Shuffle: {'on' if args['shuffle'] else 'off'}."
        elif action == "repeat":
            repeat = str(args.get("repeat") or "").strip().lower()
            if repeat not in {"off", "one", "all"}:
                return self._text_result(
                    "❌ Error: repeat is required for repeat and must be off, one, or all."
                )
            service = "repeat_set"
            service_data["repeat"] = repeat
            detail_text = f"Repeat: {repeat}."

        if service is None:
            return self._text_result(
                f"❌ Error: Unsupported Music Assistant control action: {action}."
            )

        return await self._call_music_assistant_media_player_service(
            service=service,
            service_data=service_data,
            action_label=action,
            resolved_player_ids=resolved_player_ids,
            resolution_text=resolution_text,
            detail_text=detail_text,
        )

    async def tool_transfer_music_assistant_queue(
        self,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Transfer a Music Assistant queue between two players."""
        if not self.hass.services.has_service("music_assistant", "transfer_queue"):
            return self._text_result(
                "The Home Assistant Music Assistant integration is not available or does not expose music_assistant.transfer_queue."
            )

        source_values = self._normalize_target_values(args.get("source_media_player"))
        if not any(
            self._normalize_target_values(args.get(key))
            for key in ("area", "floor", "label", "media_player")
        ):
            return self._text_result(
                "❌ Error: target area, floor, label, or media_player is required for transfer_music_assistant_queue."
            )

        try:
            if source_values:
                source_player_ids, _source_resolution_text = await self._resolve_music_assistant_player_targets(
                    media_player=args.get("source_media_player"),
                )
            else:
                source_player_ids = []
            target_player_ids, target_resolution_text = await self._resolve_music_assistant_player_targets(
                area=args.get("area"),
                floor=args.get("floor"),
                label=args.get("label"),
                media_player=args.get("media_player"),
            )
        except ValueError as err:
            return self._text_result(f"❌ Error: {err}")

        if source_player_ids and len(source_player_ids) != 1:
            return self._text_result(
                "❌ Error: source_media_player must resolve to exactly one Music Assistant player."
            )
        if len(target_player_ids) != 1:
            return self._text_result(
                "❌ Error: target selectors must resolve to exactly one Music Assistant player."
            )
        if source_player_ids and source_player_ids[0] == target_player_ids[0]:
            return self._text_result(
                "❌ Error: source and target Music Assistant players must be different."
            )
        # Home Assistant checks the target entity only. Music Assistant stops and
        # clears the source queue, so the requesting user must control it too.
        # Without a named source, Home Assistant picks any playing queue, including
        # players that are hidden or have no entity, so only admins may omit it.
        if source_player_ids:
            source_allowed = await self._caller_can_control(source_player_ids)
        else:
            source_allowed = await self._caller_is_unrestricted()
        if not source_allowed:
            return self._text_result(
                "❌ Error: the requesting user cannot control "
                + (
                    "the source Music Assistant player."
                    if source_player_ids
                    else "every Music Assistant player. Name a source_media_player "
                    "they can control."
                ),
                is_error=True,
            )

        service_data: Dict[str, Any] = {
            "entity_id": target_player_ids[0],
        }
        if source_player_ids:
            service_data["source_player"] = source_player_ids[0]
        if isinstance(args.get("auto_play"), bool):
            service_data["auto_play"] = args["auto_play"]

        self._publish_progress(
            "tool_start",
            "Transferring Music Assistant queue",
            tool="transfer_music_assistant_queue",
        )

        try:
            await self._async_call_service(
                domain="music_assistant",
                service="transfer_queue",
                service_data=service_data,
                blocking=True,
                return_response=False,
            )
        except Exception as err:
            error_msg = f"Music Assistant queue transfer failed: {err}"
            _LOGGER.exception(error_msg)
            return self._text_result(f"❌ Error: {error_msg}")

        self._publish_progress(
            "tool_complete",
            "Music Assistant queue transferred",
            tool="transfer_music_assistant_queue",
            success=True,
        )

        target_name = self._friendly_names_for_entities(target_player_ids)[0]
        if source_player_ids:
            source_name = self._friendly_names_for_entities(source_player_ids)[0]
            transfer_text = (
                f"✅ Transferred Music Assistant queue from {source_name} to {target_name}."
            )
        else:
            transfer_text = f"✅ Transferred active Music Assistant queue to {target_name}."
        text_parts = [
            transfer_text,
            target_resolution_text,
        ]
        if isinstance(args.get("auto_play"), bool):
            text_parts.append(f"Auto play: {'yes' if args['auto_play'] else 'no'}.")
        return self._text_result("\n".join(text_parts))

    def _caller_context(self) -> Context | None:
        """Return the native context of the Home Assistant user asking, if any.

        Only MCP Assist's own in-process conversation dispatch supplies it. HTTP MCP
        clients cannot claim a user through tool arguments or request metadata.
        """
        scope = current_ha_scope()
        context = scope.context if scope is not None else None
        if isinstance(context, Context) and context.user_id:
            return context
        return None

    async def _async_call_service(self, *args: Any, **kwargs: Any) -> Any:
        """Call a Home Assistant service as the requesting user when one is known.

        Home Assistant then applies that user's entity permissions, and recent
        music_assistant releases act as the user's linked Music Assistant account.
        """
        context = self._caller_context()
        if context is not None:
            kwargs.setdefault("context", context)
        return await self.hass.services.async_call(*args, **kwargs)

    @staticmethod
    def _accepts_keywords(method: Any, *names: str) -> bool:
        """Return whether a client method accepts the given keyword arguments."""
        if not callable(method):
            return False
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            return False
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            return True
        return all(name in parameters for name in names)

    async def _caller_user(self):
        """Return the requesting Home Assistant user, if any."""
        context = self._caller_context()
        if context is None:
            return None
        return await self.hass.auth.async_get_user(context.user_id)

    async def _caller_is_unrestricted(self) -> bool:
        """Return whether there is no requesting user or the user is an admin."""
        if self._caller_context() is None:
            return True
        user = await self._caller_user()
        return user is not None and user.is_admin

    async def _caller_can_control(self, entity_ids: List[str]) -> bool:
        """Return whether the requesting user, if any, may control every entity."""
        if await self._caller_is_unrestricted():
            return True
        user = await self._caller_user()
        if user is None or not entity_ids:
            return False
        return all(
            user.permissions.check_entity(entity_id, POLICY_CONTROL)
            for entity_id in entity_ids
        )

    def _shared_user_scope(self, reason: str, detail: str) -> Dict[str, str]:
        """Describe a result that used Music Assistant's shared default account."""
        return {"scope": USER_SCOPE_SHARED, "reason": reason, "detail": detail}

    def _no_user_scope(self) -> Dict[str, str]:
        return self._shared_user_scope(
            "no_home_assistant_user",
            "shared Music Assistant account (no Home Assistant user on this request).",
        )

    def _service_user_scope(
        self, service: str, config_entry_ids: str | Collection[str] | None = None
    ) -> Dict[str, str]:
        """Describe whose Music Assistant view a music_assistant service call used."""
        if self._caller_context() is None:
            return self._no_user_scope()
        minimum = CALLER_SCOPED_SERVICE_MIN_HA.get(service)
        if minimum is None or (MAJOR_VERSION, MINOR_VERSION) < minimum:
            return self._shared_user_scope(
                "home_assistant_unsupported",
                "shared Music Assistant account (this Home Assistant release does not "
                "pass the user here).",
            )
        if self._music_assistant_servers_lack_users(config_entry_ids):
            return self._shared_user_scope(
                "music_assistant_unsupported",
                "shared Music Assistant account (Music Assistant before 2.11 has no "
                "per-user accounts).",
            )
        return {
            "scope": USER_SCOPE_USER_OR_SHARED,
            "reason": "home_assistant_linked_user",
            "detail": (
                "requesting user's Music Assistant account, or the shared account if "
                "Music Assistant has none for them."
            ),
        }

    @staticmethod
    def _with_user_scope(result: Dict[str, Any], user_scope: Dict[str, str]) -> Dict[str, Any]:
        """Attach whose Music Assistant view produced a successful result."""
        if result.get("isError"):
            return result
        result["user_scope"] = dict(user_scope)
        content = result.get("content")
        if content and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
            head, separator, tail = content[0]["text"].partition("\n")
            content[0]["text"] = f"{head}\nUser scope: {user_scope['detail']}{separator}{tail}"
        return result

    async def _get_library_as_caller(
        self,
        config_entry: Any,
        service_data: Dict[str, Any],
    ) -> Tuple[Any, Dict[str, str]]:
        """Read the library as the requesting user's own Music Assistant account.

        Home Assistant's music_assistant.get_library only accepts a Music Assistant
        username, so this asks the integration's client to act as the Home Assistant
        user through their provider link. It returns no response, so the caller
        uses the shared service, whenever that is unavailable or the user has no
        linked account. Permission errors propagate instead of widening access.
        """
        context = self._caller_context()
        if context is None:
            return None, self._no_user_scope()
        unsupported = self._shared_user_scope(
            "music_assistant_unsupported",
            "shared Music Assistant account (personal libraries need Music Assistant "
            "2.11 and Home Assistant 2026.8 or newer).",
        )
        try:
            # Music Assistant stays an optional integration: load its response
            # schema only when it is installed, without declaring a dependency.
            ma_schemas = importlib.import_module(MUSIC_ASSISTANT_SCHEMAS_MODULE)
            library_results_schema = ma_schemas.LIBRARY_RESULTS_SCHEMA
            media_item_dict_from_mass_item = ma_schemas.media_item_dict_from_mass_item
            from music_assistant_models.auth import AuthProviderType
            from music_assistant_models.enums import AlbumType
            from music_assistant_models.errors import (
                InvalidCommand,
                InvalidDataError,
                UserNotFoundError,
            )
        except (ImportError, AttributeError):
            return None, unsupported
        try:
            from music_assistant_client.exceptions import InvalidServerVersion
        except ImportError:  # pragma: no cover - depends on the installed client
            InvalidServerVersion = InvalidCommand

        runtime_data = (
            getattr(config_entry, "runtime_data", None)
            if getattr(config_entry, "state", None) is ConfigEntryState.LOADED
            else None
        )
        mass = getattr(runtime_data, "mass", None)
        schema_version = getattr(getattr(mass, "server_info", None), "schema_version", None)
        media_type = service_data["media_type"]
        method = getattr(getattr(mass, "music", None), f"get_library_{media_type}s", None)
        if (
            type(schema_version) is not int
            or schema_version < USER_LIBRARY_MIN_SCHEMA
            or not self._accepts_keywords(method, "user")
        ):
            # Home Assistant 2026.7 and older bundle a client without `user`.
            return None, unsupported

        order_by = service_data.get("order_by", "name")
        params: Dict[str, Any] = {
            "favorite": service_data.get("favorite"),
            "search": service_data.get("search"),
            "limit": service_data["limit"],
            "offset": service_data["offset"],
            "order_by": order_by,
            "user": {
                "provider": AuthProviderType.HOME_ASSISTANT.value,
                "user_id": context.user_id,
                "required": True,
            },
        }
        if media_type == "artist":
            params["album_artists_only"] = bool(service_data.get("album_artists_only"))
        if "album_type" in service_data:
            album_type = str(service_data["album_type"]).strip().lower()
            if (
                media_type != "album"
                or album_type not in {member.value for member in AlbumType}
                or not self._accepts_keywords(method, "album_types")
            ):
                return None, self._shared_user_scope(
                    "music_assistant_unsupported",
                    "shared Music Assistant account (the personal library read does not "
                    "support this album_type request).",
                )
            params["album_types"] = [AlbumType(album_type)]
        try:
            async with asyncio.timeout(USER_LIBRARY_TIMEOUT):
                items = await method(**params)
        except UserNotFoundError:
            return None, self._shared_user_scope(
                "no_linked_music_assistant_user",
                "shared Music Assistant account (the requesting user has no linked "
                "Music Assistant account).",
            )
        except (InvalidCommand, InvalidDataError, InvalidServerVersion):
            _LOGGER.debug("Music Assistant rejected a per-user library read", exc_info=True)
            return None, unsupported

        response = library_results_schema(
            {
                "items": [media_item_dict_from_mass_item(mass, item) for item in items],
                "limit": service_data["limit"],
                "offset": service_data["offset"],
                "order_by": order_by,
                "media_type": media_type,
            }
        )
        return response, {
            "scope": USER_SCOPE_USER,
            "reason": "music_assistant_linked_user",
            "detail": "requesting user's own Music Assistant account.",
        }

    def _publish_progress(self, stage: str, message: str, **payload: Any) -> None:
        """Forward progress updates to the shared MCP server when available."""
        server = self.hass.data.get(DOMAIN, {}).get("shared_mcp_server")
        publish_progress = getattr(server, "publish_progress", None) if server else None
        if callable(publish_progress):
            publish_progress(stage, message, **payload)

    @staticmethod
    def _text_result(
        text: str,
        *,
        is_error: bool = False,
        response: Any | None = None,
    ) -> Dict[str, Any]:
        """Build a standard text MCP result."""
        result: Dict[str, Any] = {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }
        if response is not None:
            result["response"] = response
        return result

    def _music_assistant_schema_versions(
        self, config_entry_ids: str | Collection[str] | None = None
    ) -> List[int] | None:
        """Return the schema of every loaded server in scope, or None if any is unknown."""
        if isinstance(config_entry_ids, str):
            config_entry_ids = {config_entry_ids}
        schema_versions = []
        for entry in self._get_music_assistant_instances():
            if getattr(entry, "state", None) is not ConfigEntryState.LOADED:
                continue
            if config_entry_ids is not None and entry.entry_id not in config_entry_ids:
                continue
            mass = getattr(getattr(entry, "runtime_data", None), "mass", None)
            schema_version = getattr(getattr(mass, "server_info", None), "schema_version", None)
            if type(schema_version) is not int:
                return None
            schema_versions.append(schema_version)
        return schema_versions

    def _music_assistant_servers_lack_users(
        self, config_entry_ids: str | Collection[str] | None = None
    ) -> bool:
        """Return True only when every loaded server in scope reports a pre-2.11 schema."""
        schema_versions = self._music_assistant_schema_versions(config_entry_ids)
        return bool(schema_versions) and all(
            version < USER_LIBRARY_MIN_SCHEMA for version in schema_versions
        )

    def _music_assistant_servers_reach_schema(
        self, minimum: int, config_entry_ids: Collection[str]
    ) -> bool:
        """Return True only when every targeted server is loaded and at least this schema."""
        if not config_entry_ids:
            return False
        schema_versions = self._music_assistant_schema_versions(config_entry_ids)
        return (
            schema_versions is not None
            and len(schema_versions) == len(set(config_entry_ids))
            and all(version >= minimum for version in schema_versions)
        )

    def _player_config_entry_ids(self, player_ids: List[str]) -> set[str]:
        """Return the Music Assistant config entries behind the given players."""
        registry = er.async_get(self.hass)
        return {
            entry.config_entry_id
            for entity_id in player_ids
            if (entry := registry.async_get(entity_id)) is not None and entry.config_entry_id
        }

    def _get_music_assistant_instances(self) -> List[Any]:
        """Return configured Music Assistant config entries."""
        return list(self.hass.config_entries.async_entries("music_assistant"))

    def _resolve_music_assistant_instance(
        self,
        *,
        config_entry_id: Any = None,
        instance: Any = None,
    ) -> Any:
        """Resolve a single Music Assistant config entry."""
        instances = self._get_music_assistant_instances()
        if not instances:
            raise ValueError("No Music Assistant instances are configured in Home Assistant.")

        config_entry_id_text = str(config_entry_id or "").strip()
        instance_text = str(instance or "").strip().casefold()

        matched = instances
        if config_entry_id_text:
            matched = [
                entry for entry in matched if entry.entry_id == config_entry_id_text
            ]
            if not matched:
                raise ValueError(
                    f"No Music Assistant instance matched config_entry_id '{config_entry_id_text}'."
                )

        if instance_text:
            exact_matches = [
                entry for entry in matched if entry.title.casefold() == instance_text
            ]
            if exact_matches:
                matched = exact_matches
            else:
                partial_matches = [
                    entry for entry in matched if instance_text in entry.title.casefold()
                ]
                if partial_matches:
                    matched = partial_matches
                else:
                    raise ValueError(
                        f"No Music Assistant instance matched '{instance}'. Use list_music_assistant_instances first."
                    )

        if len(matched) == 1:
            return matched[0]

        raise ValueError(
            "Multiple Music Assistant instances are configured. Use list_music_assistant_instances and pass config_entry_id or instance."
        )

    def _get_music_assistant_player_catalog(self) -> List[Dict[str, Any]]:
        """Build a catalog of exposed Music Assistant players."""
        entity_registry = er.async_get(self.hass)
        device_registry = dr.async_get(self.hass)
        area_registry = ar.async_get(self.hass)
        floor_registry = fr.async_get(self.hass) if fr else None
        label_registry = lr.async_get(self.hass) if lr else None

        catalog: List[Dict[str, Any]] = []
        for state_obj in self.hass.states.async_all():
            if state_obj.domain != "media_player":
                continue
            if not async_should_expose(self.hass, "conversation", state_obj.entity_id):
                continue

            entity_entry = entity_registry.async_get(state_obj.entity_id)
            if not is_music_assistant_entity(self.hass, entity_entry):
                continue

            entity_context = self.discovery._get_entity_context(
                entity_entry,
                device_registry,
                area_registry,
                floor_registry,
                label_registry,
            )
            entity_info = self.discovery._create_entity_info(
                state_obj,
                entity_entry=entity_entry,
                entity_context=entity_context,
            )

            config_entry_id = getattr(entity_entry, "config_entry_id", None)
            config_entry = (
                self.hass.config_entries.async_get_entry(config_entry_id)
                if config_entry_id
                else None
            )
            if config_entry_id:
                entity_info["config_entry_id"] = config_entry_id
            if config_entry:
                entity_info["instance_title"] = config_entry.title
            entity_info["integration"] = "music_assistant"
            for attr in (
                "media_title",
                "media_artist",
                "media_album_name",
                "source",
                "volume_level",
                "is_volume_muted",
            ):
                if attr in state_obj.attributes:
                    entity_info[attr] = self._serialize_service_response_value(
                        state_obj.attributes.get(attr)
                    )
            source_list = state_obj.attributes.get("source_list")
            if isinstance(source_list, (list, tuple)) and source_list:
                entity_info["source_list"] = [
                    str(name) for name in source_list[:SOURCE_LIST_MAX_ITEMS]
                ]

            catalog.append(
                {
                    "entity_id": state_obj.entity_id,
                    "state_obj": state_obj,
                    "entity_entry": entity_entry,
                    "entity_context": entity_context,
                    "entity_info": entity_info,
                }
            )

        catalog.sort(
            key=lambda record: (
                record["entity_info"].get("name", "").casefold(),
                record["entity_id"],
            )
        )
        return catalog

    def _resolve_music_assistant_area_values(
        self,
        area_values: List[str],
        area_registry: Any,
        floor_registry: Any,
    ) -> Tuple[set[str], set[str]]:
        """Resolve Music Assistant area selectors, with floor fallback."""
        area_ids: set[str] = set()
        floor_ids: set[str] = set()

        for value in area_values:
            area_entry = self.discovery._resolve_area_entry(value, area_registry)
            if area_entry is not None:
                area_ids.add(area_entry.id)
                continue

            floor_entry = self.discovery._resolve_floor_entry(value, floor_registry)
            if floor_entry is not None:
                floor_ids.add(floor_entry.floor_id)
                continue

            raise ValueError(
                f"No Home Assistant area or floor matched '{value}' for Music Assistant targeting."
            )

        return area_ids, floor_ids

    def _match_music_assistant_player_term(
        self,
        catalog: List[Dict[str, Any]],
        search_term: str,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Resolve a player selector term to the strongest matching players."""
        normalized_term = str(search_term or "").strip().casefold()
        if not normalized_term:
            return [], []

        scored_matches: List[Tuple[int, Dict[str, Any], List[str]]] = []
        for record in catalog:
            score, reasons = self.discovery._get_entity_match_details(
                normalized_term,
                record["state_obj"],
                record["entity_entry"],
                record["entity_context"],
            )
            if score > 0:
                scored_matches.append((score, record, reasons))

        if not scored_matches:
            raise ValueError(
                f"No Music Assistant player matched '{search_term}'. Use list_music_assistant_players first."
            )

        best_score = max(score for score, _, _ in scored_matches)
        best_matches = [
            {
                **record,
                "match_score": score,
                "match_reasons": reasons,
            }
            for score, record, reasons in scored_matches
            if score == best_score
        ]

        if len(best_matches) > 5:
            raise ValueError(
                f"Music Assistant player selector '{search_term}' is too broad. Use list_music_assistant_players to narrow it down."
            )

        return best_matches, [match["entity_info"]["name"] for match in best_matches]

    async def _discover_music_assistant_players(
        self,
        *,
        area: Any = None,
        floor: Any = None,
        label: Any = None,
        name_contains: Any = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Discover Music Assistant players with alias-aware filters."""
        catalog = self._get_music_assistant_player_catalog()
        if not catalog:
            return []

        area_values = self._normalize_target_values(area)
        floor_values = self._normalize_target_values(floor)
        label_values = self._normalize_target_values(label)

        area_registry = ar.async_get(self.hass)
        floor_registry = fr.async_get(self.hass) if fr else None
        label_registry = lr.async_get(self.hass) if lr else None

        area_ids: set[str] = set()
        floor_ids: set[str] = set()
        if area_values:
            resolved_area_ids, resolved_floor_ids = self._resolve_music_assistant_area_values(
                area_values,
                area_registry,
                floor_registry,
            )
            area_ids.update(resolved_area_ids)
            floor_ids.update(resolved_floor_ids)

        for value in floor_values:
            floor_entry = self.discovery._resolve_floor_entry(value, floor_registry)
            if floor_entry is None:
                raise ValueError(
                    f"No Home Assistant floor matched '{value}' for Music Assistant filtering."
                )
            floor_ids.add(floor_entry.floor_id)

        label_ids: set[str] = set()
        for value in label_values:
            label_entry = self.discovery._resolve_label_entry(value, label_registry)
            if label_entry is None:
                raise ValueError(
                    f"No Home Assistant label matched '{value}' for Music Assistant filtering."
                )
            label_ids.add(label_entry.label_id)

        filtered_records = []
        for record in catalog:
            info = record["entity_info"]
            if area_ids and info.get("area_id") not in area_ids:
                continue
            if floor_ids and info.get("floor_id") not in floor_ids:
                continue
            if label_ids and not label_ids.intersection(set(info.get("label_ids", []))):
                continue
            filtered_records.append(record)

        search_term = str(name_contains or "").strip().casefold()
        if search_term:
            scored_records = []
            for record in filtered_records:
                score, reasons = self.discovery._get_entity_match_details(
                    search_term,
                    record["state_obj"],
                    record["entity_entry"],
                    record["entity_context"],
                )
                if score <= 0:
                    continue
                entity_info = dict(record["entity_info"])
                entity_info["match_score"] = score
                entity_info["match_reasons"] = reasons
                scored_records.append((score, entity_info))

            scored_records.sort(
                key=lambda item: (-item[0], item[1].get("name", "").casefold(), item[1]["entity_id"])
            )
            return [entity_info for _, entity_info in scored_records[:limit]]

        return [dict(record["entity_info"]) for record in filtered_records[:limit]]

    async def _resolve_music_assistant_player_targets(
        self,
        *,
        area: Any = None,
        floor: Any = None,
        label: Any = None,
        media_player: Any = None,
        config_entry_id: str | None = None,
    ) -> Tuple[List[str], str]:
        """Resolve selectors to concrete Music Assistant player entity IDs."""
        catalog = self._get_music_assistant_player_catalog()
        if config_entry_id:
            catalog = [
                record for record in catalog
                if record["entity_info"].get("config_entry_id") == config_entry_id
            ]
        if not catalog:
            raise ValueError("No exposed Music Assistant players are available.")

        area_values = self._normalize_target_values(area)
        floor_values = self._normalize_target_values(floor)
        label_values = self._normalize_target_values(label)
        media_player_values = self._normalize_target_values(media_player)

        area_registry = ar.async_get(self.hass)
        floor_registry = fr.async_get(self.hass) if fr else None
        label_registry = lr.async_get(self.hass) if lr else None

        selector_sets: List[set[str]] = []

        if area_values:
            area_ids, floor_ids = self._resolve_music_assistant_area_values(
                area_values,
                area_registry,
                floor_registry,
            )
            matched = {
                record["entity_id"]
                for record in catalog
                if (
                    (area_ids and record["entity_info"].get("area_id") in area_ids)
                    or (floor_ids and record["entity_info"].get("floor_id") in floor_ids)
                )
            }
            if not matched:
                raise ValueError(
                    f"No Music Assistant players matched area selector(s): {', '.join(area_values)}"
                )
            selector_sets.append(matched)

        if floor_values:
            floor_ids = set()
            for value in floor_values:
                floor_entry = self.discovery._resolve_floor_entry(value, floor_registry)
                if floor_entry is None:
                    raise ValueError(
                        f"No Home Assistant floor matched '{value}' for Music Assistant targeting."
                    )
                floor_ids.add(floor_entry.floor_id)

            matched = {
                record["entity_id"]
                for record in catalog
                if record["entity_info"].get("floor_id") in floor_ids
            }
            if not matched:
                raise ValueError(
                    f"No Music Assistant players matched floor selector(s): {', '.join(floor_values)}"
                )
            selector_sets.append(matched)

        if label_values:
            label_ids = set()
            for value in label_values:
                label_entry = self.discovery._resolve_label_entry(value, label_registry)
                if label_entry is None:
                    raise ValueError(
                        f"No Home Assistant label matched '{value}' for Music Assistant targeting."
                    )
                label_ids.add(label_entry.label_id)

            matched = {
                record["entity_id"]
                for record in catalog
                if label_ids.intersection(set(record["entity_info"].get("label_ids", [])))
            }
            if not matched:
                raise ValueError(
                    f"No Music Assistant players matched label selector(s): {', '.join(label_values)}"
                )
            selector_sets.append(matched)

        if media_player_values:
            matched_entity_ids: set[str] = set()
            for value in media_player_values:
                matches, _match_names = self._match_music_assistant_player_term(catalog, value)
                matched_entity_ids.update(match["entity_id"] for match in matches)
            selector_sets.append(matched_entity_ids)

        if selector_sets:
            resolved_entity_ids = sorted(set.intersection(*selector_sets))
            if not resolved_entity_ids:
                raise ValueError(
                    "No Music Assistant players matched the combined selectors."
                )
        else:
            if len(catalog) == 1:
                resolved_entity_ids = [catalog[0]["entity_id"]]
            else:
                raise ValueError(
                    "Music Assistant playback needs a target player, area, floor, or label when multiple Music Assistant players are exposed."
                )

        return (
            resolved_entity_ids,
            "Resolved Music Assistant players: "
            + ", ".join(self._friendly_names_for_entities(resolved_entity_ids)),
        )

    @staticmethod
    def _normalize_music_assistant_media_id(value: Any) -> Any:
        """Normalize Music Assistant media_id input, including semicolon lists."""
        if value is None:
            return None

        if isinstance(value, (list, tuple, set)):
            normalized_values = []
            for item in value:
                item_text = str(item).strip()
                if item_text:
                    normalized_values.append(item_text)
            if not normalized_values:
                return None
            return normalized_values if len(normalized_values) > 1 else normalized_values[0]

        value_text = str(value).strip()
        if not value_text:
            return None

        if ";" in value_text:
            parts = [part.strip() for part in value_text.split(";") if part.strip()]
            if parts:
                return parts if len(parts) > 1 else parts[0]

        return value_text

    @staticmethod
    def _normalize_music_assistant_media_type_filter(value: Any) -> Any:
        """Normalize Music Assistant media_type filters."""
        if value is None:
            return None

        if isinstance(value, (list, tuple, set)):
            normalized = []
            for item in value:
                item_text = MusicAssistantTool._normalize_music_assistant_media_type_value(item)
                if item_text is not None and item_text not in normalized:
                    normalized.append(item_text)
            return normalized or None

        value_text = str(value).strip().lower()
        if not value_text:
            return None
        if "," in value_text:
            parts = [
                part.strip()
                for part in value_text.replace(";", ",").split(",")
                if part.strip()
            ]
            normalized = []
            for part in parts:
                item_text = MusicAssistantTool._normalize_music_assistant_media_type_value(part)
                if item_text is not None and item_text not in normalized:
                    normalized.append(item_text)
            return normalized or None
        return MusicAssistantTool._normalize_music_assistant_media_type_value(value_text)

    @staticmethod
    def _normalize_music_assistant_media_type_value(value: Any) -> str | None:
        """Normalize one Music Assistant library/search media type value."""
        value_text = str(value).strip().lower()
        if not value_text:
            return None
        value_text = MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_ALIASES.get(value_text, value_text)
        return value_text if value_text in MUSIC_ASSISTANT_LIBRARY_MEDIA_TYPE_SET else None

    async def _call_music_assistant_response_service(
        self,
        *,
        service: str,
        service_data: Dict[str, Any],
        summary_label: str,
    ) -> Dict[str, Any]:
        """Call a Music Assistant response service and format the result."""
        if not self.hass.services.has_service("music_assistant", service):
            return self._text_result(
                f"The Home Assistant Music Assistant integration does not expose music_assistant.{service}."
            )

        self._publish_progress(
            "tool_start",
            f"Calling Music Assistant {service}",
            tool=f"music_assistant.{service}",
        )

        try:
            response = await self._async_call_service(
                domain="music_assistant",
                service=service,
                service_data=service_data,
                blocking=True,
                return_response=True,
            )
        except Exception as err:
            error_msg = f"Music Assistant {service} failed: {err}"
            _LOGGER.exception(error_msg)
            return self._text_result(f"❌ Error: {error_msg}")

        self._publish_progress(
            "tool_complete",
            f"Music Assistant {service} completed",
            tool=f"music_assistant.{service}",
            success=True,
        )
        return self._format_music_assistant_response(service, response, summary_label)

    def _format_music_assistant_response(
        self,
        service: str,
        response: Any,
        summary_label: str,
    ) -> Dict[str, Any]:
        """Format a Music Assistant response for the model."""
        serialized_response = self._serialize_service_response_value(response)
        text_parts = [f"✅ Retrieved {summary_label}."]
        summary_lines = summarize_music_assistant_response(service, serialized_response)
        if summary_lines:
            text_parts.append("")
            text_parts.extend(summary_lines)
        text_parts.append("")
        text_parts.append("Response:")
        text_parts.append(json.dumps(serialized_response, indent=2, ensure_ascii=False))

        return self._text_result(
            "\n".join(text_parts),
            response=serialized_response,
        )

    async def _call_music_assistant_media_player_service(
        self,
        *,
        service: str,
        service_data: Dict[str, Any],
        action_label: str,
        resolved_player_ids: List[str],
        resolution_text: str,
        detail_text: str | None = None,
    ) -> Dict[str, Any]:
        """Call a media_player service for resolved Music Assistant players."""
        if not self.hass.services.has_service("media_player", service):
            return self._text_result(
                f"Home Assistant does not expose media_player.{service}."
            )

        self._publish_progress(
            "tool_start",
            f"Running Music Assistant {action_label}",
            tool="control_music_assistant_player",
            action=action_label,
            target_count=len(resolved_player_ids),
        )

        try:
            await self._async_call_service(
                domain="media_player",
                service=service,
                service_data={**service_data, "entity_id": resolved_player_ids},
                blocking=True,
                return_response=False,
            )
        except Exception as err:
            error_msg = f"Music Assistant {action_label} failed: {err}"
            _LOGGER.exception(error_msg)
            return self._text_result(f"❌ Error: {error_msg}")

        self._publish_progress(
            "tool_complete",
            f"Music Assistant {action_label} completed",
            tool="control_music_assistant_player",
            action=action_label,
            success=True,
            target_count=len(resolved_player_ids),
        )

        target_text = ", ".join(self._friendly_names_for_entities(resolved_player_ids))
        text_parts = [
            f"✅ Completed Music Assistant {action_label.replace('_', ' ')} for {target_text}."
        ]
        if detail_text:
            text_parts.append(detail_text)
        if resolution_text:
            text_parts.append(resolution_text)
        return self._text_result("\n".join(text_parts))

    async def _select_music_assistant_source(
        self,
        *,
        resolved_player_ids: List[str],
        source: Any,
        resolution_text: str,
    ) -> Dict[str, Any]:
        """Switch players to a source they list, such as a Music Assistant plugin source."""
        requested = source.strip() if isinstance(source, str) else ""
        if not requested:
            return self._text_result(
                "❌ Error: source is required for select_source.", is_error=True
            )

        groups: Dict[str, List[str]] = {}
        missing: List[str] = []
        for player_id in resolved_player_ids:
            state_obj = self.hass.states.get(player_id)
            # Home Assistant silently skips unavailable targets, so never report them switched.
            if state_obj is None or state_obj.state == "unavailable":
                missing.append(player_id)
                continue
            source_list = state_obj.attributes.get("source_list")
            names = [name for name in source_list or [] if isinstance(name, str)]
            match = next((name for name in names if name == requested), None) or next(
                (name for name in names if name.casefold() == requested.casefold()), None
            )
            if match is None:
                missing.append(player_id)
            else:
                groups.setdefault(match, []).append(player_id)
        if missing:
            lines = [f"❌ Error: '{requested}' is not an available source for every target."]
            for player_id in missing:
                state_obj = self.hass.states.get(player_id)
                player_name = self._friendly_names_for_entities([player_id])[0]
                if state_obj is None or state_obj.state == "unavailable":
                    lines.append(f"- {player_name}: unavailable")
                    continue
                names = state_obj.attributes.get("source_list")
                available = ", ".join(
                    str(name) for name in (names or [])[:SOURCE_LIST_MAX_ITEMS]
                )
                lines.append(f"- {player_name}: {available or 'no selectable sources'}")
            return self._text_result("\n".join(lines), is_error=True)

        if not self.hass.services.has_service("media_player", "select_source"):
            return self._text_result(
                "❌ Error: Home Assistant does not expose media_player.select_source.",
                is_error=True,
            )
        # One call per player, so a failure names exactly which players switched.
        # Home Assistant silently skips unavailable targets, so check before and after.
        completed: List[str] = []
        failures: List[str] = []
        for name, player_ids in groups.items():
            for player_id in player_ids:
                player_name = self._friendly_names_for_entities([player_id])[0]
                if self._player_unavailable(player_id):
                    failures.append(f"{player_name}: unavailable")
                    continue
                try:
                    await self._async_call_service(
                        domain="media_player",
                        service="select_source",
                        service_data={"source": name, "entity_id": [player_id]},
                        blocking=True,
                        return_response=False,
                    )
                except Exception as err:
                    _LOGGER.exception("Music Assistant select_source failed")
                    failures.append(f"{player_name}: {err}")
                    continue
                if self._player_unavailable(player_id):
                    failures.append(f"{player_name}: became unavailable, switch not confirmed")
                    continue
                completed.append(player_id)
        if failures:
            text = "❌ Error: Music Assistant select_source failed for " + "; ".join(failures)
            if completed:
                switched = ", ".join(self._friendly_names_for_entities(completed))
                text += f"\nAlready switched: {switched}. Do not repeat those."
            return self._text_result(text, is_error=True)

        target_text = ", ".join(self._friendly_names_for_entities(resolved_player_ids))
        text_parts = [f"✅ Switched {target_text} to source {', '.join(groups)}."]
        if resolution_text:
            text_parts.append(resolution_text)
        return self._text_result("\n".join(text_parts))

    def _player_unavailable(self, player_id: str) -> bool:
        state_obj = self.hass.states.get(player_id)
        return state_obj is None or state_obj.state == "unavailable"

    async def _skip_music_assistant_players(
        self,
        *,
        resolved_player_ids: List[str],
        seconds: int,
        resolution_text: str,
    ) -> Dict[str, Any]:
        """Seek each Music Assistant player relative to its current position."""
        if not self.hass.services.has_service("media_player", "media_seek"):
            return self._text_result("Home Assistant does not expose media_player.media_seek.")

        seek_positions: Dict[str, int] = {}
        for entity_id in resolved_player_ids:
            state_obj = self.hass.states.get(entity_id)
            current_position = self._current_music_assistant_position_seconds(state_obj)
            if current_position is None:
                return self._text_result(
                    f"❌ Error: {entity_id} does not expose a current media_position for skip."
                )
            seek_positions[entity_id] = max(0, int(current_position) + seconds)

        # Each player is sought separately, so refuse before moving any of them.
        if not await self._caller_can_control(list(seek_positions)):
            return self._text_result(
                "❌ Error: the requesting user cannot control every selected Music "
                "Assistant player.",
                is_error=True,
            )

        self._publish_progress(
            "tool_start",
            "Skipping Music Assistant playback",
            tool="control_music_assistant_player",
            action="skip",
            target_count=len(resolved_player_ids),
        )

        try:
            for entity_id, seek_position in seek_positions.items():
                await self._async_call_service(
                    domain="media_player",
                    service="media_seek",
                    service_data={
                        "entity_id": entity_id,
                        "seek_position": seek_position,
                    },
                    blocking=True,
                    return_response=False,
                )
        except Exception as err:
            error_msg = f"Music Assistant skip failed: {err}"
            _LOGGER.exception(error_msg)
            return self._text_result(f"❌ Error: {error_msg}")

        self._publish_progress(
            "tool_complete",
            "Music Assistant skip completed",
            tool="control_music_assistant_player",
            action="skip",
            success=True,
            target_count=len(resolved_player_ids),
        )

        target_text = ", ".join(self._friendly_names_for_entities(resolved_player_ids))
        text_parts = [
            f"✅ Skipped Music Assistant playback by {seconds} second{'s' if seconds != 1 else ''} for {target_text}."
        ]
        if resolution_text:
            text_parts.append(resolution_text)
        return self._text_result("\n".join(text_parts))

    @staticmethod
    def _current_music_assistant_position_seconds(state_obj: Any) -> int | None:
        """Return the current media position, accounting for elapsed play time."""
        if state_obj is None:
            return None

        raw_position = state_obj.attributes.get("media_position")
        if raw_position is None:
            return None
        try:
            position = float(raw_position)
        except (TypeError, ValueError):
            return None

        updated_at = state_obj.attributes.get("media_position_updated_at")
        if (
            state_obj.state == "playing"
            and isinstance(updated_at, datetime)
        ):
            now = datetime.now(updated_at.tzinfo) if updated_at.tzinfo else datetime.now()
            position += max(0, (now - updated_at).total_seconds())

        return max(0, int(position))

    def _friendly_names_for_entities(self, entity_ids: List[str]) -> List[str]:
        """Resolve entity IDs to friendly names."""
        names = []
        for entity_id in entity_ids:
            state = self.hass.states.get(entity_id)
            if state and state.name:
                names.append(state.name)
            else:
                names.append(entity_id)
        return names

    def _serialize_service_response_value(self, value: Any) -> Any:
        """Serialize HA service response data to JSON-safe values."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (datetime, date, time)):
            return value.isoformat()
        if isinstance(value, dict):
            return {
                str(key): self._serialize_service_response_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [self._serialize_service_response_value(item) for item in value]
        if isinstance(value, bytes):
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                return value.hex()
        return str(value)

    @staticmethod
    def _normalize_target_values(value: Any) -> List[str]:
        """Normalize scalar or list selector values to unique strings."""
        if value is None:
            return []

        if isinstance(value, str):
            raw_values = [value]
        elif isinstance(value, (list, tuple, set)):
            raw_values = list(value)
        else:
            raw_values = [value]

        normalized = []
        seen = set()
        for item in raw_values:
            if item is None:
                continue
            item_text = str(item).strip()
            if not item_text or item_text in seen:
                continue
            seen.add(item_text)
            normalized.append(item_text)

        return normalized

    @staticmethod
    def _coerce_int_arg(
        value: Any,
        *,
        default: int,
        minimum: int,
        maximum: int,
    ) -> int:
        """Coerce an integer-like tool argument safely."""
        if value is None:
            parsed = default
        elif isinstance(value, bool):
            parsed = default
        elif isinstance(value, int):
            parsed = value
        elif isinstance(value, float):
            parsed = int(value)
        else:
            try:
                parsed = int(str(value).strip())
            except (TypeError, ValueError):
                parsed = default

        return max(minimum, min(parsed, maximum))
