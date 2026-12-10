"""Tests for per-light white and warm-white resolution."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.mcp_assist.light_white import (
    WARM_WHITE_KELVIN,
    plan_white_light_request,
    requested_white_kelvin,
)
from custom_components.mcp_assist.mcp_server import MCPServer

CT_LAMP = "light.ct_lamp"
WHITE_MODE_STRIP = "light.white_mode_strip"
TUYA_STRIP = "light.tuya_strip"
RGB_BULB = "light.rgb_bulb"
RGBWW_BULB = "light.rgbww_bulb"
DIMMER = "light.dimmer"


def _set_lights(hass) -> None:
    hass.states.async_set(CT_LAMP, "off", {"supported_color_modes": ["color_temp"]})
    hass.states.async_set(
        WHITE_MODE_STRIP, "off", {"supported_color_modes": ["hs", "white"]}
    )
    hass.states.async_set(TUYA_STRIP, "off", {"supported_color_modes": ["xy"]})
    hass.states.async_set(RGB_BULB, "off", {"supported_color_modes": ["rgb"]})
    hass.states.async_set(RGBWW_BULB, "off", {"supported_color_modes": ["rgbww"]})
    hass.states.async_set(DIMMER, "off", {"supported_color_modes": ["brightness"]})


def _register_tuya_strip(hass, *, model_id: str = "TS0504B") -> None:
    entry = MockConfigEntry(domain="mqtt")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("mqtt", "zigbee2mqtt_0xtest")},
        manufacturer="Tuya",
        model="Zigbee RGBW light",
        model_id=model_id,
    )
    er.async_get(hass).async_get_or_create(
        "light",
        "mqtt",
        "0xtest_light",
        suggested_object_id="tuya_strip",
        device_id=device.id,
        config_entry=entry,
    )


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"color_temp_kelvin": 2700}, 2700),
        ({"color_temp_kelvin": "3000.4", "brightness_pct": 50}, 3000),
        ({"color_name": "Warm White"}, WARM_WHITE_KELVIN),
        ({"color_name": "white"}, WARM_WHITE_KELVIN),
        ({"color_name": "soft-white"}, WARM_WHITE_KELVIN),
        ({"color_name": "cool white"}, 4000),
        ({"color_name": "daylight"}, 6500),
        ({"color_name": "red"}, None),
        ({"rgb_color": [255, 0, 0]}, None),
        ({"color_temp_kelvin": 2700, "rgb_color": [255, 0, 0]}, None),
        ({"color_temp_kelvin": "warm"}, None),
        ({"brightness_pct": 40}, None),
    ],
)
def test_requested_white_kelvin(data: dict[str, Any], expected: int | None) -> None:
    assert requested_white_kelvin(data) == expected


async def test_plan_uses_each_lights_real_white(hass) -> None:
    _register_tuya_strip(hass)
    _set_lights(hass)

    plan = plan_white_light_request(
        hass,
        [CT_LAMP, WHITE_MODE_STRIP, TUYA_STRIP, RGB_BULB, RGBWW_BULB, DIMMER],
        {"color_name": "warm white", "brightness_pct": 80},
    )

    assert plan is not None
    assert plan.kelvin == 2700
    groups = {tuple(entities): data for entities, data in plan.groups}
    assert groups == {
        (CT_LAMP, RGB_BULB, RGBWW_BULB): {"brightness_pct": 80, "color_temp_kelvin": 2700},
        (WHITE_MODE_STRIP,): {"brightness_pct": 80, "white": True},
        (TUYA_STRIP,): {"brightness_pct": 80, "xy_color": [0.323, 0.329]},
        (DIMMER,): {"brightness_pct": 80},
    }
    assert plan.approximated == [RGB_BULB]


async def test_plan_keeps_cool_white_off_a_warm_only_white_channel(hass) -> None:
    _register_tuya_strip(hass)
    _set_lights(hass)

    plan = plan_white_light_request(hass, [TUYA_STRIP], {"color_temp_kelvin": 5000})

    assert plan is not None
    assert plan.groups == [([TUYA_STRIP], {"color_temp_kelvin": 5000})]
    assert plan.approximated == [TUYA_STRIP]


async def test_plan_ignores_other_tuya_models_and_non_white_requests(hass) -> None:
    _register_tuya_strip(hass, model_id="TS0505B")
    _set_lights(hass)

    plan = plan_white_light_request(hass, [TUYA_STRIP], {"color_temp_kelvin": 2700})
    assert plan is not None
    assert plan.groups == [([TUYA_STRIP], {"color_temp_kelvin": 2700})]
    assert plan_white_light_request(hass, [TUYA_STRIP], {"rgb_color": [1, 2, 3]}) is None


async def test_perform_action_sends_per_light_white(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    """Warm white through perform_action reaches each light's real white."""
    system_entry_factory()
    _register_tuya_strip(hass)
    _set_lights(hass)
    hass.states.async_set(
        RGB_BULB, "off", {"supported_color_modes": ["rgb"], "friendly_name": "Patio Bulb"}
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(
        return_value={"entity_id": [CT_LAMP, TUYA_STRIP, RGB_BULB]}
    )
    calls: list[dict[str, Any]] = []

    async def turn_on_service(call) -> None:
        calls.append(dict(call.data))

    hass.services.async_register("light", "turn_on", turn_on_service)

    result = await server.tool_perform_action(
        {
            "domain": "light",
            "action": "turn_on",
            "target": {},
            "data": {"color_name": "warm white", "brightness_pct": 100},
        }
    )

    assert calls == [
        {"entity_id": [CT_LAMP, RGB_BULB], "brightness_pct": 100, "color_temp_kelvin": 2700},
        {"entity_id": [TUYA_STRIP], "brightness_pct": 100, "xy_color": [0.323, 0.329]},
    ]
    text = result["content"][0]["text"]
    assert text.startswith("✅ Successfully executed light.turn_on")
    assert "Patio Bulb has no white LEDs" in text
    assert "2700 K white is approximated" in text


async def test_perform_action_leaves_other_colors_unchanged(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    system_entry_factory()
    _register_tuya_strip(hass)
    _set_lights(hass)
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(return_value={"entity_id": [TUYA_STRIP]})
    calls: list[dict[str, Any]] = []

    async def turn_on_service(call) -> None:
        calls.append(dict(call.data))

    hass.services.async_register("light", "turn_on", turn_on_service)

    await server.tool_perform_action(
        {
            "domain": "light",
            "action": "turn_on",
            "target": {},
            "data": {"rgb_color": [255, 0, 0]},
        }
    )

    assert calls == [{"entity_id": [TUYA_STRIP], "rgb_color": [255, 0, 0]}]
