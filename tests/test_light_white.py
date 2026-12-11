"""Tests for per-light white and warm-white resolution."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from homeassistant.components.light import (
    DATA_COMPONENT,
    DATA_PROFILES,
    ColorMode,
    LightEntity,
    Profile,
    Profiles,
)
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component

from custom_components.mcp_assist.light_white import (
    WARM_WHITE_KELVIN,
    plan_white_light_request,
    requested_white_kelvin,
)
from custom_components.mcp_assist.mcp_server import MCPServer
from tests.ha_test_compat import MockConfigEntry

CT_LAMP = "light.ct_lamp"
WHITE_MODE_STRIP = "light.white_mode_strip"
TUYA_STRIP = "light.tuya_strip"
RGB_BULB = "light.rgb_bulb"
RGBWW_BULB = "light.rgbww_bulb"
DIMMER = "light.dimmer"


def _set_lights(hass) -> None:
    hass.states.async_set(CT_LAMP, "off", {"supported_color_modes": ["color_temp"]})
    hass.states.async_set(WHITE_MODE_STRIP, "off", {"supported_color_modes": ["hs", "white"]})
    hass.states.async_set(TUYA_STRIP, "off", {"supported_color_modes": ["xy"]})
    hass.states.async_set(RGB_BULB, "off", {"supported_color_modes": ["rgb"]})
    hass.states.async_set(RGBWW_BULB, "off", {"supported_color_modes": ["rgbww"]})
    hass.states.async_set(DIMMER, "off", {"supported_color_modes": ["brightness"]})


def _register_tuya_strip(
    hass, *, model_id: str = "TS0504B", identifier: str = "zigbee2mqtt_0xtest"
) -> None:
    entry = MockConfigEntry(domain="mqtt")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("mqtt", identifier)},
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
        ({"color_temp_kelvin": "1e999"}, None),
        ({"color_temp_kelvin": True}, None),
        ({"color_name": ["white"]}, None),
        ({"color_name": "white2"}, None),
        ({"brightness_pct": 40}, None),
    ],
)
def test_requested_white_kelvin(data: dict[str, Any], expected: int | None) -> None:
    assert requested_white_kelvin(data) == expected


def _set_strip_profiles(hass):
    profiles = Profiles(hass)
    for kelvin, xy in [(2700, (0.496, 0.383)), (6500, (0.323, 0.329))]:
        name = f"{TUYA_STRIP}.{kelvin}k"
        profiles.data[name] = Profile(name, *xy, None)
    hass.data[DATA_PROFILES] = profiles


@pytest.mark.parametrize("has_preset", [False, True])
async def test_plan_uses_each_lights_real_white(hass, has_preset) -> None:
    _register_tuya_strip(hass)
    if has_preset:
        _set_strip_profiles(hass)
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
        (WHITE_MODE_STRIP,): {"brightness_pct": 80, "white": 255},
        (TUYA_STRIP,): {
            "brightness_pct": 80,
            "xy_color": [0.496, 0.383] if has_preset else [0.323, 0.329],
        },
        (DIMMER,): {"brightness_pct": 80},
    }
    assert plan.approximated == [RGB_BULB]


async def test_plan_uses_exact_daylight_point_and_never_interpolates(hass) -> None:
    _register_tuya_strip(hass)
    _set_strip_profiles(hass)
    _set_lights(hass)

    daylight = plan_white_light_request(hass, TUYA_STRIP, {"color_name": "daylight"})
    assert daylight.groups == [([TUYA_STRIP], {"xy_color": [0.323, 0.329]})]
    assert daylight.approximated == []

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


@pytest.mark.parametrize("has_preset", [False, True])
async def test_perform_action_sends_per_light_white(
    hass, profile_entry_factory, system_entry_factory, has_preset
) -> None:
    """Warm white through perform_action reaches each light's real white."""
    system_entry_factory()
    _register_tuya_strip(hass)
    if has_preset:
        _set_strip_profiles(hass)
    _set_lights(hass)
    hass.states.async_set(
        RGB_BULB, "off", {"supported_color_modes": ["rgb"], "friendly_name": "Patio Bulb"}
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(return_value={"entity_id": [CT_LAMP, TUYA_STRIP, RGB_BULB]})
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
        {
            "entity_id": [TUYA_STRIP],
            "brightness_pct": 100,
            "xy_color": [0.496, 0.383] if has_preset else [0.323, 0.329],
        },
    ]
    text = result["content"][0]["text"]
    assert text.startswith("✅ Successfully executed light.turn_on")
    assert "approximate 2700 K" in text
    assert "Patio Bulb" in text


async def test_perform_action_leaves_other_colors_unchanged(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    system_entry_factory()
    _register_tuya_strip(hass)
    _set_strip_profiles(hass)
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


async def test_plan_limits_kelvin_per_target_and_deduplicates(hass) -> None:
    for entity_id, low, high in [(CT_LAMP, 3000, 5000), (RGBWW_BULB, 2200, 4000)]:
        hass.states.async_set(
            entity_id,
            "on",
            {
                "supported_color_modes": ["color_temp" if entity_id == CT_LAMP else "rgbww"],
                "min_color_temp_kelvin": low,
                "max_color_temp_kelvin": high,
            },
        )
    warm = plan_white_light_request(hass, [CT_LAMP, CT_LAMP, RGBWW_BULB], {"color_name": "white"})
    assert warm.groups == [
        ([CT_LAMP], {"color_temp_kelvin": 3000}),
        ([RGBWW_BULB], {"color_temp_kelvin": 2700}),
    ]
    cool = plan_white_light_request(hass, CT_LAMP, {"color_name": "daylight"})
    assert cool.groups == [([CT_LAMP], {"color_temp_kelvin": 5000})]


@pytest.mark.parametrize(
    "profile_name",
    [None, f"{CT_LAMP}.3500k", f"{TUYA_STRIP}.default", f"{TUYA_STRIP}.2700k"],
)
async def test_no_matching_preset_preserves_released_threshold(hass, profile_name):
    _register_tuya_strip(hass)
    _set_lights(hass)
    if profile_name is not None:
        profiles = Profiles(hass)
        profiles.data[profile_name] = Profile(profile_name, 0.496, 0.383, None)
        hass.data[DATA_PROFILES] = profiles
    for kelvin, expected in [
        (3500, {"xy_color": [0.323, 0.329]}),
        (3501, {"color_temp_kelvin": 3501}),
    ]:
        plan = plan_white_light_request(
            hass, TUYA_STRIP, {"color_temp_kelvin": kelvin, "transition": 2}
        )
        assert plan.groups == [([TUYA_STRIP], {"transition": 2, **expected})]
        assert plan.approximated == ([] if kelvin == 3500 else [TUYA_STRIP])


async def test_tuya_model_on_other_mqtt_device_keeps_kelvin(hass) -> None:
    _register_tuya_strip(hass, identifier="other_test_device")
    _set_lights(hass)
    plan = plan_white_light_request(hass, TUYA_STRIP, {"color_name": "white"})
    assert plan.groups == [([TUYA_STRIP], {"color_temp_kelvin": 2700})]
    assert plan.approximated == [TUYA_STRIP]


@pytest.mark.parametrize(
    ("service", "level", "options", "expected"),
    [
        ("turn_on", None, {}, 255),
        ("toggle", 0, {}, 255),
        ("turn_on", None, {"brightness_pct": 20}, 51),
        ("turn_on", None, {"brightness": 0}, 0),
    ],
)
async def test_off_white_mode_light_uses_ha_service_brightness(
    hass, service, level, options, expected
):
    class WhiteLight(LightEntity):
        _attr_supported_color_modes = {ColorMode.WHITE, ColorMode.HS}
        _attr_color_mode = ColorMode.WHITE
        _attr_name = "Test white light"
        _attr_is_on = False
        _attr_brightness = level
        _attr_should_poll = False

    assert await async_setup_component(hass, "light", {})
    light = WhiteLight()
    light.async_turn_on = AsyncMock()
    light.async_turn_off = AsyncMock()
    await hass.data[DATA_COMPONENT].async_add_entities([light])
    plan = plan_white_light_request(hass, [light.entity_id], {"color_name": "white", **options})
    for entities, data in plan.groups:
        await hass.services.async_call(
            "light", service, {"entity_id": entities, **data}, blocking=True
        )
    if expected:
        light.async_turn_on.assert_awaited_once_with(white=expected)
        light.async_turn_off.assert_not_awaited()
    else:
        light.async_turn_off.assert_awaited_once()
        light.async_turn_on.assert_not_awaited()


async def test_grouped_toggle_reports_completed_calls(
    hass, profile_entry_factory, system_entry_factory
):
    system_entry_factory()
    _set_lights(hass)
    server = MCPServer(hass, 8099, profile_entry_factory())
    targets = [CT_LAMP, WHITE_MODE_STRIP, DIMMER]
    server.resolve_target = AsyncMock(return_value={"entity_id": targets})
    calls = []

    async def toggle(call):
        calls.extend(call.data["entity_id"])
        if WHITE_MODE_STRIP in calls:
            raise ValueError("Light did not respond")

    hass.services.async_register("light", "toggle", toggle)
    result = await server.tool_perform_action(
        {
            "domain": "light",
            "action": "toggle",
            "data": {"color_name": "white"},
        }
    )
    assert result["isError"]
    assert calls == [CT_LAMP, WHITE_MODE_STRIP]
    message = result["content"][0]["text"]
    assert f"Failed group: {WHITE_MODE_STRIP}" in message
    assert f"Earlier calls completed for: {CT_LAMP}" in message

    for invalid in (True, "1e999"):
        result = await server.tool_perform_action(
            {
                "domain": "light",
                "action": "toggle",
                "data": {"color_temp_kelvin": invalid},
            }
        )
        assert result["isError"]
    assert calls == [CT_LAMP, WHITE_MODE_STRIP]
