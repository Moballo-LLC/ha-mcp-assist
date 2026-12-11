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
from homeassistant.setup import async_setup_component

from custom_components.mcp_assist.light_white import (
    WARM_WHITE_KELVIN,
    plan_white_light_request,
    requested_white_kelvin,
)
from custom_components.mcp_assist.mcp_server import MCPServer

CT_LAMP = "light.ct_lamp"
WHITE_MODE_STRIP = "light.white_mode_strip"
XY_STRIP = "light.xy_strip"
RGB_BULB = "light.rgb_bulb"
RGBWW_BULB = "light.rgbww_bulb"
DIMMER = "light.dimmer"


def _set_lights(hass) -> None:
    hass.states.async_set(CT_LAMP, "off", {"supported_color_modes": ["color_temp"]})
    hass.states.async_set(WHITE_MODE_STRIP, "off", {"supported_color_modes": ["hs", "white"]})
    hass.states.async_set(XY_STRIP, "off", {"supported_color_modes": ["xy"]})
    hass.states.async_set(RGB_BULB, "off", {"supported_color_modes": ["rgb"]})
    hass.states.async_set(RGBWW_BULB, "off", {"supported_color_modes": ["rgbww"]})
    hass.states.async_set(DIMMER, "off", {"supported_color_modes": ["brightness"]})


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
        name = f"{XY_STRIP}.{kelvin}k"
        profiles.data[name] = Profile(name, *xy, None)
    hass.data[DATA_PROFILES] = profiles


@pytest.mark.parametrize("has_preset", [False, True])
async def test_plan_uses_each_lights_real_white(hass, has_preset) -> None:
    if has_preset:
        _set_strip_profiles(hass)
    _set_lights(hass)

    plan = plan_white_light_request(
        hass,
        [CT_LAMP, WHITE_MODE_STRIP, XY_STRIP, RGB_BULB, RGBWW_BULB, DIMMER],
        {"color_name": "warm white", "brightness_pct": 80},
    )

    assert plan is not None
    assert plan.kelvin == 2700
    groups = {tuple(entities): data for entities, data in plan.groups}
    kelvin_group = (
        (CT_LAMP, RGB_BULB, RGBWW_BULB) if has_preset else (CT_LAMP, XY_STRIP, RGB_BULB, RGBWW_BULB)
    )
    expected = {
        kelvin_group: {"brightness_pct": 80, "color_temp_kelvin": 2700},
        (WHITE_MODE_STRIP,): {"brightness_pct": 80, "white": 255},
        (DIMMER,): {"brightness_pct": 80},
    }
    if has_preset:
        expected[(XY_STRIP,)] = {"brightness_pct": 80, "xy_color": [0.496, 0.383]}
    assert groups == expected
    assert plan.approximated == ([RGB_BULB] if has_preset else [XY_STRIP, RGB_BULB])


async def test_plan_uses_exact_daylight_point_and_never_interpolates(hass) -> None:
    _set_strip_profiles(hass)
    _set_lights(hass)

    daylight = plan_white_light_request(hass, XY_STRIP, {"color_name": "daylight"})
    assert daylight.groups == [([XY_STRIP], {"xy_color": [0.323, 0.329]})]
    assert daylight.approximated == []

    plan = plan_white_light_request(hass, [XY_STRIP], {"color_temp_kelvin": 5000})

    assert plan is not None
    assert plan.groups == [([XY_STRIP], {"color_temp_kelvin": 5000})]
    assert plan.approximated == [XY_STRIP]


async def test_plan_ignores_non_white_requests(hass) -> None:
    _set_lights(hass)

    plan = plan_white_light_request(hass, [XY_STRIP], {"color_temp_kelvin": 2700})
    assert plan is not None
    assert plan.groups == [([XY_STRIP], {"color_temp_kelvin": 2700})]
    assert plan_white_light_request(hass, [XY_STRIP], {"rgb_color": [1, 2, 3]}) is None


@pytest.mark.parametrize("has_preset", [False, True])
async def test_perform_action_sends_per_light_white(
    hass, profile_entry_factory, system_entry_factory, has_preset
) -> None:
    """Warm white through perform_action reaches each light's real white."""
    system_entry_factory()
    if has_preset:
        _set_strip_profiles(hass)
    _set_lights(hass)
    hass.states.async_set(
        RGB_BULB, "off", {"supported_color_modes": ["rgb"], "friendly_name": "Patio Bulb"}
    )
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(return_value={"entity_id": [CT_LAMP, XY_STRIP, RGB_BULB]})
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

    if has_preset:
        assert calls == [
            {"entity_id": [CT_LAMP, RGB_BULB], "brightness_pct": 100, "color_temp_kelvin": 2700},
            {"entity_id": [XY_STRIP], "brightness_pct": 100, "xy_color": [0.496, 0.383]},
        ]
    else:
        assert calls == [
            {
                "entity_id": [CT_LAMP, XY_STRIP, RGB_BULB],
                "brightness_pct": 100,
                "color_temp_kelvin": 2700,
            }
        ]
    text = result["content"][0]["text"]
    assert text.startswith("✅ Successfully executed light.turn_on")
    assert "approximate 2700 K" in text
    assert "Patio Bulb" in text


async def test_perform_action_leaves_other_colors_unchanged(
    hass, profile_entry_factory, system_entry_factory
) -> None:
    system_entry_factory()
    _set_strip_profiles(hass)
    _set_lights(hass)
    server = MCPServer(hass, 8099, profile_entry_factory())
    server.resolve_target = AsyncMock(return_value={"entity_id": [XY_STRIP]})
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

    assert calls == [{"entity_id": [XY_STRIP], "rgb_color": [255, 0, 0]}]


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
    [None, f"{CT_LAMP}.2700k", f"{XY_STRIP}.default", f"{XY_STRIP}.3000k"],
)
async def test_only_an_exact_entity_and_kelvin_preset_applies(hass, profile_name):
    """Unrelated profiles never change a light's standard Kelvin approximation."""
    _set_lights(hass)
    if profile_name is not None:
        profiles = Profiles(hass)
        profiles.data[profile_name] = Profile(profile_name, 0.496, 0.383, None)
        hass.data[DATA_PROFILES] = profiles
    plan = plan_white_light_request(hass, XY_STRIP, {"color_temp_kelvin": 2700, "transition": 2})
    assert plan.groups == [([XY_STRIP], {"transition": 2, "color_temp_kelvin": 2700})]
    assert plan.approximated == [XY_STRIP]


async def test_presets_apply_only_to_xy_lights(hass):
    _set_lights(hass)
    profiles = Profiles(hass)
    name = f"{RGB_BULB}.2700k"
    profiles.data[name] = Profile(name, 0.496, 0.383, None)
    hass.data[DATA_PROFILES] = profiles
    plan = plan_white_light_request(hass, RGB_BULB, {"color_name": "warm white"})
    assert plan.groups == [([RGB_BULB], {"color_temp_kelvin": 2700})]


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
