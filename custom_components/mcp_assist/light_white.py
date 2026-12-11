"""Resolve white and warm-white light requests to each light's real white.

Home Assistant converts ``color_temp_kelvin`` into an RGB mix for lights that
only expose color modes. On RGBW strips whose integration hides the white LEDs
behind a color mode, that mix looks dim and tinted instead of white. This
module turns a white request into the data each light needs:

* a light with ``color_temp`` mode receives the requested Kelvin;
* a light with Home Assistant's ``white`` mode uses that dedicated channel;
* an XY light with a matching local white preset receives its exact coordinates;
* other color lights keep Home Assistant's Kelvin approximation;
* brightness and on/off lights simply turn on, since white is their only color.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

from homeassistant.components import light
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er

WARM_WHITE_KELVIN = 2700
NEUTRAL_WHITE_KELVIN = 4000
DAYLIGHT_WHITE_KELVIN = 6500

# Plain "white" means the household white people expect from a lamp: warm.
WHITE_COLOR_NAME_KELVIN: dict[str, int] = {
    "white": WARM_WHITE_KELVIN,
    "warmwhite": WARM_WHITE_KELVIN,
    "softwhite": WARM_WHITE_KELVIN,
    "candlelight": 2200,
    "neutralwhite": NEUTRAL_WHITE_KELVIN,
    "naturalwhite": NEUTRAL_WHITE_KELVIN,
    "coolwhite": NEUTRAL_WHITE_KELVIN,
    "brightwhite": 5000,
    "daylight": DAYLIGHT_WHITE_KELVIN,
    "daylightwhite": DAYLIGHT_WHITE_KELVIN,
}

_COLOR_KEYS = frozenset(
    {
        "rgb_color",
        "rgbw_color",
        "rgbww_color",
        "color_name",
        "hs_color",
        "xy_color",
        "color_temp_kelvin",
        "white",
    }
)
_COLOR_MODES = frozenset({"hs", "xy", "rgb", "rgbw", "rgbww"})


@dataclass(frozen=True)
class XYWhiteChannelDevice:
    """A device whose white LEDs turn on only for one exact xy color."""

    xy_color: tuple[float, float]
    max_kelvin: int


# Zigbee2MQTT's TS0504B converter switches to the white LEDs (tuyaRgbMode
# enable=0) only for Home Assistant's white-picker xy. Keep the established warm-request
# mapping unless this installation supplies a matching per-light preset.
XY_WHITE_CHANNEL_DEVICES: dict[tuple[str, str], XYWhiteChannelDevice] = {
    ("tuya", "ts0504b"): XYWhiteChannelDevice(xy_color=(0.323, 0.329), max_kelvin=3500),
}


@dataclass
class WhiteLightPlan:
    """Grouped service calls for a white request."""

    kelvin: int
    groups: list[tuple[list[str], dict[str, Any]]] = field(default_factory=list)
    approximated: list[str] = field(default_factory=list)


def _normalize_name(value: Any) -> str:
    return re.sub(r"[\s_-]+", "", value.lower()) if isinstance(value, str) else ""


def requested_white_kelvin(data: dict[str, Any]) -> int | None:
    """Return the Kelvin of a white-only request, or None for other requests."""
    color_keys = _COLOR_KEYS.intersection(data)
    if color_keys == {"color_temp_kelvin"}:
        if isinstance(data["color_temp_kelvin"], bool):
            return None
        try:
            kelvin = round(float(data["color_temp_kelvin"]))
        except (TypeError, ValueError, OverflowError):
            return None
        return kelvin if kelvin > 0 else None
    if color_keys == {"color_name"}:
        return WHITE_COLOR_NAME_KELVIN.get(_normalize_name(data["color_name"]))
    return None


def _xy_white_channel_device(hass: HomeAssistant, entity_id: str) -> XYWhiteChannelDevice | None:
    entry = er.async_get(hass).async_get(entity_id)
    if entry is None or entry.platform != "mqtt" or not entry.device_id:
        return None
    device = dr.async_get(hass).async_get(entry.device_id)
    if device is None or not any(
        domain == "mqtt" and identifier.startswith("zigbee2mqtt_")
        for domain, identifier in device.identifiers
    ):
        return None
    manufacturer = _normalize_name(device.manufacturer)
    for model in (getattr(device, "model_id", None), device.model):
        match = XY_WHITE_CHANNEL_DEVICES.get((manufacturer, str(model or "").lower()))
        if match is not None:
            return match
    return None


def _white_preset_xy(hass: HomeAssistant, entity_id: str, kelvin: int) -> list[float] | None:
    """Read the original XY point from the loaded HA profile, avoiding HS round trips."""
    profiles = hass.data.get(getattr(light, "DATA_PROFILES", "light_profiles"))
    presets = getattr(profiles, "data", None)
    if not isinstance(presets, dict):
        return None
    profile = presets.get(f"{entity_id}.{kelvin}k")
    x = getattr(profile, "color_x", None)
    y = getattr(profile, "color_y", None)
    return [x, y] if x is not None and y is not None else None


def _white_data_for_light(
    hass: HomeAssistant, entity_id: str, kelvin: int
) -> tuple[dict[str, Any], bool]:
    """Return per-light color data and whether it is an RGB approximation."""
    state = hass.states.get(entity_id)
    attrs = state.attributes if state else {}
    modes = attrs.get("supported_color_modes") or ()
    if "xy" in modes and (xy := _white_preset_xy(hass, entity_id, kelvin)) is not None:
        return {"xy_color": xy}, False
    if not modes:
        return {"color_temp_kelvin": kelvin}, False
    if "color_temp" in modes or ("rgbww" in modes and "white" not in modes):
        minimum, maximum = attrs.get("min_color_temp_kelvin"), attrs.get("max_color_temp_kelvin")
        if isinstance(minimum, int) and isinstance(maximum, int) and 0 < minimum <= maximum:
            kelvin = max(minimum, min(kelvin, maximum))
        return {"color_temp_kelvin": kelvin}, False
    if "white" in modes:
        # HA resolves True to the light's brightness, which may be zero or
        # missing when off. Explicit brightness and profiles still take precedence.
        return {"white": True if attrs.get("brightness") else 255}, False
    if "xy" in modes:
        device = _xy_white_channel_device(hass, entity_id)
        if device is not None and kelvin <= device.max_kelvin:
            return {"xy_color": list(device.xy_color)}, False
    if _COLOR_MODES.intersection(modes):
        return {"color_temp_kelvin": kelvin}, True
    return {}, False


def plan_white_light_request(
    hass: HomeAssistant, entity_ids: Iterable[str], data: dict[str, Any]
) -> WhiteLightPlan | None:
    """Plan per-light calls for a white request; None when data is not one."""
    kelvin = requested_white_kelvin(data)
    if kelvin is None:
        return None
    base = {
        key: value for key, value in data.items() if key not in ("color_temp_kelvin", "color_name")
    }
    plan = WhiteLightPlan(kelvin=kelvin)
    grouped: dict[tuple, tuple[list[str], dict[str, Any]]] = {}
    targets = (entity_ids,) if isinstance(entity_ids, str) else entity_ids
    for entity_id in dict.fromkeys(targets):
        color_data, approximated = _white_data_for_light(hass, entity_id, kelvin)
        if approximated:
            plan.approximated.append(entity_id)
        key = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in color_data.items())
        if key not in grouped:
            grouped[key] = ([], {**base, **color_data})
        grouped[key][0].append(entity_id)
    plan.groups = list(grouped.values())
    return plan
