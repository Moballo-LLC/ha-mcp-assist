"""Compact script field metadata for model-facing discovery and validation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, time
from typing import Any, Dict, List, Optional

from homeassistant.core import HomeAssistant

MAX_SELECT_OPTIONS = 50

_SELECTOR_FORMATS = {
    "date": "YYYY-MM-DD",
    "time": "HH:MM:SS",
    "datetime": "YYYY-MM-DD HH:MM:SS",
}
_SELECTOR_CONFIG_KEYS = (
    "min",
    "max",
    "step",
    "unit_of_measurement",
    "multiple",
    "domain",
    "device_class",
    "integration",
)


def get_script_fields(hass: HomeAssistant, entity_id: str) -> Optional[Mapping[str, Any]]:
    """Return the raw ``fields`` mapping for a loaded script entity."""
    component = hass.data.get("script")
    get_entity = getattr(component, "get_entity", None)
    if get_entity is None:
        return None
    script_entity = get_entity(entity_id)
    fields = getattr(script_entity, "fields", None) if script_entity else None
    if not isinstance(fields, Mapping) or not fields:
        return None
    return fields


def script_field_names(fields: Optional[Mapping[str, Any]]) -> List[str]:
    """Return script field names in their configured order."""
    return [str(name) for name in fields] if fields else []


def required_script_field_names(fields: Optional[Mapping[str, Any]]) -> List[str]:
    """Return the names of fields the script marks as required."""
    if not fields:
        return []
    return [
        str(name)
        for name, data in fields.items()
        if isinstance(data, Mapping) and data.get("required") is True
    ]


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _summarize_selector(selector: Any) -> Dict[str, Any]:
    if not isinstance(selector, Mapping) or not selector:
        return {}
    selector_type = str(next(iter(selector)))
    config = selector.get(selector_type)
    summary: Dict[str, Any] = {"type": selector_type}
    if selector_type in _SELECTOR_FORMATS:
        summary["format"] = _SELECTOR_FORMATS[selector_type]
    if not isinstance(config, Mapping):
        return summary

    if selector_type == "select":
        options = []
        for option in config.get("options") or []:
            if isinstance(option, Mapping):
                option = option.get("value")
            if option is not None:
                options.append(_json_safe(option))
        if options:
            summary["options"] = options[:MAX_SELECT_OPTIONS]
            if len(options) > MAX_SELECT_OPTIONS:
                summary["options_truncated"] = True

    for key in _SELECTOR_CONFIG_KEYS:
        value = config.get(key)
        if value not in (None, False, "", [], {}):
            summary[key] = _json_safe(value)

    entity_filter = config.get("filter")
    if selector_type in ("entity", "device", "target") and entity_filter:
        summary["filter"] = _json_safe(entity_filter)
    return summary


def summarize_script_fields(
    fields: Optional[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Summarize script fields as compact, JSON-safe parameter descriptions."""
    summary: Dict[str, Dict[str, Any]] = {}
    for name, data in (fields or {}).items():
        field_summary: Dict[str, Any] = {}
        if isinstance(data, Mapping):
            for key in ("name", "description"):
                if data.get(key):
                    field_summary[key] = str(data[key])
            if data.get("required") is True:
                field_summary["required"] = True
            selector = _summarize_selector(data.get("selector"))
            if selector:
                field_summary["selector"] = selector
            if "default" in data:
                field_summary["default"] = _json_safe(data["default"])
            if data.get("example") not in (None, ""):
                field_summary["example"] = _json_safe(data["example"])
        summary[str(name)] = field_summary
    return summary
