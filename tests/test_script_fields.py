"""Tests for compact script field summaries."""

from __future__ import annotations

import json

from custom_components.mcp_assist.script_fields import summarize_script_fields


def test_select_keeps_meaningful_labels_and_custom_value() -> None:
    """Labels that differ from values survive; case-only labels are dropped."""
    summary = summarize_script_fields(
        {
            "mode": {
                "selector": {
                    "select": {
                        "options": [
                            {"value": "D", "label": "Daily"},
                            {"value": "hourly", "label": "Hourly"},
                        ],
                        "custom_value": True,
                    }
                }
            }
        }
    )

    assert summary["mode"]["selector"] == {
        "type": "select",
        "options": [{"value": "D", "label": "Daily"}, "hourly"],
        "custom_value": True,
    }


def test_number_zero_bound_and_target_filters_are_kept() -> None:
    """A zero minimum and target entity/device constraints are not dropped."""
    summary = summarize_script_fields(
        {
            "level": {"selector": {"number": {"min": 0, "max": 5, "mode": "slider"}}},
            "where": {
                "selector": {
                    "target": {
                        "entity": [{"domain": "light"}],
                        "device": [{"integration": "hue"}],
                    }
                }
            },
        }
    )

    assert summary["level"]["selector"] == {"type": "number", "min": 0, "max": 5}
    assert summary["where"]["selector"] == {
        "type": "target",
        "entity_filter": [{"domain": "light"}],
        "device_filter": [{"integration": "hue"}],
    }


def test_password_field_values_are_withheld() -> None:
    """Defaults and examples of password fields never reach the model."""
    summary = summarize_script_fields(
        {
            "entry_code": {
                "description": "Code to send",
                "required": True,
                "default": "example-secret",
                "example": "example-secret",
                "selector": {"text": {"type": "password"}},
            }
        }
    )

    assert summary["entry_code"] == {
        "description": "Code to send",
        "required": True,
        "selector": {"type": "text"},
        "secret": True,
    }
    assert "example-secret" not in json.dumps(summary)


def test_nonfinite_defaults_serialize_as_strict_json() -> None:
    """An infinite YAML default must not produce invalid JSON."""
    summary = summarize_script_fields({"limit": {"default": float("inf")}})

    assert json.dumps(summary, allow_nan=False) == '{"limit": {"default": "inf"}}'
