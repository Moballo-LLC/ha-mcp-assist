"""Trusted native dispatch identity and current Home Assistant access checks."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from uuid import uuid4

from homeassistant.auth.permissions.const import POLICY_CONTROL, POLICY_READ
from homeassistant.components.homeassistant import async_should_expose
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import Context, valid_entity_id
from homeassistant.helpers import entity_registry as er

from .const import (
    CONF_CONTROL_HA, CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS,
    DEFAULT_CONTROL_HA, DEFAULT_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS, DOMAIN,
)

TRUSTED_CALL_CONTEXT_API_VERSION = 1
DEFAULT_TRUSTED_CALL_TIMEOUT = 10
MAX_TRUSTED_CALL_TIMEOUT = 120
REGISTRY_REVISION_META = "mcp-assist/registry-revision"


class ToolAccessDenied(PermissionError):
    """The requested identity or access is not authorized."""
    code = "access_denied"

    def __init__(self):
        super().__init__(self.code)


class ToolAccessUnavailable(Exception):
    """A dependency is temporarily unavailable."""
    code = "dependency_unavailable"

    def __init__(self):
        super().__init__(self.code)


@dataclass(frozen=True)
class TrustedCallContext:
    user_id: str
    profile_entry_id: str
    dispatch_id: str
    ha_context: Context


@dataclass
class _DispatchScope:
    entry: object
    tool_name: str
    context: Context | None
    dispatch_id: str
    active: bool = True
    acquired: bool = False
    registry_revision: str | None = None


ACTIVE_LOADER_TOOL: ContextVar[str | None] = ContextVar("mcp_assist_active_loader_tool", default=None)

ACTIVE_TRUSTED_INSTANCE: ContextVar[object | None] = ContextVar(
    "mcp_assist_trusted_instance", default=None
)

REQUEST_TRUSTED_SCOPE: ContextVar[_DispatchScope | None] = ContextVar(
    "mcp_assist_trusted_scope", default=None
)


def new_dispatch_scope(entry, tool_name, context, *, registry_revision=None):
    return _DispatchScope(entry, tool_name, context, str(uuid4()), registry_revision=registry_revision)


def _active_instance_scope(hass, instance) -> _DispatchScope | None:
    scope = REQUEST_TRUSTED_SCOPE.get()
    if scope is None:
        return None
    if (not scope.active or instance is None or ACTIVE_TRUSTED_INSTANCE.get() is not instance
            or hass.config_entries.async_get_entry(scope.entry.entry_id) is not scope.entry):
        raise ToolAccessDenied()
    if scope.registry_revision is not None:
        server = hass.data.get(DOMAIN, {}).get("shared_mcp_server")
        loader = getattr(server, "tools", None)
        if getattr(loader, "registry_revision", None) != scope.registry_revision:
            raise ToolAccessDenied()
    if scope.context is not None and not isinstance(scope.context, Context):
        raise ToolAccessDenied()
    return scope


def _service_call_context(hass, instance) -> Context | None:
    """Forward native service attribution only inside the owning live dispatch."""
    scope = _active_instance_scope(hass, instance)
    if scope is None:
        return None
    scope.acquired = True
    return scope.context


def _get_trusted_call_context(hass, instance) -> TrustedCallContext:
    """Return native identity only during its opted-in dispatch's lifetime."""
    scope = _active_instance_scope(hass, instance)
    if scope is None or scope.context is None or not scope.context.user_id:
        raise ToolAccessDenied()
    scope.acquired = True
    return TrustedCallContext(
        scope.context.user_id, scope.entry.entry_id, scope.dispatch_id, scope.context
    )


async def async_check_profile_entity_access(
    hass, *, user_id: str, profile_entry_id: str, entity_ids=(),
    permission: str = "control", package_id: str | None = None,
) -> Context:
    """Recheck live profile, user, exposure, and HA permissions."""
    if (not isinstance(user_id, str) or not 0 < len(user_id) <= 128
            or not isinstance(profile_entry_id, str) or not 0 < len(profile_entry_id) <= 128
            or permission not in ("control", "read") or not isinstance(entity_ids, (list, tuple))
            or (package_id is not None and (not isinstance(package_id, str) or not package_id))):
        raise ToolAccessDenied()
    entry = hass.config_entries.async_get_entry(profile_entry_id)
    if entry is None or entry.domain != DOMAIN or entry.disabled_by is not None:
        raise ToolAccessDenied()
    if entry.state is not ConfigEntryState.LOADED:
        raise ToolAccessUnavailable()
    if permission == "control" and not entry.options.get(
        CONF_CONTROL_HA, entry.data.get(CONF_CONTROL_HA, DEFAULT_CONTROL_HA)
    ):
        raise ToolAccessDenied()
    if not entry.options.get(CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS,
                             entry.data.get(CONF_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS,
                                            DEFAULT_PROFILE_ENABLE_EXTERNAL_CUSTOM_TOOLS)):
        raise ToolAccessDenied()
    server = hass.data.get(DOMAIN, {}).get("shared_mcp_server")
    loader = getattr(server, "tools", None)
    enabled = getattr(loader, "external_tools_enabled", None)
    package_enabled = getattr(loader, "is_external_package_enabled", None)
    ready = getattr(loader, "external_tools_ready", None)
    if (not callable(enabled) or not callable(ready)
            or (package_id is not None and not callable(package_enabled))):
        raise ToolAccessUnavailable()
    if enabled() is not True:
        raise ToolAccessDenied()
    if ready() is not True:
        raise ToolAccessUnavailable()
    if package_id is not None:
        package_status = package_enabled(package_id)
        if package_status is None:
            raise ToolAccessUnavailable()
        if package_status is not True:
            raise ToolAccessDenied()
    user = await hass.auth.async_get_user(user_id)
    if user is None or not user.is_active:
        raise ToolAccessDenied()
    policy = POLICY_CONTROL if permission == "control" else POLICY_READ
    registry = er.async_get(hass)
    for entity_id in entity_ids:
        if (not isinstance(entity_id, str) or not 0 < len(entity_id) <= 255
                or not valid_entity_id(entity_id)):
            raise ToolAccessDenied()
        state = hass.states.get(entity_id)
        entity = registry.async_get(entity_id)
        if entity is not None and entity.disabled_by is not None:
            raise ToolAccessDenied()
        if state is None:
            if entity is None:
                raise ToolAccessDenied()
            raise ToolAccessUnavailable()
        if (not async_should_expose(hass, "conversation", entity_id)
                or not user.permissions.check_entity(entity_id, policy)):
            raise ToolAccessDenied()
    return Context(user_id=user_id)
