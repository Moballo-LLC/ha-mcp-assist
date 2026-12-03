"""Lifetime-bound Home Assistant identity for direct in-process bridge calls."""
from contextvars import ContextVar
from dataclasses import dataclass
import inspect
from typing import Any

from homeassistant.components import conversation
from homeassistant.core import Context
from homeassistant.helpers import llm


@dataclass
class HAContextScope:
    """Shared revocation state inherited by child tasks."""
    context: Context
    tool_name: str
    active: bool = True
    device_id: str | None = None
    agent_id: str | None = None
    language: str | None = None


REQUEST_HA_CONTEXT: ContextVar[HAContextScope | None] = ContextVar(
    "mcp_assist_ha_context", default=None
)


def current_ha_scope() -> HAContextScope | None:
    """Return the direct bridge dispatch scope only while it is active."""
    scope = REQUEST_HA_CONTEXT.get()
    return scope if scope is not None and scope.active else None


def current_ha_context() -> Context:
    """Return native identity only while the direct bridge dispatch is active."""
    scope = current_ha_scope()
    return scope.context if scope is not None else Context()


def create_native_llm_context(platform: str) -> llm.LLMContext:
    """Build a native LLM context for the current bridge dispatch.

    Only an in-process conversation dispatch supplies device and agent identity;
    HTTP callers cannot claim a satellite or schedule commands on an agent.
    """
    scope = current_ha_scope()
    kwargs: dict[str, Any] = {
        "platform": platform,
        "context": scope.context if scope is not None else Context(),
        "language": (scope.language if scope is not None else None) or "*",
        "assistant": conversation.DOMAIN,
        "device_id": scope.device_id if scope is not None else None,
    }
    parameters = inspect.signature(llm.LLMContext).parameters
    if "user_prompt" in parameters:
        kwargs["user_prompt"] = ""
    if "agent_id" in parameters and scope is not None:
        # Home Assistant 2026.12+ runs delayed commands on this agent.
        kwargs["agent_id"] = scope.agent_id
    return llm.LLMContext(**kwargs)
