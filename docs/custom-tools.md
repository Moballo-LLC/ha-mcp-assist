# External Custom Tools for MCP Assist

Part of the [MCP Assist documentation](README.md).

MCP Assist can load additional MCP tool packages from your Home Assistant config directory.

This is intended for advanced users who want to:

- expose integration-specific read helpers
- add custom component behavior
- bundle installation-specific helper logic
- extend MCP Assist without forking the integration

It also keeps user extensions out of the HACS-managed integration directory, which is the recommended upgrade-safe pattern for Home Assistant customizations.

## What Belongs Where

For most users, the right place to add new behavior is an external custom tool package under `<home-assistant-config>/mcp-assist-tools`.

External custom tools are the recommended place for capabilities that are installation-specific, such as:

- local custom components, recorder/audit tables, or local scripts
- relationship aliases, vehicle nicknames, room aliases, or local naming conventions
- city-specific schedules, site-specific camera zones, or custom dashboards

If a capability only works because it knows details about one installation or one set of custom entities, it should stay in `<home-assistant-config>/mcp-assist-tools` instead of requiring changes to MCP Assist itself.

If you are contributing directly to the MCP Assist project, core changes should usually be reserved for capabilities that are broadly reusable across many Home Assistant installations, such as:

- generic web, math, calendar, weather, media, or image-analysis helpers
- tools that operate on standard Home Assistant entities or services without assuming one specific layout
- features that should be trusted and available as part of MCP Assist itself

Built-in MCP Assist custom tools use the same package shape as external custom
tools. Their manifests, prompt hints, entrypoint class, and package-local Python
helpers live under
`custom_components/mcp_assist/tools/packages/<tool_id>/`. The
`custom_components/mcp_assist/tools/` root is reserved for loader,
catalog, schema, and runtime infrastructure shared by built-in and external
packages.

## Safety Model

External custom tools are intentionally **safe by default**:

- Disabled by default in the shared MCP server settings
- Loaded only from `<home-assistant-config>/mcp-assist-tools`
- Skipped when invalid instead of crashing the MCP server
- Cannot override built-in MCP Assist tool names
- Must use namespaced tool names
- Cannot load from symlinked package directories
- Cannot reference entrypoint modules or prompt files outside the package directory
- Treated as potentially destructive unless each tool declares MCP effect metadata

Important: once enabled, these packages run as Python code inside Home Assistant. Only install or write packages you trust.

## How to Enable

1. Create one or more tool packages under `<home-assistant-config>/mcp-assist-tools`
2. In MCP Assist shared MCP server settings, enable **Custom Tools**
3. Reload the integration or restart Home Assistant

When enabled, MCP Assist will:

- discover valid packages at startup
- expose their MCP tools alongside built-in tools
- append short tool-specific prompt guidance when provided
- validate external-tool arguments against `inputSchema` before dispatch
- merge optional shared/profile settings when a package declares a settings schema

## Directory Layout

Each tool package lives in its own folder:

```text
<home-assistant-config>/
  mcp-assist-tools/
    __shared__/
      helpers.py
    my_tool/
      mcp_tool.json
      tool.py
      prompt.md
```

Rules:

- The package folder name must match the manifest `id`
- Hidden folders and `__*` folders are ignored
- Symlinked package folders are rejected
- `__shared__/` is reserved for helper modules that multiple packages can import

## Manifest Format

Each package must contain an `mcp_tool.json`.

This namespaced filename avoids collisions with Home Assistant validation tools and generic manifest conventions.

Current schema:

```json
{
  "schema_version": 1,
  "id": "my_tool",
  "name": "My Tool",
  "description": "Short description of what this package adds.",
  "version": "1.0.0",
  "entrypoint": "tool:MyTool",
  "capabilities": [
    "Optional short capability summary for diagnostics"
  ],
  "prompt_append_file": "prompt.md"
}
```

### Manifest Fields

- `schema_version`
  - Required
  - Must currently be `1`
- `id`
  - Required
  - Lowercase letters, numbers, and underscores only
  - Must match the package folder name
- `name`
  - Required
  - Human-readable package name
- `description`
  - Required
  - Human-readable package description
- `version`
  - Required
  - Free-form version string
- `entrypoint`
  - Required
  - Must be in `module:ClassName` format
- `capabilities`
  - Optional
  - List of short strings describing what the package can do
  - Reported in validation and diagnostics output. They are not added to the
    model prompt; use `prompt_append_file` or `get_prompt_instructions()` for
    model guidance
- `prompt_append_file`
  - Optional
  - Relative file path inside the package
  - Used to append compact technical guidance for the model
- `replaces_assist_tools`
  - Optional
  - List of native Assist tool names, such as `["schedule_command"]`
  - A name matches the exact tool name or the part after the last `__`, so
    `schedule_command` also matches `intent__schedule_command`
  - While the package is loaded, profiles that can use custom tools get the
    replacement: the Assist Bridge hides those tools from
    `list_assist_tools`, refuses them in `call_assist_tool` and
    `get_assist_context_snapshot`, and notes the replacement in
    `get_assist_prompt`. Replacing `schedule_command` also refuses timers
    that pass `conversation_command`. Use it when your package does the same
    job differently, such as a durable scheduler in place of Home Assistant's
    in-memory delayed commands
  - It steers models; it is not an access control. If the package fails to
    load, the native tools come back
  - Older MCP Assist versions ignore this field

## Python API

Custom tools should import the stable MCP Assist tool API:

```python
from custom_components.mcp_assist.custom_tool_api import MCPAssistExternalTool
```

The entrypoint class must subclass `MCPAssistExternalTool`.

### Required methods

- `get_tool_definitions(self) -> list[dict[str, Any]]`
- `handle_call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]`

### Optional hooks

- `initialize(self) -> None`
- `async_shutdown(self) -> None`
- `get_prompt_instructions(self) -> str`
- `get_settings_schema(self) -> dict[str, Any]`

### Shared helpers

If you want several narrow packages to share code, use the first-class helper loader:

```python
from custom_components.mcp_assist.custom_tool_api import (
    MCPAssistExternalTool,
    load_external_shared_module,
)

shared = load_external_shared_module(__file__, "helpers")
```

MCP Assist loads these helpers from:

- `<home-assistant-config>/mcp-assist-tools/__shared__/`

This avoids ad-hoc `sys.path` shims and keeps package imports collision-safe.
Each package is imported under its own module namespace, so relative imports and
imports of sibling packages are not supported. Put shared code in `__shared__/`
and load it with `load_external_shared_module`.

### Package settings

External packages can declare an optional settings schema:

```python
def get_settings_schema(self) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "default_camera": {"type": "string"},
            "zones": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
        },
    }
```

When present, MCP Assist will load and validate settings from:

- Shared: `<home-assistant-config>/mcp-assist-tool-settings/<tool_id>.json`
- Per-profile override: `<home-assistant-config>/mcp-assist-tool-settings/profiles/<profile_entry_id>/<tool_id>.json`

Shared settings files are read when packages load, so run
`mcp_assist.reload_external_custom_tools` after editing one. Per-profile files
are read on each call. A call context's `profile_entry_id` selects a per-profile
file only when it matches an existing MCP Assist profile. Other values are
ignored.

During a tool call, packages can read:

- `self.get_settings()`
- `self.get_shared_settings()`
- `self.get_profile_settings()`
- `self.get_call_context()`

### Result, entity, time, and recorder helpers

`MCPAssistExternalTool` includes helpers for common package code:

```python
return self.ok(
    "Garage door is closed.",
    structured_content={"entity_id": "cover.garage_door", "state": "closed"},
)
```

For expected failures, return a normal MCP tool error:

```python
return self.error("Garage door status is not available right now.")
```

The module also exports standalone helpers for shared modules:

```python
from custom_components.mcp_assist.custom_tool_api import (
    async_recorder_query,
    async_run_recorder_job,
    entity_snapshot,
    exposed_entity_ids,
    format_entity_state,
    format_datetime,
    format_relative_time,
    format_state,
    is_entity_exposed,
    mcp_error_result,
    mcp_image_result,
    mcp_json_result,
    mcp_text_result,
)
```

Useful helpers include:

- `mcp_text_result(...)`, `mcp_error_result(...)`, `mcp_json_result(...)`, and
  `mcp_image_result(image_bytes, mime_type)`
- `self.ok(...)` and `self.error(...)`
- `entity_snapshot(hass, entity_id, exposed_only=False)`
- `format_entity_state(hass, entity_id, exposed_only=False)` and `format_state(state)`
- `is_entity_exposed(hass, entity_id)`: Home Assistant's own Assist exposure
  check, including domain and device-class defaults
- `exposed_entity_ids(hass, domain=None)`: exposed entity IDs, optionally for
  one domain or a list of domains. Filtering by domain uses Home Assistant's
  state index instead of copying every state.
- `format_datetime(...)` and `format_relative_time(...)`
- `plan_white_light_request(hass, entity_ids, data)`: per-light service data
  for a white or warm-white request (`WARM_WHITE_KELVIN` is 2700), or `None`
  when `data` is not a white request. Pass one entity ID or an iterable of
  IDs. Each ID appears once in the returned groups. See the `perform_action`
  notes in the tool reference.
- `async_recorder_query(hass, sql, parameters, limit=...)`
- `self.async_recorder_query(sql, parameters, limit=...)`

Recorder helpers run through Home Assistant's recorder executor and only accept
read-only `SELECT` or `WITH` SQL. They are intended for installation-specific
history/audit tables that do not belong in MCP Assist core.

For standard entity statistics, reuse `get_entity_statistics` via
`self.call_mcp_tool(...)` instead of querying Recorder tables directly. Its
`structuredContent` includes bounded recent or calendar summaries, per-metric
coverage, optional `compare_previous` results, and optional source-reported
`recorder_coverage` annotations. Custom providers can attach that attribute to
their entity using the schema in [the tool reference](tool-reference.md).
Annotations describe provider knowledge and estimates; they are not independent
verification of Recorder data. Keep source-specific database layouts, imports,
and provenance generation in the provider rather than MCP Assist core.

### Reusing core MCP tools

External packages can call built-in MCP Assist tools instead of reimplementing
shared behavior:

```python
result = await self.call_mcp_tool(
    "analyze_image",
    {
        "camera_entity_id": "camera.driveway",
        "question": "What is in the driveway right now?",
    },
)
```

For image helpers, prefer the convenience wrappers:

```python
result = await self.analyze_image(
    camera_entity_id="camera.driveway",
    question="What is in the driveway right now?",
)
```

Shared helper modules can do the same with the module-level helpers:

```python
from custom_components.mcp_assist.custom_tool_api import (
    call_mcp_tool,
    get_external_tool_call_context,
)

result = await call_mcp_tool(
    hass,
    "analyze_image",
    {"camera_entity_id": "camera.driveway"},
    context=get_external_tool_call_context(),
)
```

This keeps package prompts smaller, preserves active-profile model selection,
and lets external suites compose generic MCP Assist capabilities such as image
analysis without duplicating provider logic.

### Exposure and trust

Package code runs inside Home Assistant with full access, the same as any custom
integration. MCP Assist does not sandbox it. Where a check applies:

- Built-in tools reached through `call_mcp_tool` (`get_image`, `analyze_image`,
  `perform_action`, `call_service_with_response`, and others) apply the same
  Assist exposure checks as when the model calls them. For example,
  `get_image` refuses a camera or image entity that is not exposed.
- Direct `hass.states` reads and `hass.services` calls are not exposure
  checked. When a tool acts on entity IDs that come from the model, check them
  with `is_entity_exposed` or use `exposed_only=True`. Fixed entities that the
  package author chose deliberately can be read directly.

## Tool Definition Rules

Each tool definition must:

- be an MCP tool definition object
- include `name`
- include `description`
- include `inputSchema` (if omitted, it defaults to an object with no properties)
- declare `annotations.readOnlyHint` when it is safe for read-only profiles

An optional `llmDescription` (or `llm_description`) replaces `description` in the
model-facing tool list. Keep it short; `description` stays available for
diagnostics.

Tool names must:

- contain only letters, numbers, `_`, or `-`
- be namespaced with the manifest id
- start with `<id>_`

Example:

- valid: `my_tool_status`
- invalid: `status`
- invalid: `discover_entities`

MCP Assist rejects tool-name collisions with built-in tools or other external packages.

### Effect Metadata

The **Control Home Assistant** profile setting is enforced from MCP tool effect
annotations. Mark tools that only read data with the standard MCP
`readOnlyHint`. Tools without effect hints are treated as potentially destructive,
hidden from read-only profiles, and rejected if called directly.

```python
{
    "name": "my_tool_status",
    "description": "Return package status without changing it.",
    "inputSchema": {"type": "object", "properties": {}},
    "annotations": {
        "readOnlyHint": True,
        "destructiveHint": False,
    },
}
```

For a tool that writes state, use `readOnlyHint: False`. Also set
`destructiveHint: True` when the tool can perform safety-sensitive or destructive
operations. Both write and destructive tools require **Control Home Assistant**
to be enabled for the profile.

Set `destructiveHint: False` explicitly for a write tool that is known to be
non-destructive. Omitting the hint keeps the conservative destructive default.

## Routing Metadata

To keep the initial prompt small, external tools can add lightweight routing hints directly on the tool definition instead of inflating prompt appendices:

```python
{
    "name": "my_tool_status",
    "description": "Return package status.",
    "inputSchema": {"type": "object", "properties": {}},
    "keywords": ["status", "health", "custom"],
    "negative_keywords": ["camera", "recognition"],
    "example_queries": ["What's the custom system status?"],
    "preferred_when": "Use when the user asks about this package's state.",
    "avoid_when": "The request needs camera recognition.",
    "returns": "A short status summary.",
}
```

You can also place the same fields under a nested `routing` object. MCP Assist normalizes these hints into `routingHints` and uses them when converting MCP tools into compact LLM tool descriptions.

Use `negative_keywords` or `avoid_when` to keep nearby but unsupported intents
from selecting a tool. A compact `preferred_when` sentence can also include a
negative clause, such as `Indoor presence, but not outside recognition`.

## Prompt Guidance

External tools can teach the model how to use them in two ways:

1. Static text file via `prompt_append_file`
2. Dynamic text from `get_prompt_instructions()`

These appendices should be:

- short
- procedural
- tool-usage focused

They should not:

- restate the entire system prompt
- include long examples unless absolutely necessary
- dump large environment-specific data

Prefer routing metadata over longer prompt text when a hint can be expressed structurally.

MCP Assist automatically truncates overly long external prompt additions to keep context usage small.

## Return Format

`handle_call()` should return standard MCP tool results, for example:

```python
return {
    "content": [
        {"type": "text", "text": "Kitchen scene is active."}
    ],
    "isError": False,
}
```

For errors, prefer returning a normal tool error result instead of raising when the failure is expected:

```python
return {
    "content": [
        {"type": "text", "text": "Scene is not available right now."}
    ],
    "isError": True,
}
```

External tools may also return structured MCP results such as:

- multiple content blocks
- `structuredContent`
- image content blocks for clients that support image rendering

MCP Assist preserves these results in the MCP server response, and conversation profiles now compact them for the LLM without flattening everything to the first text block.

## Best Practices

Follow these guidelines to keep packages portable and maintainable:

- Prefer small, narrow tools over one huge catch-all tool
- Use Home Assistant APIs and current state instead of hardcoded assumptions
- Keep tool names stable
- Keep prompt additions concise
- Prefer routing metadata for discoverability before adding more prompt text
- Use async-safe Home Assistant patterns
- Avoid blocking I/O in tool calls
- Avoid installing or expecting third-party Python dependencies
- Do not assume a specific entity ID, area name, floor name, or user
- Return structured, factual results and let the model phrase them naturally

## Reloading and Diagnostics

You no longer need a full restart just to iterate on package code:

- Home Assistant service: `mcp_assist.validate_external_custom_tools`
- Home Assistant service: `mcp_assist.reload_external_custom_tools`
- Diagnostics endpoint: `GET /external-tools/diagnostics`

The validation service loads and validates external packages, returns
diagnostics, and then shuts them down without exposing them in the live MCP tool
registry. Use it before enabling custom tools or after editing package code. It
reports `load_errors` and `loaded_tools`.

The reload service reloads built-in and external packages and returns combined
package diagnostics. External results appear under `external_load_errors` and
`external_packages`, and built-in results under the `built_in_*` keys.

The diagnostics endpoint reports:

- whether external tools are enabled
- which package folders were scanned
- current load errors
- loaded package ids, tool names, and settings status

## Example Package

A working example lives here:

- [docs/examples/mcp-assist-tools/sample_tool/mcp_tool.json](examples/mcp-assist-tools/sample_tool/mcp_tool.json)
- [docs/examples/mcp-assist-tools/sample_tool/tool.py](examples/mcp-assist-tools/sample_tool/tool.py)
- [docs/examples/mcp-assist-tools/sample_tool/prompt.md](examples/mcp-assist-tools/sample_tool/prompt.md)

## Troubleshooting

### My custom tools do not appear

Check:

- **Custom Tools** is enabled in shared MCP server settings
- the package lives under `<home-assistant-config>/mcp-assist-tools/<tool_id>/`
- the folder name matches the manifest `id`
- the manifest file is named `mcp_tool.json` and uses `schema_version: 1`
- the tool names are properly prefixed with `<tool_id>_`
- Home Assistant logs for `Failed to load external custom tool package`
- the diagnostics endpoint or reload service output for package-specific load errors

### My tool package loads but the model never uses it

Check:

- the tool description is clear and action-oriented
- the package adds concise prompt guidance
- the tool is narrow enough for the model to choose confidently
- the tool name and description match the user intent it should handle

### Can packages add profile-specific settings?

Yes. Declare `get_settings_schema()` and use the shared/profile JSON settings paths described above.

## Trusted call context

External packages can opt in to native in-process conversation dispatch with
`"api": {"trusted_call_context": 1}` in their manifest. Packages with neither native opt-in continue to use HTTP. The `api` object accepts only supported names and versions;
`capabilities` remains descriptive. The supported `custom_tool_api` exports
`TRUSTED_CALL_CONTEXT_API_VERSION` and `TrustedCallContext`. Use synchronous
`self.get_trusted_call_context()` on the loaded package instance. The frozen result
contains `user_id`, `profile_entry_id`, `dispatch_id`, and the original
`ha_context`. A fresh UUID
identifies each dispatch, independent of provider call IDs. JSON arguments and
metadata cannot assert this identity. Voice and satellite requests must have a
native HA user; no administrator identity is inferred.

A package can also opt into native dispatch by setting the top-level manifest field
`trusted_call_timeout_seconds` to an integer from 1 to 120. This deadline covers work awaited by the package during native dispatch. Detached jobs
and requests already accepted by a service can continue after it expires. The original API opt-in keeps its 10-second deadline
when this field is absent. Either opt-in binds the native package instance and supports both context getters.
Older loaders ignore the optional timeout field. Packages requiring authenticated
identity across loader versions must also declare the trusted context API and
call `get_trusted_call_context()` before acting.

For ordinary service calls, pass `context=self.get_service_call_context()` to
`hass.services.async_call`. This forwards the original Home Assistant context,
including one from an anonymous conversation. An invocation with no native dispatch
has no caller attribution and returns `None`. Use the trusted identity and live
permission checks for actions that require an authenticated caller.

For packages that also support older installations where service attribution is
optional, check for the method before forwarding the context:

```python
get_context = getattr(self, "get_service_call_context", None)
context = get_context() if get_context is not None else None
await self.hass.services.async_call(domain, service, data, blocking=True, context=context)
```

If caller attribution is required, require an integration version that implements
the getter and fail the call when attribution is unavailable. Let access-denied
errors propagate. They indicate that the current dispatch cannot supply the
requested context.

The context is available only during the active dispatch. Child tasks inherit
its scope but it is revoked when the dispatch returns, is cancelled, or times
out. Calling another tool through `call_mcp_tool` does not delegate identity;
packages must explicitly design any delegation they need. The loader also clears
identity on nested or mismatched tool dispatch. External packages are trusted
Python code; this boundary is not a sandbox against code that accesses internals.
A timeout before the package acquires context returns a plain error. After
context acquisition, a declared read-only tool returns `tool_read_timed_out`.
Write-capable and mixed tools return `tool_result_uncertain` and a dispatch
ID because a service may already have accepted the request. Use the read-only
annotation only for tools whose operations are all reads.

A package reload invalidates pending package calls against the previous registry.
If loading fails or is cancelled, package calls become available again after
a successful reload. Server tools such as `list_areas` remain available.
A detached worker that needs attribution must capture it during the active
call. Recheck permissions for identified callers before deferred operations.
This indicates an unknown result, not persistence or recovery. Use an inner
deadline if a package needs time to record its own outcome before the outer
dispatch deadline. Consumers own durable retry mapping and reconciliation.

For stored owner records, call `async_check_profile_entity_access(hass, *,
user_id, profile_entry_id, entity_ids=(), permission="control", package_id=None)`
immediately before an action. It checks current user and profile state, external
settings, exposure, and HA permissions, and returns a fresh HA Context. Set
`permission="read"` for observations; control must be enabled only for control.
Optionally require a currently loaded external package by its stable manifest ID.
`ToolAccessDenied` signals revocation or invalid access; `ToolAccessUnavailable`
with code `dependency_unavailable` signals a temporary dependency failure. These
checks do not persist records, schedule work, or guarantee effects.
