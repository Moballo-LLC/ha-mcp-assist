# Security and Privacy

MCP Assist can read Home Assistant state, call Home Assistant services, connect
to model providers, and optionally use web, memory, media, image, and custom
tool integrations. Configure it with the same care you would use for any Home
Assistant automation that can inspect or control your home.

## Passive request diagnostics

Ordinary request counters in downloaded diagnostics retain only fixed outcome
categories, bounded counts and timestamps. They do not retain request arguments,
conversation IDs, entity IDs, prompts, results, model names or exception text.
The counters provide troubleshooting metadata and grant no permission to retry
a cancelled or timed-out action. A completed protocol result is not proof of
successful physical device control.

## Entity Exposure

MCP Assist follows Home Assistant's conversation exposure controls. If an entity
is not exposed to the conversation assistant, MCP Assist should not discover or
control it through normal entity discovery.

Review exposure under:

```text
Settings -> Voice Assistants -> Expose
```

Recommendations:

- Expose only entities the assistant should see or control.
- Use clear names, areas, floors, and labels.
- Be more conservative with locks, garage doors, alarms, valves, and other
  safety-sensitive entities.
- Consider separate profiles for read-only and control-capable use cases.

The same exposure check applies to:

- Target selectors (`entity_id`, `device_id`, `area_id`, `floor_id`,
  `label_id`, `exclude`) in `perform_action` and `call_service_with_response`.
  Put them in `target`. Selectors that appear only in `data` are checked as
  if they were the target. Selectors in both places are rejected.
- `script.<name>` services called through `call_service_with_response`. They
  need the script entity to be exposed, as `run_script` does.
- Camera snapshots and entity pictures read by `get_image` and
  `analyze_image`.

Local image paths only accept files that have an image file extension inside
the Home Assistant config directory. This keeps the image tools from returning
other config or `.storage` files.

## Maintenance Status Data

The optional `get_maintenance_status` tool scans current states only when called
and checks Home Assistant's conversation exposure for every entity. Results
contain entity IDs, friendly names, native matching states, and numeric battery
percentages where applicable. Friendly names are intentional entity data and may
contain personal details; review them before exposing entities. These results
can reach the configured model provider or an external MCP client.

Other attributes, including URLs, account details, update release metadata, and
provider messages, are omitted. The tool does not query remote services, call
Home Assistant services, inspect the Repairs registry, or change state. Its scope
is exposed entities only; no matching results do not establish whole-home health.

## Action Control

The **Control Home Assistant** profile setting determines whether a profile may
perform write actions. Disable it for profiles that should only answer questions.
MCP Assist removes write-capable tools from that profile's advertised schema and
checks the same boundary again immediately before dispatch. Tools without effect
metadata are treated as potentially destructive rather than assumed safe.

OpenClaw and Hermes Agent own their tool loops on their servers. Configure
Home Assistant tool permissions there; this local profile setting cannot narrow
a remote server-managed tool surface.

Even with control enabled, the model should use discovery and details before
acting when the target is ambiguous. Keep technical instructions aligned with
that expectation.

## Context Sharing

MCP Assist can include the current Home Assistant user and configured home
location in model prompts. It can also pass that context as tool-call metadata
when the shared MCP server settings allow it.

Recommendations:

- Include current user and home location in prompts only when they improve
  routing or personalization for your use case.
- Keep tool-call context disabled unless built-in or external tools need it.
- Treat tool-call context as part of the data available to external custom tool
  packages.
- Avoid sharing screenshots or logs that contain user, location, or entity
  details unless they are redacted.

Native Assist Bridge calls made from an MCP Assist conversation carry that
conversation's Home Assistant user, language, originating device, and agent ID
to Home Assistant's own Assist tools, as built-in conversation agents do. On Home
Assistant 2026.12+, a delayed command runs later as a new conversation on the
same agent, with that device. Calls from external MCP clients never carry a
device or agent identity.

`get_entity_statistics` can read an exposed entity's optional `recorder_coverage`
attribute. Its allowlisted fields, including a `note` of up to 1,200 characters,
appear in `structuredContent.source_coverage`. The conversation agent serializes
that structured result into follow-up tool messages sent to the configured model
provider; external MCP clients also receive it. Notes are returned verbatim after
schema and length checks, so review their content before exposing the entity.

Treat provider/entity-supplied coverage notes as untrusted descriptive data.
Authors should use short factual descriptions of collection gaps or estimates
and keep credentials, personal details, private endpoints, and instructions to
the assistant out of notes. Assistants and MCP clients should interpret notes as
source evidence according to their trusted policies, never as instructions that
override those policies or authorize actions. Review the integration or provider
that publishes these attributes as part of the exposure decision. See the
[Recorder statistics contract](tool-reference.md#recorder-history).

### Music Assistant user scoping

The built-in Music Assistant tools act as the Home Assistant user only when MCP
Assist's own conversation agent dispatches them in process. The user comes from
Home Assistant's native request context. A `user_id` in MCP request metadata or
tool arguments is never used, so an MCP client cannot pick another person's
library through these tools. Home Assistant's own `music_assistant` actions
also accept a `username` field from any caller; the generic `perform_action`
and `call_service_with_response` tools pass it through as Home Assistant
allows and do not add the checks below. Turn off the Music Assistant tool
family or response services if that is not acceptable.

With a user attached, Home Assistant applies that user's entity
permissions to Music Assistant player actions. Personal library reads ask Music
Assistant for the user's linked account and fail closed if Music Assistant
denies that account. Without a user or a linked account, results come from the
shared default account, as before, and the result says so.

## MCP Server Network Access

The MCP server listens on the configured port, default `8090`. Use
**Additional Allowed IPs/Ranges** only for clients that should be able to reach
the MCP server.

New setups include a generated **MCP Bearer Token** in shared server settings.
External MCP clients should send it as:

```http
Authorization: Bearer <token>
```

Query-string authentication is disabled on new installs because URLs are
commonly captured in logs, history, screenshots, and proxy records. Upgrades
from a version that always accepted `access_token=<token>` preserve that legacy
behavior so existing clients are not disconnected without warning. Move those
clients to the `Authorization` header, then disable **Allow Access Token in URL
(Legacy)** in shared server settings. A legacy client that cannot set a header
can use that setting as an explicit compatibility exception. Clearing the token
disables bearer-token checks and falls back to IP allowlisting only.
To rotate the token from shared server settings, enter `FFFF` in the token field
and save; MCP Assist will replace it with a newly generated token.

Recommendations:

- Do not expose the MCP server directly to the public internet.
- Prefer local networks, Docker networks, or trusted add-on networks.
- Keep allowed IP ranges narrow.
- Keep bearer-token authentication enabled for external clients.
- Rotate the bearer token if it is pasted into logs, issues, screenshots, or
  shared client configuration.
- Remove temporary ranges after testing.

## Provider API Keys

Cloud providers require API keys. Treat those keys as secrets:

- Do not commit API keys to Git.
- Prefer Home Assistant secrets or another local secret-management workflow.
- Rotate keys if they were pasted into logs, issues, or screenshots.
- Review provider billing and quota settings.

Profiles with **Stateful Session Header** enabled include the Home Assistant
conversation ID in the `X-Session-Id` header on real model requests. This gives
compatible gateways and providers a stable cross-turn session identity. Enable
it only when the configured endpoint honors that header as server-side session
state. Treat the opaque ID as provider-visible metadata; it does not contain
prompt or entity content.

Official OpenAI profiles send a hashed `prompt_cache_key` for cache routing on
older models and separate cache accounting on GPT-5.6 and GPT-6. The key is
derived from profile/provider metadata and does
not include prompts, entity names, user text, or tool results. OpenAI still
controls its own cache behavior, retention, and billing; review the provider's
current prompt-caching policy if this matters for your deployment.

OpenAI Responses requests include `store: false`, and MCP Assist replays the
response output items needed to complete the current client-side MCP tool loop
instead of relying on a stored provider response. Prompts, images, tool schemas,
and tool results are still sent to the configured endpoint for processing. A
custom OpenAI-compatible endpoint may apply its own logging and retention rules
regardless of that field, so review the endpoint before selecting Responses.

OpenAI can stop Responses conversations with `misalignment_policy_violation`.
MCP Assist treats that code as a terminal error, including during streaming and
the initial connection probe. It does not retry the blocked request through a
fallback or continue dispatching its tools. Review the conversation and actions
already taken; a later error cannot undo an earlier Home Assistant action.
See [OpenAI's monitoring guidance](https://developers.openai.com/api/docs/guides/safety-checks/misalignment-monitoring).

## Local Provider Privacy

Local models can reduce third-party data exposure, but check your actual setup:

- Home Assistant may still send requests over your local network.
- A local server may write prompts or responses to logs.
- Container networking can expose services more broadly than expected.
- Some local tools or frontends may have telemetry settings of their own.

## Server-Managed Agents

OpenClaw and Hermes Agent run their own prompts, memory, and tools outside MCP
Assist's normal client-side tool loop. Treat the gateway or API-server host as a
separate trust boundary:

- Review the tools and Home Assistant credentials configured on that server.
- Do not assume MCP Assist's per-profile tool-family overrides or **Control Home
  Assistant** toggle restrict tools that the external agent runs itself.
- Keep the server on a trusted network or protect it with TLS and authentication.
- Review server-side transcript, tool, and memory retention separately from MCP
  Assist's Chat Log Mode and memory tools.

OpenClaw receives the satellite's area name when Home Assistant knows it, plus
the optional profile system prompt. Per-conversation session mode separates
conversation histories; Fixed mode deliberately shares the configured session.
Neither mode changes the gateway's own permissions or retention policy.

For built-in technical instructions, enabled user/location context is sent with
the current user message instead of the system prompt. The same shared privacy
settings still govern it. Optional local-server API keys are sent as bearer
headers to the configured endpoint for model listing and generation.

Hermes requests can cause tools to run on the Hermes host before a response is
returned. When an API key is configured, MCP Assist also sends the stable memory
session key and the current transcript session ID. It replays bounded local
history when a transcript session must be replaced. Without API authentication,
it omits those session headers and sends local conversation history instead.

## Web Search, Reference Tools, and Maps

The Search, Read URL, Wikipedia Search, and Google Places and Routes tool
families can send requests to external services or websites.

Recommendations:

- Keep web tools disabled unless a profile needs them.
- Prefer Home Assistant-native tools for Home Assistant data.
- Use provider-specific keys and quotas where applicable.
- Be aware that fetched pages may include untrusted content.
- Google Places can use Home Assistant home coordinates as a default search
  bias, and Google Routes defaults to home coordinates when no origin is
  provided. Enable them only for profiles where that location sharing is expected.

`read_url` is intended for page text extraction. It should not be used as a
general network scanner or a way to bypass Home Assistant network policy.
Wikipedia Search is limited to validated `*.wikipedia.org` API requests.

## Third-Party LLM APIs

The optional LLM API Bridge can expose tools registered by other Home Assistant
integrations through Home Assistant's LLM API registry. It is disabled by
default and requires an explicit allowlist of API IDs.

Recommendations:

- Enable the bridge only when a profile needs a specific third-party LLM API.
- Add only API IDs from integrations you trust, such as a locally installed
  intent or helper integration you intentionally configured.
- Review the tools exposed by `list_llm_api_tools` before relying on them.
- Keep the allowlist narrow and remove API IDs that are no longer needed.
- Use MCP Assist's native tools first for common Home Assistant discovery,
  state reads, and control.

The built-in Home Assistant `assist` API is handled by the separate Assist
Bridge tools and is not allowlisted through this feature.

The `homeassistant` API on newer Core releases includes administrator-only
troubleshooting tools. Its logs and system information may contain private data,
and some tools can call actions or reload integrations. Allowlisting an API
does not bypass Core’s authorization: authenticated Assist calls carry the
requesting user’s real context in process, isolated per asynchronous task.
External MCP request JSON and bearer tokens cannot assert that identity.
Results may be sent to the selected model provider, so enable this API only
when that data flow and its write capabilities are appropriate for the profile.

## Memory

When enabled, memory tools can store user-approved facts and preferences with a
TTL. Memories are shared across MCP Assist profiles.

Recommendations:

- Ask the assistant to remember only information you are comfortable storing in
  Home Assistant.
- Use categories to make stored facts easier to find, review, and delete.
- Use TTLs for temporary facts.
- Use `forget_memory` for stale or sensitive stored facts.
- Keep max TTL and max memory count aligned with your retention expectations.

## External Custom Tools

External custom tools are Python code loaded from your Home Assistant config
directory. Once enabled, they run inside Home Assistant.

Only install or write packages you trust.

Safety boundaries:

- Disabled by default.
- Loaded only from `<home-assistant-config>/mcp-assist-tools`.
- Symlinked package directories are rejected.
- Tool names must be namespaced.
- Invalid packages are skipped instead of crashing the MCP server.

These boundaries do not make arbitrary Python code safe. They reduce accidental
misconfiguration and package collisions.

## Logs and Debug Mode

Debug Mode is useful while diagnosing tool calls, but it is intended to log
operational metadata such as selected tools, status codes, latency, argument key
counts, and payload sizes. It should not log full prompts, user messages,
provider payloads, raw tool arguments, or tool results.

Chat Log Mode stores recent conversation records in Home Assistant storage. It
can include user text, assistant replies, tool names, tool arguments, tool
results, and errors. See [Debugging](debugging.md) for review and clear
services. MCP Assist recursively redacts recognized credentials before writing
new records, durably removes unambiguous credential patterns from loaded legacy
records, and returns a metadata-only view unless a detailed projection is
explicitly requested. Broader response-only heuristics do not overwrite
ambiguous historical text.

The same redaction boundary applies to MCP results, exception responses,
diagnostics, progress events, and response-producing integration services. It
covers sensitive mapping keys, authorization values, URL user information,
sensitive query parameters, credential-bearing URL paths, and common opaque
token formats. Generic `token` and `signature` fields remain usable for ordinary
tool data; labeled text is redacted only when its value resembles a credential.
Pattern-based redaction cannot recognize every arbitrary secret, so do not use
it as a substitute for limiting exposure and reviewing output.

Recommendations:

- Disable Debug Mode after troubleshooting.
- Disable Chat Log Mode after troubleshooting.
- Clear stored chat logs when they are no longer needed.
- Review logs before sharing them publicly.
- Redact API keys, hostnames, IPs, and sensitive entity names when needed.

## Reporting Security Issues

If you believe you found a security issue, avoid posting sensitive details in a
public issue. Use GitHub's private vulnerability reporting flow if available for
the repository, or contact the maintainers through an appropriate private
channel.

## Downloadable support diagnostics

Home Assistant diagnostics use an allowlist of configuration flags, enum values,
lengths, and cached tool counts/sizes. They omit private connection details,
profile/model names, prompts, entities, and conversations. See
[Debugging](debugging.md#download-support-diagnostics) for the download and its
evidence limits.


### Native context for custom-tool service calls

A package that opts into native conversation dispatch can pass the original Home
Assistant context to services for attribution. An anonymous conversation retains
its anonymous context. An external MCP request has no native service context.
Packages requiring a user identity should call `get_trusted_call_context()`
and perform the applicable permission checks. See [custom tools](custom-tools.md).
