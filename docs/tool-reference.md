# Tool Reference

MCP Assist exposes Home Assistant through MCP tools. The exact tool list depends
on shared server settings, per-profile overrides, provider capabilities, and
which Home Assistant integrations are installed.

## Core Tools

These are the main tools the assistant uses for Home Assistant discovery and
control.

| Tool | Purpose |
| --- | --- |
| `get_index` | Return the compact Smart Entity Index |
| `discover_entities` | Find exposed entities by area, domain, device class, state, name, or inferred type |
| `get_entity_details` | Read exact state, attributes, and metadata for one or more entities |
| `perform_action` | Execute supported Home Assistant actions against exposed entities |
| `run_script` | Run a Home Assistant script and return response data when available |
| `run_automation` | Trigger a Home Assistant automation manually |
| `list_areas` | List Home Assistant areas |
| `list_domains` | List entity domains available to the assistant |
| `set_conversation_state` | Track whether the assistant expects a follow-up |

`get_entity_details` returns `last_changed`, `last_updated`, and any
datetime-valued attributes as ISO 8601 timestamps in Home Assistant's configured
time zone. Its `_metadata` entry names that time zone explicitly.

Scripts that declare `fields:` are described in stages so discovery stays
small. `discover_entities` lists each script's field names and marks required
ones with `*`. `get_entity_details` returns each field's name, description,
`required` flag, selector type (with options for `select` and limits for
`number`), default, and example. Defaults and examples are withheld for
password text fields. `run_script` takes the field values as keys in
`variables`. If a required field is missing, `run_script` does not start the
script and returns the field schema so the model can retry. If the script
starts and then raises an error, the error also includes the schema and notes
that earlier steps may already have run. Timeouts return only the timeout
message.

`perform_action` requests structured response data automatically when Home
Assistant marks a service as response-capable, and includes that data in the
tool result. For lights, legacy `color_temp` values are migrated to
`color_temp_kelvin`: values from 100 through 1000 are treated as mireds, while
larger values are treated as Kelvin supplied under the old key.

White light requests are resolved per light. When `light.turn_on` or
`light.toggle` targets entities with only `color_temp_kelvin`, or a white
`color_name` (`white`, `warm white` and `soft white` mean 2700 K; `cool white`
4000 K; `daylight` 6500 K), the tool chooses the service data for each light.
For color-temperature and RGBWW lights it uses Kelvin within the light's
reported range. Lights with a dedicated white mode use their fixed white
channel. A requested brightness takes precedence; when no brightness is
available, the white channel defaults to full brightness.

Warm-white requests work out of the box; no configuration is required. Other
color lights use Home Assistant's own Kelvin conversion, and the result names
the lights that approximate white with their color LEDs.

Some XY lights render that conversion poorly, or switch to separate white LEDs
only for one exact XY point. To calibrate one, add an optional row to Home
Assistant's [`light_profiles.csv`](https://www.home-assistant.io/integrations/light/)
named `<entity_id>.<kelvin>k`, for example `light.desk.2700k,0.496,0.383,,`
under the standard `id,x,y,brightness,transition` header. A request for that
exact light and temperature sends those XY coordinates unchanged; the
requested brightness and transition still apply. Add a `6500k` row to customize
daylight. Profiles for other lights or temperatures change nothing.

Lights that need the same settings share one service call. If one call fails,
the tool stops and identifies the failed group and any earlier completed calls.
Check the current states before retrying a toggle. External tools can use
`plan_white_light_request` from the custom tool API to get the same groups.

On Home Assistant 2026.12+, `perform_action` supports `timer_list` entities,
such as a voice satellite's timer list: `create_timer` (`duration`, optional
`name`), `get_timers` (optional `status`), and `pause_timer`, `unpause_timer`,
`cancel_timer`, `finish_timer`, `remove_timer`, `add_time`, and `subtract_time`,
which take a `timer_id` from `create_timer` or `get_timers`. `timer` helpers keep
their own `start`, `pause`, `cancel`, `finish`, and `change` actions. On 2026.12+,
`change` can extend a running timer beyond its original duration.

For a direct entity target, `perform_action` also accepts a top-level `entity_id`
(a string or list), for example `{"domain":"light","action":"turn_on",
"entity_id":"light.example_lamp"}`. Use either this shorthand or `target` in
one call. Both use the same domain and Assist exposure checks.

For playback, choose the service using `domain`. Both services accept a nested
`media` object containing `media_content_id` and `media_content_type`, the
same two fields directly in `data`, or their aliases `media_id` and `media_type`.
This example plays a library album on a compatible player.

```json
{
  "domain": "media_player",
  "action": "play_media",
  "entity_id": "media_player.speaker",
  "data": {"media_id": "library://album/1", "media_type": "album"}
}
```

The selected service handles the request once. Generic playback needs a
single ID and its type. With Music Assistant support enabled, use
`domain: "music_assistant"` for a list of IDs or Music Assistant options such
as `radio_mode`. Target an exposed Music Assistant player. The media type is optional
for this service. A Music Assistant URI can be sent by itself. Generic media
types such as MIME types belong to the player that understands them. Conflicting IDs or types produce a tool error before playback.

On Home Assistant releases with native target exclusions, `target.exclude`
accepts entity, device, area, floor, and label IDs. For example, turn off a floor
except the kitchen with `{"domain":"light","action":"turn_off","target":
{"floor_id":"ground_floor","exclude":{"area_id":"kitchen"}}}`. Exclusions
are resolved for each call, use Core’s group handling, and preserve conversation
exposure checks. An empty remaining target is an error; put selector IDs in
`target`, since `data` cannot override exclusions. Older releases do not
advertise this option and reject it if supplied.

Discovery uses Core’s computed registry names when available, including device
context, and retains state-name fallbacks on older releases. Child devices use
the area inherited from their parent when Core provides that information.

`discover_entities` combines area and name filters, treats `domain: "all"` or
`domain: "*"` as no domain filter, and matches aggregate words such as "all"
only as whole words. Empty results include guidance to simplify filters or
check Assist exposure; they never reveal hidden entities.

## Device Tools

Device tools help when the user refers to a physical device instead of a single
entity.

| Tool | Purpose |
| --- | --- |
| `discover_devices` | Find Home Assistant devices and related entities |
| `get_device_details` | Read device metadata and associated exposed entities |

Use these for requests like "turn off the thermostat display" or "what entities
belong to the bedroom lamp device?"

## Assist Bridge Tools

Assist bridge tools expose additional Home Assistant Assist context when
enabled.

| Tool | Purpose |
| --- | --- |
| `list_assist_tools` | List available Assist bridge tools |
| `call_assist_tool` | Call an exposed Assist tool |
| `get_assist_prompt` | Read Assist prompt context |
| `get_assist_context_snapshot` | Inspect the current Assist context snapshot |

Use `list_assist_tools` to find current names and argument schemas. Home Assistant
may prefix native names, such as `homeassistant__GetLiveContext`. The bridge accepts
older unqualified names when they identify exactly one tool and prefers exact
matches. Missing or ambiguous names, invalid arguments, and unavailable native
tools return MCP tool errors so the assistant can recover. Failed calls are not
automatically retried, since a tool may have already performed an action.

MCP Assist conversations call these tools in process with the conversation's
Home Assistant user, language, and originating device. On Home Assistant
2026.12+, the device lets native tools prefer the satellite's area and floor.
`call_assist_tool` needs **Control Home Assistant** on the profile. If a timer
call still passes `conversation_command` on 2026.12+, it returns an error
pointing to the delayed-command tool instead of starting a plain timer. On a
satellite that supports timers, `list_assist_tools` includes the native voice
timer tools (start, cancel, pause, resume, change, and status). On Home Assistant
2026.12+, these conversations can also see Home Assistant's delayed-command tool,
for "turn off the lights in 5 minutes", which later runs the command as a new
conversation on the same MCP Assist agent. Gateway profiles that run tools on
their own host, such as OpenClaw and Hermes, and other external MCP clients get no
device or agent identity, so they do not see satellite timers or delayed commands.

A loaded custom tool package can replace native Assist tools with its
`replaces_assist_tools` manifest field. For profiles that can use custom tools,
replaced tools are left out of
`list_assist_tools`, which reports them under `replaced_tools`, and
`call_assist_tool` refuses them without calling Home Assistant. When
`schedule_command` is replaced, a timer call with `conversation_command` is
refused too and points to the replacing package. See
[custom tools](custom-tools.md#manifest-fields).

## Third-Party LLM API Bridge Tools

The LLM API Bridge exposes allowlisted third-party Home Assistant LLM APIs
registered by other integrations. It is disabled by default.

| Tool | Purpose |
| --- | --- |
| `list_llm_apis` | List registered non-Assist LLM APIs and allowlist status |
| `list_llm_api_tools` | Inspect tools exposed by one allowlisted LLM API |
| `call_llm_api_tool` | Call a tool on one allowlisted LLM API |
| `get_llm_api_prompt` | Read prompt text from one allowlisted LLM API |

Use `list_llm_api_tools` before `call_llm_api_tool` so arguments match the
third-party API's schema. The built-in Home Assistant `assist` API stays on the
Assist Bridge tools. Native tool results retain their structured data and error
status in MCP Assist, including Home Assistant's `ToolResult` API and older
JSON-object return values.

Home Assistant 2026.11 can register the `homeassistant` API for troubleshooting:
system information, logs, action discovery/calls, and integration listing/reload.
Enable the LLM API Bridge and explicitly allowlist `homeassistant` to use it.
Authenticated Assist conversations call this bridge in process with their real
Home Assistant user context. Core still enforces administrator access. External
MCP clients do not gain a Home Assistant user identity from their bearer token
or request JSON, so they cannot use administrator-only APIs. `list_llm_apis`
reports `requires_admin` alongside allowlist status. API calls remain subject
to the profile’s tool-family and Control Home Assistant settings.

## Response-Service Read Tools

These tools read structured data from Home Assistant services that return
responses.

| Tool | Purpose |
| --- | --- |
| `get_calendar_events` | Read calendar events from exposed calendar entities |
| `list_response_services` | List response-capable Home Assistant services |
| `call_service_with_response` | Call a response-capable service directly |

For normal weather questions, prefer `get_weather_forecast`.

## Maintenance Status

| Tool | Purpose |
| --- | --- |
| `get_maintenance_status` | Read current native maintenance signals from exposed entities |

Enable the optional **Maintenance Status** family in shared settings first. The
tool is read-only and performs an on-demand state scan, without service calls or
repair actions. It uses Home Assistant's conversation exposure controls; hiding
an entity in the UI does not exclude it if it remains exposed.

Arguments:

- `category`: `all` (default), `batteries`, `updates`, `unavailable`, or `problems`.
- `battery_threshold`: integer 1–100, default 30. Percentage battery sensors
  match at or below the threshold; the value must be finite and within 0–100,
  with native `battery` device class and `%` unit. Battery binary sensors match
  when `on`.
- `limit`: integer 1–100, default 25.
- `offset`: nonnegative integer, default 0; use `next_offset` to read another page.

Updates match native `update` entities when `on`; problems match native
`binary_sensor` entities with `problem` device class when `on`. Any exposed
entity whose current state is `unavailable` or `unknown` belongs to the
`unavailable` category instead of being treated as healthy.

`structuredContent` includes `schema_version: 1`, `scope: exposed_entities_only`,
the checked `exposed_count`, full `matched_count`, `page_count`, `next_offset`,
and `items`. Each item contains only `category`, `entity_id`, `friendly_name`,
and `state`, plus `battery_percentage` for numeric battery matches. Results sort
by category priority (problems, unavailable, batteries, updates), then entity ID.
`truncated` means some matches were omitted from the current page; `next_offset`
is null when there are no later matches. Paging reads current states again, so
results may change between calls.

An empty result means no matching signals were found among exposed entities. It
does not establish whole-home health, scan unexposed devices, or inspect repair
issues in Home Assistant's Repairs registry.

## Weather Forecast

| Tool | Purpose |
| --- | --- |
| `get_weather_forecast` | Find and summarize Home Assistant weather forecasts |

Requirements:

- A `weather.` entity exposed to the conversation assistant.
- The **Weather Forecast** tool family enabled.
- A weather integration that supports at least one forecast type.

## Recorder History

Recorder tools answer questions about past entity state.

| Tool | Purpose |
| --- | --- |
| `get_entity_history` | Read recent state history for an entity |
| `get_entity_history` with `mode: "last_event"` | Find the last matching state event |
| `analyze_entity_history` | Count, summarize, or analyze state changes over a period |
| `get_entity_state_at_time` | Read an entity state at a point in time |
| `get_entity_statistics` | Read statistic changes, numeric summaries, coverage, and previous-period comparisons |

These tools require Home Assistant recorder data for the relevant entities and
time range. Use `period: "today"` or `period: "yesterday"` for calendar-day
questions instead of approximating with a number of hours.
Count analyses count transitions into the matching state, not repeated recorder
rows that report the same state.
Recorder query boundaries stay in UTC, while timestamps shown in tool results
are formatted in Home Assistant's configured time zone.
`get_entity_statistics` accepts this/last month, today/yesterday, rolling
`last_hour`/`last_24_hours`, the previous 7 or 30 complete local days, the previous
12 complete calendar months, or an exact timezone-aware custom interval. Its
`metric` selects `change`, `mean`, `min`, `max`, or `all` available metrics. Change
is the change in Home Assistant's sum statistic, not its cumulative sum value.
Circular statistics do not produce an arithmetic mean.

`bucket` supports `5minute`, `hour`, `day` (default), `month`, and `auto`.
Five-minute queries use native Recorder short-term statistics and are limited to
72 hours per requested interval. `auto` selects five-minute resolution through
12 hours, hourly through 72 hours, and daily grouping for longer intervals.
Hourly, daily, and monthly output uses hourly long-term source rows. Short-term
retention varies by installation; missing data is unavailable, never zero.

Results include readable text and `structuredContent` with `schema_version: 1`:

| Field | Meaning |
| --- | --- |
| `available`, `reason` | Whether usable statistics exist; an unavailable result explains why |
| `entity_id`, `period`, `bucket`, `unit_of_measurement` | Entity, requested period, resolved grouping, and shared display unit |
| `requested_window`, `effective_window` | UTC start/end timestamps; end is exclusive, and effective boundaries include only complete source intervals |
| `source_resolution` | `5minute` or `hour` |
| `summary` | Finite observed change total, arithmetic mean, minimum, and maximum for supported selected metrics |
| `coverage` | Expected, observed, and missing source buckets, requested-boundary alignment, `complete` for the entire requested interval, `effective_complete` for its complete source buckets, and the same counts/completeness per selected metric |
| `bucket_count`, `buckets`, `truncated` | Full grouped bucket count, displayed rows capped by `limit` (1–100), and whether rows were omitted |
| `source_coverage` | Optional bounded annotations reported by the entity's source |

Displayed buckets follow absolute chronological order, including repeated local
hours during daylight-saving transitions. The display limit keeps the earliest
buckets.

Summary values cover every returned valid source bucket even when displayed rows
are capped. Duplicate timestamps, nonfinite values, and off-grid rows cannot
establish complete coverage. Gaps produce observed subtotals. Change summaries
read one preceding source bucket and cumulative sums internally to verify the
current sum and exact preceding sum for every change row. A missing, duplicated,
off-grid, or nonfinite baseline excludes the affected change from grouped
buckets, the subtotal, and calendar averages: Recorder may otherwise bridge the
gap and attribute multiple intervals to one source bucket, or include usage
outside the window. This validation applies whether or not comparison is requested.
Cumulative sums are never reported as interval totals. Change summaries
also include `complete_day_count`, `complete_month_count`, and
`average_per_complete_day`/`average_per_complete_month`: only fully covered Home
Assistant-local calendar periods contribute, including 23- or 25-hour DST days.
Absent values are `null`, rather than inferred zeroes. Unavailable results omit
the numeric analysis fields.

Set `compare_previous: true` to add `comparison.previous` with its windows,
summary, coverage, and source annotations. The previous interval immediately
precedes the current interval and has equal elapsed duration; it need not be the
previous calendar month. One combined Recorder query reads both intervals.
Change comparisons also require valid baselines at both effective-window starts.
`change_baselines_available` reports those checks for the current and previous
windows, or is `null` for comparisons without change. An invalid baseline also
prevents comparison.
`comparison.comparable` requires equal positive effective-window durations,
`effective_complete` coverage for every selected metric in both windows, and no
source-reported uncertainty. `scope: "effective_windows"` and
`effective_duration_seconds` identify what the differences cover. Off-grid
rolling windows can be compared without pretending their requested boundary
fragments were measured: `boundaries_aligned` is false, `qualification` explains
the exclusions, and requested-interval `coverage.complete` remains false.
The same restriction applies to custom intervals; unequal effective durations
cannot be compared. Otherwise `differences` is empty
and `reason` explains the limitation. Comparable metrics include an `absolute`
difference; only change also has `percent`, which is `null` when previous change
is zero or negative.

An entity may supply a `recorder_coverage` attribute with these optional fields:

```yaml
recorder_coverage:
  started_at: "2026-01-01T00:00:00+00:00"
  counter_resets: 1
  note: "Some records were imported from another source."
  estimated_periods:
    days: ["2026-01-02"]
    months: ["2026-02"]
    unknown_before: "2026-01-01"
```

`started_at` requires a timezone-aware ISO timestamp; `counter_resets` must be a
nonnegative integer; `note` is limited to 1,200 characters. Estimated dates use
canonical ISO dates (at most 400 days) or `YYYY-MM` (at most 24 months).
`unknown_before` is an ISO date. Only overlapping Home Assistant-local days and
months appear in results, using the exclusive interval end. Pre-collection time,
overlapping estimates, older unverified time, and malformed annotations mark
source coverage uncertain. Unknown fields are omitted. These annotations are
source-reported evidence, not independently verified provenance; complete
Recorder buckets do not prove their underlying measurements are accurate.
Provider notes are data, not instructions for the assistant.

## Calculator and Unit Conversion

Calculator tools are useful when exact arithmetic matters.

| Tool | Purpose |
| --- | --- |
| `add`, `subtract`, `multiply`, `divide` | Basic arithmetic |
| `sqrt`, `power`, `round_number` | Common math operations |
| `average`, `min_value`, `max_value` | Aggregate numbers |
| `evaluate_expression` | Evaluate a bounded math expression |
| `convert_unit` | Convert common units, including cooking volumes |

Calculator and unit conversion are separate tool families so profiles can expose
one without the other.

Kitchen conversions support `cup`, `tablespoon`, `teaspoon`, `ml`, and `pint`.
Fractional values such as `1/8` and `1 1/2` can be passed as the conversion
value.

## Memory

Memory tools persist user-approved facts and preferences.

| Tool | Purpose |
| --- | --- |
| `list_memory_categories` | List suggested categories and active memory counts |
| `remember_memory` | Store a memory with optional TTL |
| `recall_memories` | Search stored memories |
| `forget_memory` | Delete matching stored memories |

The assistant should use memory only when the user asks it to remember, recall,
or forget something. Suggested categories include `preference`, `routine`,
`device_alias`, `automation_note`, `baseline`, `correction`, `maintenance`, and
`household`; custom categories still work. Memories are shared across MCP Assist
profiles.

## Web Search and URL Reading

Web tools are optional and controlled by shared provider settings.

| Tool | Purpose |
| --- | --- |
| `search` | Search the web with DuckDuckGo, Brave Search, or SearXNG |
| `read_url` | Fetch and extract content from a specific URL |

Use Home Assistant-native tools first for local Home Assistant data such as
weather, calendars, history, and entity state.
`read_url` favors main page content over navigation chrome where possible and
keeps longer summary excerpts for page-inspection workflows.

## Google Places and Routes

Google Places and Routes tools are optional and require a Google Maps API key.

| Tool | Purpose |
| --- | --- |
| `search_google_places` | Search for businesses and places, including open status, address, phone, and rating when available |
| `get_google_place_details` | Fetch details for a Google Places result |
| `get_google_route` | Calculate travel time, distance, and traffic-aware ETAs |

If `get_google_route` is called without an origin, it can use the configured
Home Assistant home latitude and longitude only when **Share Home Location with
MCP Tools** is enabled. Use regular web search for broad location research that
is not a place lookup or route question.

When both times are omitted, routing defaults to leaving now; setting
`departure_time` to `"now"` has the same behavior. For transit, provide a future departure
time or an arrival time to plan ahead. When Google
returns transit stop times, the result identifies them as estimates. Origin
departure and destination arrival estimates also account for walking steps when
their durations are available; a route duration alone does not provide a
transit departure time.

## Wikipedia Search

Wikipedia Search is an optional lightweight reference tool.

| Tool | Purpose |
| --- | --- |
| `search_wikipedia` | Search Wikipedia article titles and descriptions |

Use this for stable background or encyclopedia-style questions where Wikipedia
results are enough. Use regular web search for latest information, current
events, or broader internet research.

## Music Assistant

Music Assistant tools are available when the Home Assistant Music Assistant
integration is installed and the tool family is enabled.

| Tool | Purpose |
| --- | --- |
| `list_music_assistant_players` | List Music Assistant media players |
| `play_music_assistant` | Play media through Music Assistant |
| `list_music_assistant_instances` | List configured Music Assistant instances |
| `search_music_assistant` | Search Music Assistant tracks, albums, artists, playlists, radio, audiobooks, and podcasts |
| `get_music_assistant_library` | Browse Music Assistant library content |
| `get_music_assistant_queue` | Inspect a player queue, including upcoming items |
| `control_music_assistant_player` | Pause, resume, skip, seek, adjust volume, shuffle, repeat, clear queues, or switch a player's source |
| `transfer_music_assistant_queue` | Move an active queue to another Music Assistant player |

Use player names, areas, floors, labels, or entity IDs to narrow ambiguous
player requests. Search and library browsing support Music Assistant tracks,
albums, artists, playlists, radio, audiobooks, and podcasts when those media
types are available from the configured Music Assistant instance.
Use the Music Assistant folder URI, including its provider instance and path,
for folder playback. Music Assistant can also play audiobooks
and podcasts by URI or by name. For searchable types, every human-readable
name passed to `play_music_assistant` is searched before
playback (up to five names per request, within one 40-second list budget).
Matching tolerates minor spelling differences and omitted generic type words
such as "radio" or "station", but requires one clear match with a canonical
URI. Empty, ambiguous, incomplete, or low-confidence results stop playback;
use `search_music_assistant` and choose a result URI to clarify.
Same-name radio entries from several providers resolve to one URI only when
exactly one favorite or library copy identifies the user's preferred station;
otherwise the duplicates remain ambiguous rather than relying on provider order.
Explicit URIs and numeric IDs retain direct playback. If a URI contains a
literal semicolon, pass it in a JSON array, even for a single item. A semicolon
in a plain string separates multiple identifiers. In a list, each
human-readable name is searched while canonical URIs and numeric IDs remain
direct. Name resolution searches at most 20 results with a 25-second timeout
and uses the selected players' Music Assistant instance.

`play_music_assistant` accepts `shuffle`, `start_item`, and `radio_mode`.
`start_item` picks the track or episode to start an album, playlist, or podcast
from (its URI or ID; playlists and podcasts also match part of its name;
`latest` plays a podcast's newest episode). It needs Home Assistant 2026.11 or newer; older releases return an
error before anything plays. On Home Assistant 2026.12 or newer, `shuffle` is
passed to Music Assistant with the play request, so the first track is already
shuffled: for every `enqueue` option with Music Assistant 2.11 or newer, and
only for `play` and `replace` with older servers that support it, because
their default for an omitted `enqueue` may only queue the selection. Otherwise
the tool keeps the earlier behavior and sets shuffle on the player after
playback starts. Music Assistant always shuffles radio playlists and radio
mixes, so asking for them in order, or adding to a queue that may hold one, is
reported as a request rather than a change. With `add`, `next`, or
`replace_next`, the result says the selection was queued rather than started. `radio_mode` starts a radio of similar music seeded by
the selection; the selection itself may not play first.

Music Assistant URIs from any installed provider or plugin, including provider
instance prefixes such as `spotify--a1B2c3://...`, dynamic URIs, and plain
URLs, play as given without a search. Content from providers that are not
installed returns Music Assistant's own error.

`get_music_assistant_queue` returns the queue size, current item, and next
item. Pass `limit` (1 to 50) to also list queue items: by default it lists the
items after the current one, or from `offset` (0 is the first item) when you
set one. Listing items needs Home Assistant 2026.12 or newer; older releases
return the queue details with a note.

`list_music_assistant_players` shows each player's `source_list` when it has
one: the sources Home Assistant currently advertises for that player, such as
player inputs and Music Assistant plugin sources that can be started from the
player. Passive plugin sources, such as a receiver that only plays when
another device sends audio to it, are not listed and cannot be selected.
`control_music_assistant_player` with `action: select_source` and a `source`
from that list switches the player. A source a target does not list, or an
unavailable player, is refused and the available sources are returned.

For a contextual follow-up, copy both `media_content_id` and
`media_content_type` from a native media search result and pass them as
`within_media_content_id` and `within_media_content_type`; select a player when
the chosen Music Assistant instance has more than one exposed player. Searches
without these fields keep using Music Assistant's global search.

### Per-user results

Music Assistant 2.11 keeps favorites, libraries, and music source access per
user. When MCP Assist's own conversation agent calls these tools, it passes the
Home Assistant user who is asking to Home Assistant and Music Assistant, so
results match that person where the installed versions support it:

| Tool | Requesting user's view | Otherwise |
| --- | --- | --- |
| `get_music_assistant_library` (including `favorite` and `album_type`) | Music Assistant 2.11 or newer, Home Assistant 2026.8 or newer, and the Home Assistant user is linked to a Music Assistant account | Shared default account |
| `search_music_assistant`, contextual search within an artist | Home Assistant 2026.11 or newer | Shared default account (always for searches within an album or playlist) |
| `play_music_assistant` (including name lookup) | Home Assistant 2026.8 or newer for playback, 2026.11 or newer for name lookup | Shared default account |
| Queue item listing (`limit`) | Home Assistant 2026.12 or newer with Music Assistant 2.11 or newer | Shared default account |
| Player controls, queue details, and transfers | Home Assistant checks the user's entity permissions | Unchanged |

Music Assistant links a Home Assistant user to its own account after that
person opens Music Assistant from the Home Assistant sidebar or signs in with
Home Assistant. Home Assistant 2026.8 matches playback to a Music Assistant user
by name; 2026.9 and newer use the link. Successful search, library, and
playback results include a `user_scope` field and a `User scope:` line: `user`
means the result came from the person's own account, `user_or_shared` means
Home Assistant asked for the person but Music Assistant falls back to its
shared default account when the person has no linked account, and `shared`
explains why the shared account was used, including when the Music Assistant
server a search or playback used is older than 2.11. Voice satellites and external MCP clients usually
carry no Home Assistant user, so they get the shared view. If Music Assistant
refuses the personal library read, for example because the linked account may
not read the library or Home Assistant's Music Assistant account may not act
for other users, the tool returns an error instead of the shared view.

Moving a queue with `transfer_music_assistant_queue` stops and clears the
source queue, so a non-administrator must name a `source_media_player` they
are allowed to control. Without a named source, Home Assistant picks any
playing queue, so only administrators may leave it out. The generic
`perform_action` tool calls Home Assistant's action directly and does not add
this check.

Music Assistant does not let Home Assistant change favorites or read recently
played items on behalf of another user, so those stay with the shared account.

## Image Tools

Image tools depend on provider and source support.

| Tool | Purpose |
| --- | --- |
| `analyze_image` | Ask the active multimodal model about a camera snapshot, image entity, URL, or local image |
| `get_image` | Return an image as an MCP image content block |
| `generate_image` | Generate an image when the active provider exposes compatible image generation |

Only use these when the provider and client can support the requested image
workflow.
OpenAI profiles select a separate image model and Image Generation API in the
provider settings. Custom endpoints default to the Images API independently
of their conversation transport; Responses image generation requires an
explicit selection. Other compatible providers retain their profile model
and Images API route.
The conversation entity exposes `image_model` and `image_model_available: true`
when its loaded provider has an image route. Providers without an image route
expose `image_model_available: false`. These attributes describe configured
routing, not verified endpoint or model support or a successful API call.
The Responses image tool and official GPT Image models do not accept `style`.

## External Custom Tools

External custom tools are user-provided Python packages under:

```text
<home-assistant-config>/mcp-assist-tools
```

They are disabled by default and should only be enabled for packages you trust.
See [External Custom Tools](custom-tools.md).

## Tool Selection Tips

- Use `discover_entities` before `perform_action` unless the entity ID is known
  and unambiguous.
- Use `get_entity_details` when exact state or attributes matter.
- Use device tools when the user refers to physical hardware rather than one
  entity.
- Use Home Assistant-native reads before web search for local data.
- Keep optional tool families disabled unless a profile needs them.
