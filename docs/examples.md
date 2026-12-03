# Usage Examples

These examples show the kind of requests MCP Assist is designed to handle and
the tools it may use behind the scenes. Exact tool calls vary by model,
configuration, exposed entities, and installed integrations.

## Statistic Questions

User:

```text
How much energy was used in the last hour compared with the hour before?
```

After discovering an exposed statistic-capable entity, the assistant can call:

```json
{
  "entity_id": "sensor.example_energy",
  "period": "last_hour",
  "metric": "change",
  "bucket": "auto",
  "compare_previous": true,
  "limit": 12
}
```

The tool uses native five-minute statistics and returns the current and previous
equal-length intervals. The assistant checks `available`, per-metric coverage,
and `comparison.comparable` before quoting differences. Missing short-term data
does not mean zero consumption. A capped bucket list does not cap the summary.
When the current time falls between source boundaries, the comparison covers
equally sized effective windows of complete source buckets. Report the returned
effective interval and excluded boundary fragments rather than claiming exact
totals for the full requested hour.

For "What was average daily consumption last month?", use
`period: "last_month"`, `metric: "change"`, and `bucket: "day"`; read
`summary.average_per_complete_day` together with `complete_day_count` and source
coverage. Averages include only fully covered local calendar days. Explain gaps
or source-reported estimates instead of presenting the result as complete proof.
For "What was the lowest temperature yesterday?", select `metric: "min"` on a
discovered temperature statistic entity.

## Basic Control

User:

```text
Turn on the kitchen lights.
```

Typical flow:

1. `discover_entities` finds exposed kitchen light entities.
2. `perform_action` calls the appropriate Home Assistant action.
3. The assistant reports the result.

## Basic Read

User:

```text
What is the temperature in the living room?
```

Typical flow:

1. `discover_entities` searches for living-room temperature sensors.
2. `get_entity_details` reads the exact state and unit.
3. The assistant answers with the current value.

## Multi-Turn Conversation

User:

```text
What lights are on?
```

Assistant:

```text
The kitchen and living room lights are on.
```

User:

```text
Turn off the kitchen one.
```

Typical flow:

1. The assistant keeps enough conversation state to understand "the kitchen
   one."
2. `perform_action` turns off the kitchen light.
3. `set_conversation_state` may mark whether a follow-up is expected.

## Leak Check

User:

```text
Do we have a leak?
```

Typical flow:

1. `get_index` shows that moisture sensors and water-flow sensors exist.
2. `discover_entities` searches for moisture or leak sensors.
3. `discover_entities` searches for water-flow entities if relevant.
4. `get_entity_details` reads each candidate.
5. The assistant summarizes what is wet, dry, or flowing.

Follow-up:

```text
Turn off the water main.
```

Typical flow:

1. `discover_entities` finds the water-main shutoff entity.
2. `perform_action` turns it off.
3. The assistant reports whether Home Assistant confirmed the action.

## History Questions

User:

```text
When was the front door last opened?
```

Typical flow:

1. `discover_entities` finds the front-door contact sensor.
2. `get_entity_history` with `mode: "last_event"` checks recorder history.
3. The assistant reports the timestamp in a useful form.

Other examples:

- "How many times was the garage door opened today?"
- "How long has the basement deadbolt been locked?"
- "What was the thermostat set to last night?"

## Maintenance Status

After enabling **Maintenance Status** in shared tool settings and exposing the
relevant entities, ask:

```text
Which exposed devices have low batteries or report problems?
Are any exposed entities unavailable or waiting for an update?
```

The assistant can call `get_maintenance_status` with `category: batteries` and
`battery_threshold: 30`, or `category: all` for the combined signals. For a longer
result, use `next_offset` to read the next page. No matching signals does not
mean the whole home is healthy; unexposed entities and repair issues are outside
this tool's scope. The tool reports status and never installs updates or repairs
devices.

## Weather Forecast

User:

```text
What will the weather be here tomorrow?
```

Typical flow:

1. `discover_entities` or the weather helper finds an exposed `weather.`
   entity.
2. `get_weather_forecast` asks Home Assistant for a supported forecast type.
3. The assistant summarizes the forecast.

If you have several weather entities, include context:

```text
What is the backyard weather station forecast for tomorrow?
```

## Calendar and Response-Service Reads

User:

```text
What is on the family calendar this afternoon?
```

Typical flow:

1. `discover_entities` finds exposed calendar entities.
2. `get_calendar_events` reads the relevant time range.
3. The assistant summarizes matching events.

## Memory

User:

```text
Remember that I prefer the bedroom thermostat at 68 degrees.
```

Typical flow:

1. `list_memory_categories` can inspect suggested categories if the category is
   unclear.
2. `remember_memory` stores the preference with the configured TTL, usually in
   the `preference` category.
3. Future requests can use `recall_memories` when the preference is relevant.

Other examples:

- "Remember for 14 days that the dog gets medicine with dinner."
- "Remember that the den lamp is called the reading light."
- "Remember that 72 degrees is normal for the workshop in summer."
- "What do you remember about my coffee preferences?"
- "Forget that reminder about the temporary guest playlist."

Memory is shared across MCP Assist profiles. See
[Security and Privacy](security-and-privacy.md#memory).

## Web Search and URL Reading

User:

```text
Search for the latest Home Assistant release notes.
```

Typical flow:

1. `search` queries the configured provider.
2. `read_url` may open a selected result if URL reading is enabled.
3. The assistant summarizes the relevant information.

For Home Assistant-local information, such as entity state, weather, calendars,
or history, prefer the native Home Assistant tools over web search.

## Google Places and Routes

User:

```text
Is the nearest hardware store open, and how long would it take to get there?
```

Typical flow:

1. `search_google_places` finds matching places and open status.
2. `get_google_route` calculates a traffic-aware ETA from Home Assistant home.
3. The assistant summarizes the best matching place, address, phone, rating,
   open status, and travel time.

Other examples:

- "What is the phone number for Pike Place Market?"
- "How long will it take to drive to the airport right now?"
- "When should I leave home to arrive at dinner by 6:30?"

## Music Assistant

User:

```text
Play Miles Davis in the kitchen.
```

Typical flow:

1. `list_music_assistant_players` or entity discovery resolves the kitchen
   player.
2. `search_music_assistant` finds matching media.
3. `play_music_assistant` starts playback.

Other examples:

- "What is playing in the living room?"
- "Show me albums by The National."
- "Find podcasts about home automation in my Music Assistant library."
- "Show my audiobooks in Music Assistant."
- "Play my dinner playlist downstairs."

## Wikipedia Reference

User:

```text
Search Wikipedia for heat pumps.
```

Typical flow:

1. `search_wikipedia` finds matching Wikipedia article results.
2. The assistant answers from the returned titles, descriptions, and links.

Other examples:

- "Find the Wikipedia page for Ada Lovelace."
- "Look up Home Assistant on Wikipedia."

## Image and Camera Questions

User:

```text
What is in the driveway?
```

Typical flow:

1. `discover_entities` finds an exposed driveway camera if needed.
2. `analyze_image` snapshots or reads the image source.
3. The active multimodal provider answers the image question.

Provider and client support vary for image workflows. See
[Tool Reference](tool-reference.md#image-tools).

## External Custom Tools

External custom tools are useful for installation-specific workflows:

```text
What is the status of the custom pool controller?
```

The exact tool depends on the package you install under
`<home-assistant-config>/mcp-assist-tools`. See
[External Custom Tools](custom-tools.md).


## Leave a Room Out of an Action

On Home Assistant versions that support native exclusions:

```text
Turn off the downstairs lights except the kitchen.
```

Discover the floor and area IDs, then use `perform_action` with a floor target
and `target.exclude.area_id` for the kitchen. The exclusion is resolved again
on later calls, so newly added kitchen lights remain excluded.

## Voice Timers and Delayed Commands

On Home Assistant 2026.12+, with the Assist Bridge and **Control Home Assistant**
enabled for the profile:

```text
Set a pasta timer for 9 minutes.
Turn off the porch light in 10 minutes.
```

From a voice satellite that supports timers, the assistant uses
`list_assist_tools` and `call_assist_tool` to start a native timer on that
satellite. Delayed commands use Home Assistant's schedule-command tool and later
run the command as a new conversation on the same agent, unless a custom tool
package replaces `schedule_command` with its own scheduler. OpenClaw and Hermes
profiles run tools on their gateway, so they do not get satellite timers or
delayed commands. A profile with device control can also call `perform_action`
with `get_timers` or `add_time` on a `timer_list` entity that is exposed to
Assist.

## Troubleshoot with Home Assistant’s Native API

On Home Assistant 2026.11+, enable the LLM API Bridge, allowlist the registered
`homeassistant` API, and use an authenticated administrator’s Assist session:

```text
Check the system log and help explain why this integration is failing.
```

Use `list_llm_api_tools` to discover the current tools, then call the relevant
read tool. Review proposed actions separately: this API can also call services
and reload integrations. Logs may be sent to your configured model provider.
