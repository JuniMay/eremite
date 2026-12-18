# Codex

## Setup

[Start Eremite](../README.md#quick-start) with a chat model. In
**Settings → Clients**, choose the model and a Codex home, then click
**Set up**. The app offers `~/.codex-eremite` for a new home. It can
update a home that already uses the Eremite provider. See
[app settings](app.md#settings) for what the app writes.

Use the displayed `codex-eremite` shell function to launch Codex with
that home. **Add to shell profile** installs the function in your shell's
startup file. The function reads the key from the configured file when
one is set.

### Manual setup

In the active Codex home's `config.toml`, set the provider and a served
chat model ID. Adjust **both** URLs if the server address changes.
Keep the key in `EREMITE_API_KEY` in the launching environment.
See [authentication](server.md#authentication).

```toml
model_provider = "eremite"
model = "deepseek-v4.1-flash"
web_search = "disabled"

[model_providers.eremite]
name = "eremite"
base_url = "http://127.0.0.1:8000/v1"
env_key = "EREMITE_API_KEY"
wire_api = "responses"
model_catalog_url = "http://127.0.0.1:8000/v1/codex/models"
```

For optional tools, merge these entries into the existing tables. Put
top-level keys before the first table. Enable only the tools you use.

| Tool | Top level | `[model_providers.eremite]` | `[features]` |
| --- | --- | --- | --- |
| [Web search](#web-search) | `web_search = "live"` | `supports_standalone_web_search = true` | `standalone_web_search = true` |
| [Image generation](#image-generation) | — | `http_headers = { "x-openai-actor-authorization" = "eremite" }` | `image_generation = true` |

## Model catalog

`GET /v1/codex/models` advertises served chat models. Each entry supplies
the served context length, reasoning levels, instructions, parallel tool
support and freeform `apply_patch`. The [catalog implementation](../server/src/codex/mod.rs)
defines the levels offered to Codex. The [server](server.md#sampling-and-reasoning)
also accepts some aliases in direct API requests.

Codex sends the conversation to `POST /v1/responses`. Keep the full
history in `input` so the server can reuse its [cached prefix](server.md#sessions).
The response can include `reasoning_text` items. The server translates
Codex's `apply_patch` calls between the model's function format and
`custom_tool_call` items. Use standalone search for web access.

For changes to the bundled instructions, follow the
[prompt maintenance guide](../server/assets/codex/README.md).

## Image generation

Serve a MiniMax-H3-Image model and enable the image tool. The actor
header lets Codex offer `image_gen`. The server still requires its API key.
Codex uses the [image endpoints](server.md#image-models) with the
`gpt-image-2` alias, so serve a single image model for this setup.

For exact dimensions, seeds, masks, multiple outputs and format options,
use the [image-generation skill and client](../skills/README.md#install).
Install them in the Codex home you launch.

## Web search

Live search sends queries to search providers through SearXNG and
fetches public pages from the Mac. Leave web search disabled to avoid
these requests.

Install the local service from the repository root. The
[installer](../scripts/setup-searxng.sh) needs Git and Python 3.10 or
later and downloads about 100 MB.

```sh
scripts/setup-searxng.sh
```

An optional folder argument selects another installation. Set
`searxng_dir` to match. Eremite starts SearXNG on demand over a Unix
socket and stops it after inactivity or at shutdown. See
[search settings](server.md#search-settings) for paths and timeouts.

### Commands and access

Codex's standalone `web.run` tool calls `POST /v1/alpha/search`.
The server supports `search_query`, `open`, `click`, `find` and `time`.
It returns numbered lines, links and source references. Unsupported
commands report that they are unavailable.

- Live and indexed access allow searches and page fetches. Cached mode
  can read retained references without fetching new pages.
- Fetches follow up to five redirects, limit pages to 5 MiB and refuse
  loopback, private, link-local and other non-public addresses at each
  step. Domain filters constrain searches and fetches.
- Set `search_ranking_model` to a served [decision model](server.md#decision-models)
  to rerank the first 20 results by relevance. If ranking fails or
  times out, Eremite keeps the search engine's order.

### Sessions and storage

Page references stay in memory, up to 400 per session. They expire
after inactivity and disappear on restart. Reopen the URL when a
reference expires.

Turn counters persist separately so a resumed chat or fork can keep
using distinct source IDs. Only one server can own `search_dir`. To
move it, stop the server and copy the **whole directory**, including
any journal files. Restoring an older copy can reuse reference IDs.
Without persistent counters a restart can have the same effect.

For startup failures and missing tools, use the
[troubleshooting guide](../.agents/skills/eremite-troubleshooting/SKILL.md#codex-tools).
