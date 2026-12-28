# Server

[Start](#start-the-server) / [Settings](#settings) / [Requests](#requests) /
[Status](#status) / [Memory](#memory) / [Sessions](#sessions) /
[Scheduling](#scheduling) / [Codex](codex.md#setup)

## Start the server

Build with `make server` from the repository root. Eremite reads
`~/.eremite/server.json` and the adjacent `models.json` at startup.
Restart after edits. Use `build/eremite-server --config FILE` to choose
another settings file. The model list always lives beside it.

### Authentication

`GET /health` and `GET /v1/health` are public. A healthy server returns
`{"status":"ok"}`. All other routes require `Authorization: Bearer KEY`
or `x-api-key: KEY`. Keep the default loopback address for local use.
The server uses plain HTTP.

Use a private key of 16–256 bytes. The server reads `api_key_file` when
configured, otherwise `EREMITE_API_KEY`. To create a key for a new
setup, run the following once. It refuses to overwrite an existing key.

```sh
mkdir -p "$HOME/.eremite"
(
  umask 077
  set -C
  openssl rand -hex 16 > "$HOME/.eremite/api-key"
)
```

### Configuration files

In **server.json**, set the port and the full path to the key. Replace
the example path with the absolute path to your key file.

```json
{"port": 8000, "api_key_file": "/path/to/.eremite/api-key"}
```

**models.json** contains only a nonempty `models` array. Replace the
example directory with your local checkpoint.

```json
{
  "models": [
    {"model": "/path/to/DeepSeek-V4.1-Flash-1214", "draft": 5}
  ]
}
```

### First request

Run `build/eremite-server`. From another terminal, list the served
models, then use one of the returned IDs. This example uses the key
file above and passes the header to curl on standard input.

```sh
base=http://127.0.0.1:8000/v1
eremite_auth() {
  printf 'Authorization: Bearer %s\n' "$(cat "$HOME/.eremite/api-key")"
}
eremite_auth | curl -fsS -H @- "$base/models"
eremite_auth | curl -fsS -H @- "$base/chat/completions" --json '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "What is a binary tree?"}]
}'
```

## Settings

Use [server settings](#server-settings) at the top level of `server.json`.
[Model settings](#model-settings) go in individual `models.json` entries.
The [configuration parser](../server/src/config.rs) checks keys and
ranges. `GET /v1/status` lists the keys accepted by each served model.

### Server settings

Memory and disk budgets use GiB. Durations use seconds.

| Key | Default | Purpose |
| --- | --- | --- |
| `port` | Required | Listening port, 0–65,535. |
| `host` | `127.0.0.1` | IPv4 address or `localhost`. Keep loopback for local use. |
| `api_key_file` | Unset | Read the key from this file. See [authentication](#authentication). |
| `memory` | 0 | Total model ceiling, including state. Zero adapts to available RAM. |
| `reserve` | 10 | Leave this much available for other processes (2–1,024). |
| `idle_unload` | 600 | Unload idle weights and experts. Zero disables unloading. |
| `max_waiting_requests` | 16 | Queue capacity per model. Overflow returns 429. |
| `gpu_timeout` | 60 | Maximum GPU wait before the server exits. |
| `http_timeout` | 60 | Maximum wait for headers, each body read or a stalled write. |
| `keepalive` | 15 | Interval between stream comments before the first token. |
| `progress_log` | 10 | Decode progress interval. Zero disables progress lines. |
| `video_encode_timeout` | 120 | MP4 encoding timeout. |
| `media_track_timeout` | 30 | Audio and video track discovery timeout. |
| `video_dir` | `~/.eremite/videos` | Completed MP4s and job metadata. |
| `state_disk` | 32 | Limit for saved sessions. Zero disables disk state. |
| `state_dir` | `~/.eremite/states` | Saved session directory. |
| `state_disk_tokens` | 8,192 | Disk checkpoint interval and minimum unshared tokens for saving on eviction. |
| `snapshot_prefill` | `false` | Capture prompt-end logits and branch snapshots. |
| `snapshot_interval` | 8,192 | Positions between snapshots, 1–1,048,576 or `"off"`. |

#### Search settings

For installation, access rules and moving saved counters, see
[Codex web search](codex.md#web-search).

| Key | Default | Purpose |
| --- | --- | --- |
| `searxng_dir` | `~/.eremite/searxng` | Local installation. |
| `searxng_socket` | `eremite.sock` in `searxng_dir` | Unix socket. |
| `search_dir` | `~/.eremite/web-search` | Persistent turn counters. Memory only without `HOME` or an explicit folder. |
| `search_timeout` | 30 | Timeout per fetch, search, health check or SearXNG start. |
| `searxng_idle` | 600 | Stop SearXNG after this much inactivity. |
| `search_session_idle` | 7,200 | Expire cached page references after this much inactivity. |
| `search_ranking_model` | Unset | Served decision model ID for reranking. Otherwise keep SearXNG order. |

#### Monitoring

The server runs without a terminal interface. Monitor it through the
desktop app or HTTP. Status reports use a five-second current window,
a one-minute recent window and one minute of chart history. Expert maps
retain the last 12 tokens per request. The server ignores the seven
retired terminal settings in older configuration files. Other unknown
keys still cause an error.

### Model settings

Every model accepts the first five keys. The model directory determines
the family. A server process can load one checkpoint per family.

| Key | Default | Purpose |
| --- | --- | --- |
| `model` | Required | Local checkpoint directory. |
| `id` | [Family default](#model-specific-defaults) | Name used in requests. |
| `ctx` | [Family default](#model-specific-defaults) | Context in tokens within the checkpoint limit. |
| `memory` | 0 | Additional per-model ceiling. Zero leaves the shared limit in effect. |
| `idle_unload` | Inherit | Override the server idle timeout. |

Chat and transcription models also accept the following keys. Support
varies by model. Prefill processes the prompt. The key/value (KV) cache
stores attention data for earlier tokens so the model can reuse it.

| Key | Default | Purpose |
| --- | --- | --- |
| `draft` | 0 | Maximum tokens the model’s draft head can propose in one step. Zero disables it. |
| `lookup` | [Family default](#model-specific-defaults) | Maximum tokens proposed by copying earlier context, 1–15 or `"off"`. |
| `experts` | Native | DeepSeek only. Path to a [GGUF file or its first shard](#deepseek-gguf-experts). Keep the native checkpoint. |
| `ced` | `"off"` | DeepSeek only. Approximate prefill with 128–1,048,576 replay tokens plus rewind margin. |
| `fp8_kv` | `false` | Approximate KV storage using about half the BF16 space. Currently supported by Qwen4. |
| `max_cached_states` | 256 | Maximum states retained in RAM for this model. |
| `snapshot_prefill` | Inherit | Override prompt and branch snapshots. |
| `snapshot_interval` | Inherit | Override the periodic snapshot interval. |
| `state_tag` | Automatic | Use the same [cache tag](#sessions) to share compatible saved rows across checkpoints or expert files. |

#### Qwen4 checkpoints

Set `model` to the local directory of either `Qwen/Qwen4-35B-A3B-FP8`
or `nvidia/Qwen4-35B-A3B-NVFP4`. Both use the default request ID
`qwen4-35b-a3b`. The checkpoint selects the expert kernels automatically.
The `fp8_kv` setting controls the attention cache independently.

For NVIDIA's ModelOpt export, the engine streams packed four-bit expert
weights and their FP8 scales together. It quantizes routed activations
in groups of 16 using the checkpoint's calibration. The vision encoder,
shared experts and draft head use BF16. Both formats stream the FP8
n-gram embedding table from disk.

At an 8 GiB model budget, NVFP4 with drafting enabled can process long
prompts in much smaller chunks and produce different text from plain
decoding with the same seed. With lookup also enabled, a verification
pass can run out of memory after prefill succeeds. In the three workloads
tested at 16 and 28 GiB, both speculative modes matched plain decoding.

#### MiniMax settings

Use the [catalog](../scripts/models.json) to identify the matching
safetensors files. The first three keys are required for image and video.

| Key | Default | Purpose |
| --- | --- | --- |
| `text_encoder` | Required | Text and vision encoder. |
| `dit` | Required | Diffusion transformer for the chosen task. |
| `vae` | Required | Image or video autoencoder. |
| `default_size` | `2048x2048` | Image only. Canvas for text-to-image with automatic sizing. |
| `audio_vae` | Required for video | Stereo audio autoencoder. |
| `variant` | `"fl2va"` | Video task. Use `"ref2va"` for reference media. |
| `steps` | 20 | Video denoising steps, 1–100. |
| `shift_video` | 12 | Positive video shift. |
| `shift_audio` | 3 | Positive audio shift. |
| `lora` | Unset | Optional video adapter file. |
| `lora_strength` | 1 | Positive adapter multiplier. |

### Model-specific defaults

| Default ID | Context | Maximum draft | Default lookup |
| --- | ---: | ---: | ---: |
| `deepseek-v4.1-flash` | Up to 1,048,576 | 5 | 15 |
| `qwen4-35b-a3b` | Up to 1,048,576 | 8 | 15 |
| `nemotron-3.5-transcribe` | 65,536 | 8 | Off |
| d1 folder name, lowercased | Checkpoint limit | — | — |
| `minimax-h3-image` | 4,096 | — | — |
| `minimax-h3-video` | 4,096 | — | — |

These are server defaults. The [standalone CLI](../core/src/bin/eremite/args.rs)
starts with lookup off. Use `--lookup 15` to match the chat server.
Run `build/eremite --help` for the CLI defaults and model-specific options.

## Requests

Use the `id` from `GET /v1/models` as the request's `model`. IDs ignore
ASCII case. A missing or unknown ID returns 404. See the
[image alias](#image-models) for the one exception.

The default request body limit is 32 MiB, including encoded images and
conversation history. The upload endpoints below have larger limits.
[HTTP routing](../server/src/main.rs) and the
[request limits](../server/src/http.rs) define the accepted paths and sizes.

### Chat and Responses

| Route | Input | Output limit |
| --- | --- | --- |
| `POST /v1/chat/completions` | `messages` | `max_completion_tokens`, otherwise `max_tokens` |
| `POST /v1/responses` | Full conversation in `input` | `max_output_tokens` |

The default output limit is 262,144 tokens, bounded by remaining context.
Use `stream: true` for server-sent events. Send the conversation on each
turn. The server reuses matching prefixes but does not store Responses
objects. Omit `previous_response_id`, `conversation` and `item_reference`.
They cannot restore history and may return 400.

#### Sampling and reasoning

Each request controls sampling. Use `reasoning_effort` in Chat Completions
or `reasoning.effort` in Responses. The default effort is high.
Temperature zero selects the most likely token. Set `seed` for repeatable
draws. The [sampling parser](../server/src/chat/mod.rs) validates overrides.

| Model and mode | Temperature | `top_p` | `top_k` | Presence penalty |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 1 | 1 | 0 (all) | 0 |
| Qwen4, thinking on | 1 | 0.95 | 20 | 0 |
| Qwen4, thinking off | 0.7 | 0.80 | 20 | 1.5 |

- **DeepSeek** maps `none` to off, `minimal` and `low` to 50, `medium`,
  `high` and `xhigh` to 75, and `ultra` and `max` to 100. Chat also
  accepts `thinking` as a boolean or an object with `type` set to
  `enabled` or `disabled`. It overrides whether thinking runs.
- **Qwen4** accepts `off`, `low`, `high` and `xhigh`. Responses also
  accepts `none` for off. Set `enable_thinking` and `preserve_thinking`
  directly or in `chat_template_kwargs`. Conflicting thinking and effort
  settings return 400. The default for `preserve_thinking` is true.

Send images as base64 data URLs in `image_url` or `input_image` parts.
Qwen4 also accepts `video_url` and `input_video`. For the model catalog,
tools and `POST /v1/alpha/search`, see [Codex](codex.md).

### Decision models

`POST /v1/decisions` takes a d1 model, `input` and 1–400 `questions`.
Each question has `instructions`, an optional `name` and a `type`.
Answers follow input order.

| Type | Parameters | Result |
| --- | --- | --- |
| `predicate` | Yes/no question | Probability of yes |
| `choice` | 2–255 `choices` with string or boolean `value` | Best choice, confidence and probabilities |
| `score` | 2–10 `levels` with `label` | Weighted score, confidence and probabilities |

Choices and levels may include descriptions. Input may be text or a
list of messages and tool items, including user images. The model
processes questions in sets (16 for d1-2B). Usage counts the text and
images read in every pass. See the [decision parser](../server/src/decision/api.rs).

### Image models

MiniMax-H3-Image returns base64 images in `data[].b64_json`.
`gpt-image-2` aliases the only served image model when exactly one is
available.

| Route | Body |
| --- | --- |
| `POST /v1/images/generations` | JSON with `model` and `prompt` |
| `POST /v1/images/edits` | JSON or multipart, up to 128 MiB, with 1–16 input images |

- Use `images` with base64 `image_url` objects in JSON or upload
  `image` or `image[]` files in order. Remote URLs and file IDs are
  unsupported. Prompts truncate at 4,096 tokens.
- `size` accepts `WIDTHxHEIGHT` or `auto`. Automatic sizing uses
  `default_size` for generation and the first image for edits, reduced
  to fit when needed. Each dimension is 1–8,192. Across `n` outputs
  (1–16), the limit is 33,554,432 pixels. A smaller output can use a
  larger generation canvas. Set `min_generation_area` to 1024 to disable
  automatic enlargement.
- An optional `mask` must match the first image. Transparent pixels
  accept changes and opaque pixels preserve the original. The server
  composites after generation. Keep `size` automatic or equal to the
  first image when masking.
- Choose PNG (default), JPEG or WebP with `output_format`. JPEG and
  WebP accept `output_compression` from 0 to 100. Transparent backgrounds
  require PNG or WebP. Eremite removes a green background, which can
  damage green subjects and fine edges. A missing green border can
  cause a 503. GIF is unsupported.
- `stream: true` sends partial and completed events. Set `partial_images`
  to 0–3. Each preview costs an extra decode. See the
  [image options](../server/src/image/mod.rs) for validation and errors.

A request exceeding the configured memory ceiling returns 400. A request
that could fit but lacks memory now returns 503.

### Video models

MiniMax-H3 Video produces MP4 with 24 fps H.264 video and 32 kHz stereo
AAC audio. Completed clips and metadata persist in `video_dir`.

| Route | Operation |
| --- | --- |
| `POST /v1/videos` | Queue a job with `model` and `prompt` as JSON or multipart, up to 256 MiB. |
| `GET /v1/videos` | List jobs with `after`, `order` and `limit` (1–100, default 20). |
| `GET /v1/videos/{id}` | Check status, progress, dimensions, timing or error. |
| `GET /v1/videos/{id}/content` | Download a completed MP4. An unfinished job returns 409. |
| `DELETE /v1/videos/{id}` | Cancel active work and remove the job's metadata and MP4. |

Use `seconds` (1–15, default 5) or `frames` (1–362), never both. The
encoder aligns the frame count to its supported grid. `size` accepts
`auto` or a canvas up to 2,048 per side and 2,359,296 pixels. The
model rounds dimensions to multiples of 32. Request `steps` (also
`num_inference_steps`), `shift_video` and `shift_audio` override the
[model settings](#minimax-settings). Prompts truncate at 4,096 tokens.

- `fl2va` accepts `first_frame` and `last_frame`.
- `ref2va` accepts up to nine `ref_images`, three `ref_videos` and
  three `ref_audios`, at most 12 in total. Use `ref_video_audios` for
  matching soundtracks. Number prompt references in upload order.
- `input_reference` supplies the first frame or the first reference
  image, depending on the variant.

See the [video request parser](../server/src/video/mod.rs) and
[media skills](../skills/README.md) for field handling and clients.

### Audio transcription models

Send `multipart/form-data` with `model` and `file`. The request limit
is 256 MiB. Nemotron accepts up to one hour of audio in formats that
macOS can decode. It resamples to 16 kHz mono.

| Route | Operation |
| --- | --- |
| `POST /v1/audio/transcriptions` | Transcribe speech. Optional `language` specifies the language. |
| `POST /v1/audio/translations` | Translate speech to English. Omit `language`. |

Use `prompt` for vocabulary hints. The default temperature is zero.
`response_format` accepts `json` (default), `text`, `verbose_json`, `srt`
or `vtt`. Streaming requires JSON. Subtitles and explicit timestamps
require `model-ctc-bf16.safetensors`. For transcription, request
`timestamp_granularities[]` of `word`, `segment` or both with verbose JSON.
Drafting requires `model-mtp-fp8.safetensors`. See the
[audio request parser](../server/src/audio/mod.rs).

## Status

| Route | What to inspect |
| --- | --- |
| `GET /v1/models` | Served IDs and context lengths. Weights can load on first use. |
| `GET /v1/codex/models` | Chat models and their [Codex metadata](codex.md#model-catalog). |
| `GET /v1/status` | Server start time, sampling windows, control state and each model's settings, draft limit and live status. |
| `GET /v1/models/{id}` | Load errors, phase, running and queued requests, sessions, memory, totals and speculation. |
| `GET /v1/log` | Recent lines in time order. Pass `?after=N` with the previous `logged` count to read new lines. |

### Throughput

Each model's `status.throughput` gives rates since startup. A missing
denominator gives `null`. For one request, take idle readings before
and after it. Subtract the counters first, then divide. The desktop
and server share the [rate calculations](../core/src/view/samples.rs).

| Rate | Numerator | Denominator |
| --- | --- | --- |
| `prefill_tokens_per_second` | `totals.prefilled_tokens` | `timing.prefill_seconds` |
| `decode_tokens_per_second` | Generated tokens, including reasoning and a sampled stop token | `timing.decode_seconds` |
| `target_expert_mb_per_token` | `engine_counters.decode_read_bytes` divided by 1,000,000 | Generated tokens |
| `read_wait_ms_per_token` | `model_decode.read_wait_seconds` times 1,000 | Generated tokens |
| `expert_gb_per_second` | `engine_counters.expert_read_bytes` divided by 1,000,000,000 | `timing.active_seconds` |
| `target_gpu_fraction` | `model_decode.main_queue_gpu_seconds` | `model_decode.seconds` |

**Prefill** counts uncached tokens through all layers. Live prompts
report completed chunks. A fully reused prompt adds no prefill time.
**Decode** runs from prefill completion through generation end, including
drafting and sampling. Add `requests[].generated_tokens` to
`totals.generated_tokens` for live progress. Each decoding request also
reports its own `decode_seconds`. Target calls can verify rejected rows,
so `model_decode.computed_rows` can differ from generated tokens.

`timing` counts overlapping requests once per phase. `active_seconds`
counts mixed prefill and decode once. `server_timing` covers text
requests across all models. Use one copy for the whole server.
`totals.prefill_seconds` sums individual prompt durations.

**Acceptance** divides accepted by offered tokens separately for drafts
and lookup in `speculation`. **Expert reads** count payload bytes in the
phase that started the transfer. They exclude other disk traffic.
`engine_counters.decode_expert_sources` counts selections in order of
resident, prefetched in time, late, substituted and on demand.
`expert_ready_fraction` includes the first two. `expert_hit_fraction`
also includes late prefetches. Several selections can share one read.
GPU work and read waits can overlap.

### Control

Use `GET /v1/control` to check `state`, `operation_id`, configured and
effective limits in bytes, retained memory and any error.

1. To temporarily release memory, send `POST /v1/control/yield` with
   `{"operation_id":"render-1","memory_gib":0}`. Zero requests the minimum.
   A positive value sets a ceiling up to the configured limit.
2. A 202 means the operation is pending. Poll until `yielded` or an
   error. The worker changes limits between engine calls.
3. Send `POST /v1/control/resume` with `{"operation_id":"render-1"}` and
   wait for `running`. Reuse the ID for retries and give the next
   operation a new ID. A conflicting owner or limit returns 409.

`POST /v1/control/stop` starts graceful shutdown and returns 202.
Allow the server to finish saving idle states and exit before restarting.

## Memory

The **memory budget** is the maximum RAM Eremite may commit to all
models combined. It includes weights, cached experts, workspace and
session state. A model's own `memory` setting can impose a tighter limit
within that total. Server overhead can put the process footprint above
the model budget.

For example, with `memory` set to 80 and `reserve` to 2, models can use up
to 80 GiB while Eremite aims to leave 2 GiB available to other processes.
The reserve applies to system memory. It does not reduce the configured
80 GiB ceiling to 78 GiB. If less RAM is available, the cache shrinks.
With `memory` set to 0, available memory and the reserve still constrain
growth.

In [model status](#status), `memory_gib` is the configured shared budget.
`model_memory_budget` reports the current limit, allocations, committed
memory including model minimums, and peak commitment in bytes.

- **Guard pool.** While idle, Eremite holds spare capacity in releasable
  memory to limit file-cache growth. As other processes need RAM, it yields
  the guard first, then releases less useful experts. Pressure,
  compression and swap activity restrain regrowth.
- **GPU residency.** Metal mappings have a separate limit. Unmapping
  an expert leaves its weights in RAM. The next use can map them again
  without reading the SSD.
- **State and experts.** A new session can shrink the expert cache down
  to the minimum required for prefill. The server can then evict idle
  sessions, starting with the least recently used.

### DeepSeek MXFP4 expert scales

With native weights and enough room, Eremite packs expert scales in RAM
and restores the original scale bytes before use. Flash-1214 needs about
2.53 GiB without drafting or 2.92 GiB with drafting, plus 405 MiB per
additional active pass. The workspace counts against the budget.
If packing cannot fit, the engine reads scales with the weights.
The [scale format](../core/src/model/deepseek/scales.rs) leaves the
checkpoint unchanged. GGUF experts use their own formats.

### DeepSeek GGUF experts

Use a matching Flash-1214 GGUF set with the native checkpoint. Supply
the checkpoint directory as `model` and the GGUF file as `experts`.
The CLI equivalent is `-m "$MODEL" --experts "$GGUF"`. Omit the override
to restore native MXFP4 routing weights.

Applications that call the engine directly must rebuild against ABI 22.
The DeepSeek configuration now carries the optional `experts` path.

For a split set, keep the numbered files together. Eremite recognizes
the `-00001-of-00005.gguf` naming pattern and opens readable siblings.
It needs all gate, up and down matrices for all 40 backbone layers.
Each layer's gate and up matrices must use the same format. The down
matrix may use another. A compatible Q6_K `output.weight` also replaces
the output head. Other weights, including Engram and the draft stages,
come from the native checkpoint. A shard with only unused tensors is
optional. A missing head leaves the native head in use.

The server checks the directory, matrix formats and shapes before it
loads the model. It cannot verify that two weight sets came from the
same revision. Keep all files in place and unchanged while the server
is running. Validation and loading open them separately.

The Unsloth `UD-IQ1_M` and `UD-Q2_K_XL` names describe mixtures of formats.
The loader supports Q2_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S and MXFP4 expert matrices. Quantization can change the
generated text. Choose the [saved state policy](#sessions) before
switching expert sets.

## Sessions

The cache reuses matching prompt prefixes. Branches can share KV pages
until a write. Snapshots support branching and are independent of
periodic disk checkpoints. With disk state enabled, the server writes
new token ranges incrementally and can restore saved sessions after a
restart. Session state can contain private text. Protect the state folder
and API key.

**Reuse across quantizations can change the answer.** Set the same
`state_tag` in each variant's `models.json` entry to share a group.
For example, use `"state_tag": "qwen4-35b-a3b"` for both FP8 and NVFP4.
Load one checkpoint per family at a time. Tags are case-sensitive and
limited to 256 bytes. Use distinct tags to keep groups apart.

Omit `state_tag` for automatic naming. The server uses the checkpoint
folder name and the selected expert variant, independent of the serving ID.
It removes GGUF shard numbering. The standard Flash-1214 names are
`deepseek-v4.1-flash-1214-mxfp4`, `deepseek-v4.1-flash-1214-iq1_m` and
`deepseek-v4.1-flash-1214-q2_k_xl`. When another checkpoint or expert
path already uses an automatic name, the server skips that source's
saved states and reports the collision. Set the tag explicitly to opt in.
If you replace weights in place, use a fresh tag to isolate the new revision.

The server rejects the obsolete `state_sharing` option. Remove both
`state_sharing` and `state_tag` to return to automatic naming, or remove
only `state_sharing` to keep an intentional shared tag. No conversion runs.

Reuse requires a matching group, model family, token ID mapping and row
layout. The server compares a checksum of the ID-to-byte mapping. It reads
no weight samples to name the cache. An index checksum detects damaged data.

Proposal counts affect scheduling. They do not name a cache. On DeepSeek
the rolling window includes room to rewind by the largest of 8, draft and
lookup. Turning drafts off also removes draft buffers. When the rolling
layout changes, the server can replay tokens from compatible rows. A change
to the row format, such as switching between BF16 and FP8 KV on Qwen4,
requires a cold prefill. The server also replays when changing weight sources
on a model that supports reconstruction. This avoids returning stored
next-token scores from the previous source.

Version 3 indexes include the model ID, checkpoint and expert paths, context
limit, tag, tokenizer checksum and layout. Treat the folder as private.
Version 2 indexes and older indexes marked `separate` stay available for
offline viewing. The active store leaves their data in place and excludes
it from the eviction budget. When the store reaches its limit, it evicts
active entries that no configured model can use first.

Model status includes `saved_id` for a disk-backed session. It identifies
the stored state within the reported state directory across restarts.
Use the session number and `place` from model status. Unload and delete
return 202. Check the log for the outcome. Active sessions stay in use.

| Route | Effect |
| --- | --- |
| `GET /v1/models/{id}/sessions/{session}` | Read session messages, text, tags and token ranges from memory or disk. |
| `POST /v1/models/{id}/sessions/{session}/unload` | Save to SSD and release RAM. The state stays in RAM if saving is disabled, ineligible or fails. |
| `DELETE /v1/models/{id}/sessions/{session}` | Drop a memory state without saving it. An existing disk copy survives. For a disk-only session, delete its saved state and unshared parts. |

## Scheduling

**Prefill.** DeepSeek can skip work that cannot affect the final prompt
or a saved prefix. With exact routing, filtered read-ahead changes which
experts load early. The router still decides which experts run. Native
FP4 state packing preserves the quantized KV values exactly. Processing
the same tokens by prefill and incremental decoding can round differently.

**Speculation.** The target verifies proposals and commits only the
accepted prefix. Wider passes can improve throughput while increasing
the time between streamed chunks. DeepSeek grows the lookup window on
consecutive full acceptances and resets it on a rejection or a new match.
Native DeepSeek with exact routing and unfiltered sampling can preview
drafts using a copy of the random state. Only target draws advance the
request sampler. See the [draft policy](../core/src/model/abi.rs).

**Concurrency.** Short branches with a common prefix can prefill together
while a request decodes. Memory and available expert slots bound overlap.
When distinct models run together the scheduler balances measured GPU
time across them. A single active model can use the full GPU. Image and
video encoding can continue off the GPU.
