# The server

`build/eremite-server` serves the models that its models file lists, with the
settings of its settings file (README.md, Server). This document lists every
setting, and explains how the server handles requests, memory, decision
models, image models, video models and audio transcription models.
`docs/codex.md` describes Codex configuration, the Codex model catalog,
Codex's image tool and Codex's web search.

## Settings

The settings file, `server.json` by default, holds the server-wide settings
in its object:

| Key | Meaning | Default |
| --- | --- | --- |
| `port` | the port to serve on | required |
| `host` | the IPv4 address to serve on, or `localhost` | `127.0.0.1` |
| `api_key_file` | the file that holds the API key | `EREMITE_API_KEY` |
| `memory` | GiB of memory for all models together, their states included; 0: the memory that other programs leave, less `reserve` | 0 |
| `reserve` | GiB of memory kept available to other programs, 2 to 1024 | 10 |
| `state_disk` | GiB on the SSD for states checkpointed during runs, evicted from memory, unloaded, or idle at quit; a prompt that starts like a saved state continues from it; 0: off | 32 |
| `state_dir` | the folder of the saved states | `~/.eremite/states` |
| `state_disk_tokens` | tokens between automatic additive SSD checkpoints during prefill or decoding, and the fewest unshared tokens needed to save a state on eviction or unload | 8192 |
| `snapshot_prefill` | whether a text model takes a prompt-end snapshot (with logits) after every prefill and branch snapshots at fork points | `false` |
| `snapshot_interval` | `off`, or positions between periodic branch snapshots taken whenever a state crosses an interval multiple during prefill or decoding | 8192 |
| `idle_unload` | seconds without requests before a model's weights and experts unload; its states stay; 0: never | 600 |
| `max_waiting_requests` | the most requests that wait for one model; another gets HTTP 429 | 16 |
| `gpu_timeout` | seconds that a wait for the GPU may last before the server ends | 60 |
| `video_encode_timeout` | seconds that MP4 video encoding may wait before timing out | 120 |
| `media_track_timeout` | seconds that audio or video track discovery may wait before timing out | 30 |
| `progress_log` | seconds between a decoding request's progress lines in the log; 0: none | 10 |
| `http_timeout` | seconds that a request's head, each part of its body and a stalled write may take | 60 |
| `keepalive` | seconds between the comment lines of a streamed response that waits for its first token | 15 |
| `searxng_dir` | the folder of eremite's SearXNG, for Codex's web tool | `~/.eremite/searxng` |
| `searxng_socket` | the Unix socket that SearXNG runs on | `eremite.sock` in `searxng_dir` |
| `search_dir` | the folder of the web tool's turn counters | `~/.eremite/web-search` when `HOME` is set, otherwise memory only |
| `video_dir` | the folder where completed video MP4 clips and their metadata sidecars are stored and reloaded at startup | `~/.eremite/videos` |
| `search_timeout` | seconds that each fetch, search and health check of the web tool may take, and SearXNG's start | 30 |
| `searxng_idle` | seconds without a search before SearXNG stops | 600 |
| `search_session_idle` | seconds without a web call before the server discards the session's cached references | 7200 |
| `search_ranking_model` | the `id` of a served decision model that ranks each search query's results | none: SearXNG's order |
| `tui` | `true` shows the terminal UI on stderr's terminal instead of the log: the server's status, its requests, its memory and its log; `q` stops the server, and the log prints on exit | `false` |
| `tui_theme` | the terminal UI's colors: `auto` (by the terminal's background), `light` or `dark` | `auto` |
| `tui_background_answer_wait` | seconds that the terminal UI waits for the terminal to tell its background color | 1 |
| `tui_now_window` | seconds that the terminal UI's "now" figures average | 5 |
| `tui_recent_window` | seconds that its "recent" figures average | 60 |
| `tui_history_window` | seconds that its history charts span, one sample a column | 60 |
| `tui_expert_map_tokens` | the latest tokens of a decoding request whose experts the status keeps, for the expert maps of the terminal UI and the desktop app | 12 |

The models file, `models.json` beside the settings file, holds the models
that the server serves, in a list under `models`, its only key; a list of
models in the settings file is refused. An error in either file names it.
Each entry of the list holds one model's settings:

| Key | Meaning | Default |
| --- | --- | --- |
| `model` | the checkpoint's folder | required |
| `id` | the name that requests give in `model` | DeepSeek: `deepseek-v4.1-flash`; Inkling-2-Mini: `inkling-2-mini`; Qwen4-35B-A3B: `qwen4-35b-a3b`; a d1 model: its folder's name in lower case; MiniMax-H3-Image: `minimax-h3-image`; MiniMax-H3 Video: `minimax-h3-video`; Nemotron-3.5-Transcribe: `nemotron-3.5-transcribe` |
| `experts` | DeepSeek: a GGUF file, or the first shard of a set, whose routed experts replace the checkpoint's | the checkpoint's |
| `text_encoder` | MiniMax-H3: the safetensors file of the Qwen3-VL NVFP4 text and vision encoder | required for MiniMax-H3 image and video models |
| `dit` | MiniMax-H3: the safetensors file of the pruned INT8-ConvRot DiT | required for MiniMax-H3 image and video models |
| `vae` | MiniMax-H3: the safetensors file of the FP16 image VAE or INT8-ConvRot 3D video VAE | required for MiniMax-H3 image and video models |
| `audio_vae` | MiniMax-H3 Video: the safetensors file of the FP32 stereo Audio VAE | required for MiniMax-H3 Video |
| `lora` | MiniMax-H3 Video: optional safetensors file of a BF16 LoRA adapter | none |
| `lora_strength` | MiniMax-H3 Video: positive scaling multiplier for `lora` | `1.0` |
| `steps` | MiniMax-H3 Video: default Euler denoising step count (1 to 100) | `20` |
| `shift_video` | MiniMax-H3 Video: default video flow-matching shift factor | `12.0` |
| `shift_audio` | MiniMax-H3 Video: default audio flow-matching shift factor | `3.0` |
| `variant` | MiniMax-H3 Video: checkpoint task variant, `"fl2va"` or `"ref2va"` | `"fl2va"` |
| `default_size` | MiniMax-H3-Image: the `WIDTHxHEIGHT` of a text-to-image request whose `size` is `auto` or omitted; it must fit the model as it is | `2048x2048`, the default generation canvas |
| `ctx` | the context in tokens, at most 1048576 and the model's own | the most; a d1 model: its checkpoint's; MiniMax-H3 image and video: 4096; Nemotron-3.5-Transcribe: 65536 |
| `draft` | the maximum proposals per pass. DeepSeek accepts 0 to 5, Inkling-2-Mini 0 to 7, Qwen4-35B-A3B and Nemotron-3.5-Transcribe 0 to 8. The engine measures speed and acceptance to choose how many to verify. | 0 |
| `lookup` | `off`, or the most context-copy proposals per pass, 1 to 15 | 15 |
| `ced` | DeepSeek: `off`, or an approximate prefill that replays this many decoder tokens, 128 to 1048576, plus the rewind margin: 8, or the most draft or lookup proposals when more (15 with the default lookup) | `off` |
| `fp8_kv` | Inkling-2-Mini and Qwen4-35B-A3B: approximate state storing KV caches in FP8 E4M3 with per-head FP16 scales instead of BF16 (about 51% of BF16 KV bytes on Inkling-2-Mini, 54.5% of BF16 KV GPU page bytes and 51.9% on disk on Qwen4-35B-A3B while keeping Qwen4 indexer keys in BF16) | `false` |
| `memory` | GiB of the model's own memory: its weights, expert cache, workspace and states; 0: none of its own | 0 |
| `max_cached_states` | the most states of the model kept in memory | 256 |
| `snapshot_prefill` | the model's own `snapshot_prefill` (`true` or `false`); a text model's setting | the server-wide one |
| `snapshot_interval` | the model's own `snapshot_interval` (`off` or 1 to 1048576 positions); a text model's setting | the server-wide one |
| `state_tag` | a name that the model's saved states carry in place of its weights and its `experts`: models of one family whose entries name the same tag, such as two quantizations of one checkpoint, read each other's saved states, which are then approximate; the checkpoint's `config.json` and the settings that shape states (`draft`, `lookup`, `ced`, `fp8_kv`) must still match; a text model's setting | none: the weights name them |
| `idle_unload` | the model's own `idle_unload` | the server-wide one |

### DeepSeek MXFP4 expert scales

DeepSeek V4.1 Flash automatically packs the native expert scales in RAM
when the model and server memory limits allow it. Leave `experts` unset
to use the native checkpoint. A GGUF override uses its own scale format.

The engine reads the scales alongside the dense weights. For each group
of 32 weights it restores the original scale byte before computation.
The packed table uses one bit for the common codes 120 and 121 and
records all other values exactly. If the exception table fills during
the first load, the engine reads both weights and scales from the
checkpoint as needed.

The server counts the table and expansion buffers as model workspace.
Flash-1214 reserves about 2.53 GiB with drafting off or 2.92 GiB with
drafting on, including the default expansion buffer. Each additional
active pass uses a separate 405 MiB expansion buffer. An active request
pins the scales along with the weights. When another model needs memory,
the engine can reclaim both from an idle model. The next load rebuilds
the table from the unchanged checkpoint. No extra files or settings are
needed.

## Requests

A request names its served model by its `id` in `model` (ASCII
case-insensitively). A request that omits `model`, sets it to `null`, or names
a model that is not served gets HTTP 404 listing the served models. The single
exception is `gpt-image-2` on `POST /v1/images/generations` and
`POST /v1/images/edits`, which routes to the served image model when the server
serves only one (for Codex's `image_gen` tool; see `docs/codex.md`).

Each request sets its own sampling and thinking effort. A request that sets
none samples with temperature 1, top_p 1 and every token, and thinks at high
effort (75 for DeepSeek; 0.9 for Inkling-2-Mini; `"high"` for Qwen4-35B-A3B). DeepSeek takes the effort as
one of OpenAI's level names (`docs/codex.md`). A Chat Completions request may
also set `thinking`: `true` or `false`, or deepseek-recipe's
`{"type": "enabled"}` or `{"type": "disabled"}`. It turns thinking on or off,
whatever the effort says.

Inkling-2-Mini checkpoints (`model_type` `inkling2_loop` or
`inkling2_loop_text`) serve `POST /v1/chat/completions`, `POST /v1/responses`,
and `GET /v1/codex/models`. Their entry takes `model`, `id`, `ctx` (up to
1,048,576), `draft` (0 to 7, using `mtp.safetensors` when present), `lookup`
(`off` or 1 to 15), `fp8_kv` (approximate FP8 E4M3 KV caches, about 51% of
BF16's KV bytes), `memory`, `max_cached_states`, `snapshot_prefill`,
`snapshot_interval` and `idle_unload`, and
refuses DeepSeek-only and MiniMax-H3 settings. Its dense backbone stays
resident in GPU memory (about 3.6 GiB, or about 4.3 GiB with its draft head),
while its 3,072 routed experts across 24 physical layers live in an SSD-backed
expert cache (preloaded into GPU memory — about 15.1 GiB — when memory fits,
or streamed on demand from SSD on smaller-memory Macs). Thinking effort takes
`"none"` (0), `"minimal"` (0.1), `"low"` (0.2), `"medium"` (0.7), `"high"`
(0.9), `"xhigh"` or `"max"` (0.99), or any number in `0.0` to `0.99`. Images
are accepted as base64 `data:` URLs in `user` and `tool` messages; audio parts
return HTTP 400. Inkling-2-Mini resumes cached conversations from saved
snapshots (including its sliding-window KV rings, short-convolution rings and
draft-head state) or by exact rolling-ring replay from shared global KV pages,
and shares full 256-token global KV pages copy-on-write across forked branches
in memory.

Qwen4-35B-A3B checkpoints (`model_type` `qwen4_moe`) serve
`POST /v1/chat/completions`, `POST /v1/responses`, and `GET /v1/codex/models`.
Their entry takes `model`, `id`, `ctx` (up to 1,048,576), `draft` (0 to 8,
using the checkpoint's built-in 1-layer MTP draft head), `lookup` (`off` or 1
to 15), `fp8_kv` (approximate FP8 E4M3 QSA and MTP KV caches, 288 KiB per
256-token GPU page vs 528 KiB in BF16, keeping compressed indexer keys in
BF16), `memory`, `max_cached_states`, `snapshot_prefill`, `snapshot_interval`,
`state_tag`, and `idle_unload`, and refuses DeepSeek-only and MiniMax-H3
settings. Its 10,240 routed FP8 experts across 40 layers live in
the SSD-backed expert cache (about 30.6 GiB when preloaded into GPU memory),
and its 128 per-layer embedding shards (about 19.1 GiB) preload when memory
allows or stream on demand from SSD on smaller-memory Macs. Reasoning effort
takes `"off"`, `"low"`, `"high"` (default), or `"xhigh"` (plus `"none"` as an
alias for `"off"` on `POST /v1/responses`), with `enable_thinking` and
`preserve_thinking` (default `true`) also accepted at top level or inside
`chat_template_kwargs`; conflicting `enable_thinking` and `reasoning_effort`
return HTTP 400. Default sampling uses temperature 1.0, `top_p` 0.95, `top_k`
20, `min_p` 0.0, and `presence_penalty` 0.0 when thinking is on, and
temperature 0.7, `top_p` 0.80, `top_k` 20, `min_p` 0.0, and `presence_penalty`
1.5 when thinking is off. Attention uses each row's own context length
to choose the reduction order. A longer neighboring row in a verification
pass or in another request cannot change that choice.

Images (`image_url` / `input_image`) and videos
(`video_url` / `input_video`) are accepted as base64 `data:` URLs. Tool calls
use Qwen4's XML-style `<tool_call><function=...><parameter=...>` tags, and
stray `</tool_call>` tokens outside an open tool call are ignored.

## Status

`GET /v1/status` answers with what the desktop app shows. It needs the API key,
as every route but `/health` does. Each answer first asks the worker for a
fresh status, as the terminal UI does once a sample. It holds:

- `started`: when the server started, in seconds since the Unix epoch.
- `windows`: the seconds that the "now" and "recent" figures average and that
  the history charts span, from `tui_now_window`, `tui_recent_window` and
  `tui_history_window`.
- `sample_seconds`: the seconds between two samples of the history charts: the
  history window over the charts' 120 columns.
- `control`: the status of the yield and resume control, as `GET /v1/control`
  answers it.
- `models`: every served model in its configured order: its object, as
  `GET /v1/models` lists it; its `kind`, which is `chat`, `decision`, `image`,
  `video` or `transcription`; its `folder`, the checkpoint's folder as its
  entry's `model` gives it; its `settings`, the keys that its entry takes
  (Settings); its `max_drafts`, the most draft-head proposals per pass that its
  family supports (`0` when it has no draft head); and its live `status`, as
  `GET /v1/models/{id}` answers it.

`GET /v1/log` answers with the server's newest log lines, which it keeps in
memory with the terminal UI or without it: `logged`, the lines logged since
the server started; `kept`, how many of the newest it keeps; and `lines`, the
oldest first, each with its `time` of day, the `id` of the `model` that it is
about or null for a line about no model, and its `text`. `?after=N` leaves
out the first N lines logged since the start, so that a reader who asks with
the `logged` of its last answer gets only the new lines. A reader whose N is
more than this run of the server logged gets every kept line. Without the
terminal UI, each line also goes to stderr.

`POST /v1/control/stop` asks the server to stop, as SIGINT does, and answers
202 at once: the server saves its idle states on the SSD when `state_disk` is
on, and ends. Its address answers until the states are saved, so a new server
started once nothing answers there finds the states folder free. The desktop
app's Stop server sends it.

A model's status includes `speculation`, holding live cumulative verification
counts updated after each finished verify pass, with model draft-head counts
(`draft_passes`, `draft_offered`, `draft_accepted`) kept separate from
context-copy lookup counts (`lookup_passes`, `lookup_offered`,
`lookup_accepted`).

For DeepSeek and Qwen4, `model_decode.computed_rows` includes each
target row that ran, even when verification rejected the proposal.
Use generated tokens for throughput. One expert can serve several
rows in the same layer. The cache counts that demand once, while
`engine_counters.decode_expert_sources` counts every selection.
The five source counts are resident, ready from prefetch, still being
prefetched, substituted and read on demand.

Each cache operation belongs to the phase that started it. A read started
during prefill still contributes to `prefill_read_bytes` if it finishes
during decode. Overlapping passes share one set of totals. Cache traffic
outside prefill and target decode, including draft preparation, appears in
the overall byte count. GPU seconds include completed work on the main
queue. A read wait and GPU work can overlap.

A model's status lists its `sessions` in the order of their tokens, each with
its `session` number, its `place`, its `tokens`, its `idle_seconds`, its
`bytes`, its `snapshots`, and the tokens that it shares `shared_with_next`
with the next one. A session's `place` is `memory` for a state that the state
cache keeps, and `ssd` for a saved state that no state in memory holds in full,
with the bytes of its files. A saved state keeps the number of the state that
it was saved from; one found at the start takes a new number. The terminal UI
shows the sessions in memory.

`GET /v1/models/{id}/sessions/{session}` answers with a session's text, as its
state holds it, for the desktop app's session panel: `session`, the `tokens`
that its state holds, the model's `context_length`, and its `messages`. A
message starts at the special token that starts its role (`role`: `system`,
`user`, `assistant`, `tool` (for Inkling-2-Mini), or `turn` (for Qwen4-35B-A3B,
whose `<|im_start|>` token opens every role); `role_token`: that token
as it reads; both empty for the tokens before the first role), spans the token
positions from `start` to before `end`, and holds its `parts` in order:
`{"text": ...}` for a run of text, and `{"tag": ...}` for every other special
token, such as the start of thinking or of a tool's result. Each message's
`role_token` and parts, in order, read as the session's tokens do. Each answer
first asks the worker for the session's tokens, in memory or on the SSD. It
answers 404 for a session that neither keeps, and 503 when a model load, a
state save, or server shutdown prevents reading session state right now.

`DELETE /v1/models/{id}/sessions/{session}` asks the worker to delete the
session's state, and answers 202. While memory keeps the state, the worker
deletes it from memory, without saving it on the SSD; a saved copy on the SSD
stays. For a session on the SSD only, it deletes the session's saved state:
its index, its snapshots and the parts that no other saved state shares. The
worker deletes no state that a request runs in, and logs what it did.

`POST /v1/models/{id}/sessions/{session}/unload` asks the worker to unload the
session's state to the SSD, and answers 202. The worker saves the state on the
SSD, then deletes it from memory with its snapshots. A prompt that goes on
from the session then loads it from the SSD. The worker writes nothing when a
saved state already holds the session's tokens with a snapshot at their end.
It keeps the state in memory when a request runs in it, when the server keeps
no saved states, when the saved states lack fewer than `state_disk_tokens` of
its tokens, or when the save fails, for example for want of room. It logs what
it did. The stop saves the states itself, so the worker makes no unload asked
just before the stop.

## Memory

A model's states take an adaptive part of its memory: all that its weights and
a full-speed prompt pass leave of its own `memory`, or else of the root
`memory` and the free memory above `reserve`. Its expert cache grows into what
the states leave. A new state takes room from the expert cache first, down to
the smallest cache that a prompt pass needs. Then the model's least recently
used idle state goes. While `state_disk` is on, a live state is also
checkpointed to the SSD every `state_disk_tokens` new tokens during prefill or
decoding by appending a new `.rows` part file without rewriting earlier parts.
During prefill, checkpoints pause cleanly between completed internal chunks
inside a single prefill call, independent of `snapshot_interval` and without
disabling single-call dependency pruning.
Replayable sliding-window models (DeepSeek V4.1 and Inkling-2-Mini) omit
rolling `.snap` files during runtime checkpoints and write snapshots only on
graceful quit, manual unload, or RAM eviction (replaying only the tail window
if recovering from a crash); non-replayable recurrent models (Qwen4-35B-A3B)
include one rolling end snapshot per checkpoint so crash recovery can resume
without replay. An evicted idle state is saved on the SSD first when
`state_disk` is on and it holds `state_disk_tokens` tokens of its own or needs
an end snapshot on its checkpoint. Saved branches that share at
least `state_disk_tokens` prefix tokens with an existing saved state reference
the parent's prefix part files on disk and write only their divergent suffix,
counting each shared part file once toward `state_disk`. When loading a saved
state back into memory while another live state of the same model holds a
matching prefix, the server shares that prefix in RAM via copy-on-write and
reads only the remaining suffix from the SSD.

In the terminal UI, 4 Models: States deletes the chosen session's state from
memory when `d` is pressed twice. The state is not saved on the SSD. A session
that a request runs in keeps its state.

Free memory means the free pages and the file cache above the kept floor that
macOS will not give up. That floor lowers whenever macOS drains file cache and
rises to the observed file cache whenever growing memory compresses active RAM,
swaps pages, or runs short of free pages without reclaiming file cache, while
reclaimable file cache growing above the floor counts as available. On macOS
unified memory, the server also holds released and idle headroom above
`reserve` (and within `memory`) in a releasable guard pool of incompressible
anonymous pages so OS file cache cannot grow into it. The guard pool grows in
bounded 128 MiB slices paced by measured slice duration only while the worker is
idle (while requests run, periodic reserve maintenance only yields under
pressure) so active inference and large releases do not stall the system, and
probes each
64 MiB chunk against live counters—reverting immediately and raising the kept
file-cache floor if the chunk compresses memory, swaps, or drains free pages
without reclaiming file cache. It yields chunks synchronously when physical
allocations would cross `memory` or `reserve`, sheds the shortfall when another
program pushes available memory below `reserve`, sheds ahead of live expert
cache slots (with post-squeeze growth backoff to prevent oscillation) and blocks
speculative cache growth when
eremite's own pages compress, kernel swap-outs rise, or free pages run low under
heavy VM compression,
and empties asynchronously via a macOS memory-pressure listener when macOS
signals warning or critical pressure. The memory view shows the kept floor as
file cache, the rest as reclaimable file cache, and active guard memory as
guard pool.

The expert cache has separate limits for buffers in RAM and buffers mapped
for the GPU. An expert that loses its mapping stays in RAM until the cache
evicts it. The next use maps it again without an SSD read. Metal's recommended
working set limits mappings across all running models. By default the cache
leaves one eighth of that space free when it starts, preloads or grows.
If the driver reports less than half that headroom, the cache unmaps
low-priority experts. It protects active layers, reads and the minimum
buffers for the next pass. The CLI accepts an explicit headroom in GiB
with `--gpu-memory-limit-margin`.

When DeepSeek replaces workspace buffers, it can reuse the memory charge
for buffers it has released. Buffers still in use by the GPU stay charged.
The engine returns the unused balance after the resize.

When the guard pool is empty, the cache starts returning RAM as available
memory approaches `reserve`. The early release is bounded by a quarter of
the smaller of the reserve and the cache growth margin, and by one sixteenth
of the active cache. If available memory falls further while macOS updates
its counters, the cache covers the additional shortfall. A repeated reading
alone does not trigger a second release during that interval.

DeepSeek V4.1 Flash quantizes compressed KV rows and index keys to FP4.
The engine stores those codes and scales in about 28% of the space needed
for the expanded BF16 rows. Packing and unpacking preserve the quantized
values exactly. Forked branches share full 256-token compressed KV and
index-key pages until a branch writes to them.

With `ced` off, prefill keeps the attention state needed for continuation
and any saved prefix. The last decoder layer keeps one window plus the
rows needed for rewind. Earlier layers also keep the inputs needed by
later windows. The engine skips feed-forward work for rows that no later
layer or output needs.

The sparse attention index keeps all visible keys when at most 512
are available. Otherwise the GPU selects the top 512 in parallel,
breaking ties by position. Each query reads its keys in position order.

With `draft` enabled, decoding can reuse the draft logits buffer after
the engine has chosen how many proposals to verify. When the selected
packed keys and their indices fit, the GPU unpacks the keys once per
index selection. Layers that share the selection reuse the same keys
and values. A verification row can also reuse keys selected by the
first row. Each row keeps its own list of visible positions. Wider
batches read directly from the packed state.

DeepSeek learns from the router's final scores to predict expert reads
one and two layers ahead. It tracks how far each transfer gets before
selection. For a single sequence, the cache also uses up to 256 earlier
sets of expert IDs to decide which weights to retain. Only the accepted
part of a verification block enters this history. A change of sequence
or unexpected position clears it. The model still selects its experts
with the original router.

During prefill with substitution off, the engine can prefetch the top
prediction from a single row. It needs a second vote for lower-ranked
predictions. This rule applies to partial forecasts. Full-layer reads
and reads requested by the router still load every required expert.

When a new DeepSeek text prompt shares a prefix with another request
already waiting, the worker can copy the rolling state at their fork
during the first prefill. It does this only for an exact prefill that
starts from scratch and would otherwise replay the whole prefix. It
checks the state budget first and never waits for another request to
arrive. The copy stays in RAM for one admission step and does not become
a saved session snapshot. With `snapshot_prefill` enabled, the worker
uses the configured snapshot policy instead.

Short branches of the same prefix can prefill together while the first
request decodes. The worker bounds the group by the live expert slots,
the model's row limit and room for each branch's state. Longer branches,
media requests and unrelated prompts follow the normal queue.

During a large prefill, DeepSeek can start reading the prompt's experts
before yielding the GPU to a decoder. It does this only when each active
pass has room for two full layers of experts. The decoder keeps its turn
before the prompt runs its expert computation.

With native MXFP4 weights and exact routing, the cache gives recent
selections and near misses three times their usual weight when choosing
which experts to evict. Older selections still contribute to the score.
GGUF expert overrides and approximate substitution keep the original
weights for both histories.

For native DeepSeek weights with exact routing, the engine can preview
DSpark proposals when `draft` is enabled. This path requires a positive
temperature, `top_p` of 1, no top-k or minimum probability filter and no
repetition or presence penalty. After timing a plain pass, the engine
asks DSpark for up to the configured number of proposals. It copies the
request's random state and draws from the draft logits in token ID order.
The engine stops adding proposals at the first disagreement with DSpark's
top choice or when the cumulative draft probability falls below the
fraction of target time spent waiting for expert reads. The target model verifies
the selected prefix with the original sampler. Only target draws advance
the request's random state. Wider passes can deliver more tokens per
second with longer gaps between updates.

For other DeepSeek sampling settings, GGUF expert overrides, route
tracing and approximate routing, the engine measures plain decoding
and single-draft verification before trying wider blocks. When present,
the DSpark confidence head supplies estimates that the engine combines
with acceptance history, pass times and the cost of extra expert reads.
Shared weights count once per block. In both cases, the engine prepares
draft keys during the last backbone layer and commits only accepted rows.

For a streamed native checkpoint with substitution off and equal slot
sizes, DSpark loads each draft expert on first use. The backbone can
use the unused space. Each selected draft expert keeps its dedicated
slot and the engine restores it after idle eviction. Admission still
reserves enough memory for all draft experts. The active set can grow
over a long session, reducing the space available for the backbone.
Fully resident models and GGUF overrides keep eager draft loading.

The CLI and server track context matches and verification results
separately for each request. Resetting the lookup history also clears
the evidence used to size the next verification block.

DeepSeek checks one token of a new context lookup match first. If
the entire prefix is accepted and lookup continues at the same source,
the next verification block can double in size, including its base
token. This permits 1, 3, 7 and 15 proposals, subject to `lookup` and
the remaining request space. A rejection or a break in the match resets
the window. The target model and the request's sampler decide which
tokens to emit.

## GPU sharing

When one model runs alone, the engine runs it unthrottled at full GPU capacity
without slicing.

When two or more distinct models have active GPU requests at the same time, the
engine measures each model's GPU time and balances GPU turns evenly across them
(for example 50/50 across two models or 33/33/33 across three). Heavy
MiniMax-H3 DiT stages dynamically slice to the peer's measured turn budget, and
off-GPU stages such as MP4 and image encoding run on background threads so
other models keep full GPU capacity while encoding finishes. Once peer models
finish, the remaining model returns dynamically to full uncontended speed.

## Decision models

LiquidAI's d1 models, such as d1-2B, are decision models: they answer
questions about an input and generate no text. A d1 checkpoint serves
`POST /v1/decisions` only: the chat endpoints refuse it, and Codex's catalog
leaves it out. Its entry takes `model`, `id`, `ctx`, `memory` and
`idle_unload`, and refuses the other model settings. A request gives its
`input` and 1 to 400 `questions`. Each question has `instructions`, an
optional `name` and a `type`:

- `predicate`: a yes-or-no question.
- `choice`: 2 to 255 `choices`, each a `value`, a string or a boolean, with an
  optional `description`.
- `score`: 2 to 10 `levels`, each a `label` with an optional `description`.

The input is a string, or a list of messages and tool items. Each `input_image`
part of a user message gives an image, from its `image_url`, a base64 data URL;
the images come first, in the input's order. Of the rest, a string, or one user
message whose content is a string or one `input_text` or `input_json` part,
gives the model that text or JSON. One user message that held only images gives
the model the images alone. Another list gives the model the list as JSON,
without its images. Each of the model's passes reads the images, the rest of
the input and up to the checkpoint's `d1_set_size` questions (16 for d1-2B). An
image over 1,638,400 pixels shrinks to that size first, and an image takes one
token for each 32 x 32 pixels after LFM3-VL's processor resizes it. The answers
come back in the questions' order: a predicate's `probability` of yes; a
choice's likeliest `choice`, its `confidence` and every option's
`probabilities`; a score's probability-weighted `score`, its likeliest level's
`confidence` and every level's `probabilities`. `usage` counts the tokens that
the passes read, each image's tokens included.

## Image models

MiniMax-H3-Image generates images from text and edits one or more reference
images. Its `model` folder holds `model_index.json` (`_class_name`
`MiniMaxH3ImagePipeline`) and `tokenizer/tokenizer.json`, and its entry also
sets `text_encoder`, `dit` and `vae` to the quantized Comfy-Org safetensors
files (Qwen3-VL-32B NVFP4, pruned INT8-ConvRot DiT and FP16 VAE). Its entry
also takes `id`, `ctx` (at most 4096), `memory`, `idle_unload` and
`default_size`, and refuses text-generation settings.

An image model serves `POST /v1/images/generations` (JSON) and
`POST /v1/images/edits` (JSON or `multipart/form-data`, up to 128 MiB). The chat and
decision endpoints refuse it, and Codex's catalog leaves it out. Both endpoints
return `{"created": ..., "data": [{"b64_json": "..."}], "size": "WIDTHxHEIGHT",
"output_format": "png", "background": "opaque"}`, where `size` is the size of
the returned images, `output_format` is their format, and `background` is
`transparent` or `opaque`:

- `prompt`: required string, passed verbatim and truncated to 4096 tokens.
- `size`: `auto` (the default) or `WIDTHxHEIGHT` (each 1 to 8192). The
  returned image has exactly the size given. With `auto`, a text-to-image
  request gets the model's `default_size`, and an edit gets the size of its
  first image. A first image larger than the model generates is scaled down
  to the largest size of its shape that fits; an image whose shape fits no
  canvas gets HTTP 400. Total output pixels across all images in one request
  (`width * height * n`) may be at most 33,554,432 (32 Mi pixels).
- `image` (or `image[]`): `/v1/images/edits` with `multipart/form-data`
  only; 1 to 16 image files in upload order, defining `<Picture 1>`,
  `<Picture 2>`, and so on in `prompt`.
- `images`: `/v1/images/edits` with JSON only; 1 to 16 objects, each with an
  `image_url` that is a base64 data URL, in the same order. The server
  fetches no URLs and has no Files API, so `file_id` gets HTTP 400. An image
  that does not decode gets HTTP 400, and so does a PNG file that is cut
  short or damaged: one whose chunks run past its end, fail their CRC, or
  end before IEND. A JPEG file whose data ends before the image does too.
- `mask`: `/v1/images/edits` only, optional: an image with an alpha channel,
  the size of the first image, as a file part or in JSON as an object with an
  `image_url`. Its transparent pixels mark what the edit changes; its opaque
  pixels keep the first image's, and partly transparent pixels mix the two.
  MiniMax-H3-Image takes no mask itself: it edits the whole image, and the
  server then keeps the first image's pixels under the mask. With a mask,
  `size` must be `auto` or the first image's size.
- `n`: optional image count, 1 to 16 (default 1); image `i` uses `seed + i`.
- `seed`: optional nonnegative integer (random when omitted).
- `generator_device`: accepted and ignored (initial noise always uses the
  deterministic CPU RNG).
- `response_format`: omit or `"b64_json"`.
- `output_format`: `"png"` (default), `"jpeg"` (or `"jpg"`) or `"webp"`.
  Other formats get HTTP 400, and so does `"gif"`: the server makes no GIFs.
- `output_compression`: optional JPEG or WebP quality, 0 to 100 (default
  100, as in OpenAI's API). PNG ignores it.
- `background`: `"auto"` (default), `"opaque"` or `"transparent"`.
  MiniMax-H3-Image draws no alpha, so `auto` gives an opaque background. For
  `transparent`, eremite puts a sentence before the prompt that asks for a
  flat pure green (#00FF00) background; the token limit cuts a long prompt's
  end, so the sentence stays. It then makes that background clear. The key
  is the median color of the image's border, and a pixel's alpha comes from
  how far its green leads its red and blue. A pixel is clear when its lead is
  within the background's noise of the key's: the noise is measured on the
  border, and widened to how far it reaches among all the image's pixels. A
  pixel with no lead stays opaque. With a mask, the key comes from the edit's own border, and the
  mask then keeps the first image's pixels, opaque. This is an
  approximation: the edges of hair, glass, smoke and soft shadows suffer, and
  green parts of the subject turn clear. An image whose border has no green
  key fails with HTTP 503. A transparent background needs `output_format`
  `"png"` or `"webp"`; JPEG gets HTTP 400.
- `stream`: optional boolean (default `false`); a form field takes `true` or
  `false`. With `true`, the response is a stream of server-sent events. Each
  image's partial images come as `image_generation.partial_image` events
  (`image_edit.partial_image` for edits), and then the image comes as an
  `image_generation.completed` event (`image_edit.completed`). Each event's
  data is a JSON object with `type`, `b64_json`, `created_at`, `size`,
  `output_format` and `background`, and a partial image adds
  `partial_image_index`, which starts at 0 for each image. The events carry
  no `usage` or `quality`. A request refused before its first event gets a
  plain HTTP 400 or 503; an error after that comes as an `error` event whose
  data holds an `error` object, and it ends the stream.
- `partial_images`: optional, 0 to 3 (default 0), used only with `stream`.
  A partial image is the clean image that a denoising step predicts,
  decoded and encoded like the final image. The partial images spread evenly
  over the 6 steps: after step 3 for one, after steps 2 and 4 for two, and
  after steps 1, 3 and 4 for three. Each costs one more VAE decode, and
  during sampling the request also holds the VAE decoder and its workspace.
  With a transparent background, a partial image whose border has no green
  key yet is skipped. Partial images leave the final image as it is.
- `min_generation_area`: optional integer from 1024 to 16777216 (default
  4194304, 2048 x 2048). When `size` has fewer pixels, the model generates on a
  larger 32-pixel-aligned canvas with the same aspect ratio and resizes back
  with Lanczos-3; pass `1024` to disable automatic upscaling.
- `num_inference_steps`: omit or `6` (other values return HTTP 400).
- `guidance_scale`: omit or `1` (other values return HTTP 400).
- `negative_prompt`: unsupported; nonempty values return HTTP 400.
- `frame_count` and `frame_duration_ms`: GIF options, unsupported; any value
  returns HTTP 400.

Full residence is the primary mode: when enough memory fits, the text encoder
(13.5 GiB), DiT (19.5 GiB) and VAE decoder (0.8 GiB) stay resident together
(33.8 GiB), and the vision tower (1.1 GiB) and VAE encoder (0.1 GiB) load on
demand at the first edit (35.0 GiB total). When available memory cannot hold
all three core groups at once, the model runs staged: each stage loads its own
weights in turn. The model then keeps its largest stage's memory reserved: 21.8
GiB for the default canvas and a full prompt.

Before its text encoder runs, each request reserves the memory that its
canvas, prompt, reference images and partial images need. A request that
needs more than the model may ever use gets HTTP 400: more than the model's
`memory`, the server's `memory`, or the machine's RAM less `reserve`. A
request that does not fit now gets HTTP 503.

When an image model runs alone, it uses full GPU throughput without slicing.
When another model runs alongside it, the engine balances GPU time evenly
between active models, slicing heavy DiT stages to match the peer's measured
turn duration and running final image encoding on a background thread.

## Video models

MiniMax-H3 Video generates synchronized 24 fps H.264 video and 32 kHz stereo
AAC audio muxed into MP4 using macOS AVFoundation and VideoToolbox. Its `model`
folder holds `model_index.json` (`_class_name` `MiniMaxH3ModularPipeline` or
`MiniMaxH3Pipeline`) and `processor/tokenizer.json`. Its entry sets
`text_encoder`, `dit`, `vae` and `audio_vae` to the quantized Comfy-Org
safetensors files, with optional `lora`, `lora_strength`, `steps`,
`shift_video`, `shift_audio` and `variant` (`"fl2va"` or `"ref2va"`).

A video model serves the OpenAI Videos API (and refuses chat, decision and
image endpoints; Codex's catalog leaves it out):

- `POST /v1/videos` (JSON or `multipart/form-data`, up to 256 MiB): queues a
  video generation job and returns the job object immediately (`id`, `status`:
  `"queued"`, `progress`: `0`, `size`, `seconds`, `created_at`).
- `GET /v1/videos`: lists stored video jobs (`limit` 1 to 100, default 20;
  `after`; `order` `"desc"` or `"asc"`).
- `GET /v1/videos/{id}`: returns the job's current `status` (`"queued"`,
  `"in_progress"`, `"completed"` or `"failed"`), live `progress` (0 to 100),
  actual `size`, `seconds`, `frames`, `fps`, `completed_at` and `error`.
- `GET /v1/videos/{id}/content`: downloads the finished MP4 (`video/mp4`) once
  completed. Returns HTTP 409 before completion and HTTP 400 for unsupported
  `variant` values other than `"video"`.
- `DELETE /v1/videos/{id}`: cancels the job cooperatively if queued or running,
  deletes its metadata sidecar and removes its MP4 file from `video_dir`.

Completed video jobs write a `{id}.json` metadata sidecar beside `{id}.mp4` in
`video_dir`. At startup, the server reconciles regular (non-symlink) files in
`video_dir` matching the generated `video_<16hex>` filename format and cleans
only eremite's own `.mp4.tmp` and `.json.tmp` leftovers, leaving unrelated
files untouched so completed clips stay listed, downloadable and deletable
across restarts. If file removal fails during `DELETE /v1/videos/{id}`, the
server returns HTTP 500 and keeps the job listed so deletion can be retried.

Request fields accepted by `POST /v1/videos`:

- `prompt`: required string, passed verbatim and truncated to 4096 tokens. In
  REF2VA requests, reference tags `<Picture 1>`, `<Video 1>`, `<Audio 1>`, and
  so on address uploaded conditioning media in upload order.
- `size`: `auto` (default) or `WIDTHxHEIGHT` (each 1 to 2048, area at most
  2048 x 1152 = 2,359,296 pixels; rounded to 32-pixel multiples). With `auto`,
  a request adapts its aspect ratio to `first_frame` or the first reference
  image at 768p short edge, or uses `1344x768` for text-to-video.
- `seconds`: optional duration in whole seconds, 1 to 15 (string or integer,
  default 5). Mutually exclusive with `frames`.
- `frames`: optional explicit frame count, 1 to 362 (aligned to the Video VAE
  17k + 5 grid, default 124). Mutually exclusive with `seconds`.
- `steps` (or `num_inference_steps`): optional Euler denoising steps, 1 to 100
  (default is the model's `steps`, or 50).
- `shift_video` and `shift_audio`: optional positive flow-matching shift
  overrides.
- `seed`: optional nonnegative integer (random when omitted).
- `guidance_scale`: omit or `1` (released MiniMax-H3 video checkpoints are
  CFG-distilled). `negative_prompt` is unsupported.
- `input_reference`: optional OpenAI standard reference file (base64/data URL
  in JSON or file part in multipart); maps to `first_frame` on FL2VA models and
  prepends to `ref_images` on REF2VA models.
- `first_frame` and `last_frame`: optional FL2VA keyframe images (refused on
  REF2VA models).
- `ref_images` (up to 9), `ref_videos` (up to 3), `ref_video_audios` (optional
  explicit soundtracks paired with `ref_videos`) and `ref_audios` (up to 3),
  total references at most 12, plus `ref_image_size` (`"auto"` or `"max"` for
  2048-pixel short edge): REF2VA only (refused on FL2VA models).

In full residence, the text encoder, DiT, optional LoRA, Video VAE decoder and
Audio VAE decoder stay resident together, and the vision tower and Video/Audio
VAE encoders load on demand. When available memory cannot hold all core groups
at once, the model runs staged and pins only the active stage's weights in
turn. Each request reserves its planned memory before Qwen3-VL runs, uses full
GPU throughput when running alone, balances GPU time evenly with other active
models by slicing heavy DiT stages to the peer's measured turn duration and
offloading MP4 encoding to a background thread, and reports prompt encoding as
prefill and denoising/VAE/MP4 work in dedicated video counters.

## Audio transcription models

NVIDIA Nemotron-3.5-Transcribe (`model_type` `nemo_speechlm`) transcribes
speech and translates speech into English. Its `model` folder holds
`config.json`, `tokenizer.json`, `model.safetensors.index.json`, its
safetensors weight shards, `perception.safetensors`, and optionally
`model-mtp-fp8.safetensors` for speculative drafting and
`model-ctc-bf16.safetensors` for CTC word-level timestamps. Its entry takes `model`,
`id`, `ctx` (default 65,536, fitting up to 1-hour recordings plus transcripts),
`draft` (0 to 8, default 0), `lookup` (`off` or 1 to 15, default `off`),
`memory`, `max_cached_states`, `snapshot_prefill`, `snapshot_interval` and
`idle_unload`, and refuses DeepSeek-only and
MiniMax-H3 settings.

An audio transcription model serves OpenAI's Audio API (`multipart/form-data`,
up to 256 MiB per upload) and refuses chat, decision, image and video
endpoints; Codex's catalog leaves it out:

- `POST /v1/audio/transcriptions`: transcribes an uploaded recording in its
  spoken language or a requested language.
- `POST /v1/audio/translations`: translates an uploaded recording into English.

Request form fields accepted by the audio endpoints:

- `file`: required non-empty audio file (WAV, FLAC, MP3, M4A, AAC, OGG, MP4 or
  any format macOS AVFoundation decodes; resampled to 16 kHz mono, up to 1 hour
  long).
- `model`: required model id matching a served audio transcription model (such
  as `nemotron-3.5-transcribe`). Omitted or unrecognized names return HTTP 404.
- `language`: `/v1/audio/transcriptions` only; optional ISO-639-1 or BCP-47
  language code (for example `en`, `zh`, `ja`, `de`) or English language name.
  Refused on `/v1/audio/translations`.
- `prompt`: optional context terms or domain vocabulary passed as biasing hints
  in the transcription or translation prompt.
- `response_format`: `"json"` (default: `{"text": "...", "usage": ...}`),
  `"text"` (`text/plain; charset=utf-8`), `"verbose_json"` (`task`, `duration`,
  `text`, `usage`, `language` when known, plus `segments` and/or `words` when
  aligned), `"srt"` (SubRip captions, `text/plain; charset=utf-8`), or `"vtt"`
  (WebVTT captions, `text/vtt; charset=utf-8`). `"srt"` and `"vtt"` require
  `model-ctc-bf16.safetensors` in the checkpoint.
- `timestamp_granularities[]` (or `timestamp_granularities`):
  `/v1/audio/transcriptions` only; requires `response_format` `"verbose_json"`
  and `model-ctc-bf16.safetensors`. Accepts `"word"`, `"segment"`, or both
  (default `["segment"]` for `"verbose_json"` when `model-ctc-bf16.safetensors`
  is present).
- `temperature`: optional nonnegative finite number (default `0`, greedy).
- `seed`: optional nonnegative integer random seed.
- `stream`: optional `"true"` or `"false"` (default `false`); requires
  `response_format` `"json"`. Streams `transcript.text.delta` and
  `transcript.text.done` server-sent events with keepalive comments while the
  audio encoder and prefill run.

Nemotron-3.5-Transcribe keeps its dense hybrid Mamba-2 and attention backbone
resident in GPU memory (~3.3 GiB) and loads its 815 MiB Parallel Expert
Perception audio encoder and 96.6 MiB BF16 CTC timestamp head on demand. Its
2,944 NVFP4 routed experts across 23 MoE layers live in the shared SSD-backed
expert cache (~15.7 GiB when all experts stay resident). Its 6 attention layers
(and its draft head's attention layer when drafting is enabled) store KV caches
in 256-token pages shared copy-on-write across forked branches in memory. Setting `draft` to `1`
through `8` loads the checkpoint's repeated `*E` FP8 Multi-Token Prediction head
(`model-mtp-fp8.safetensors`, ~1.25 GiB) and accelerates decoding without
changing outputs; `draft: 7` gives the fastest measured decode speed in both
full-resident and SSD-streaming modes because verification stays within the
8-row multi-vector kernels. Setting `memory` (for example `5` GiB without
`draft`, or `6` GiB with `draft: 7`)
streams routed experts from SSD into a bounded cache so transcription runs
alongside a large language model such as DeepSeek without holding all experts
in RAM.
