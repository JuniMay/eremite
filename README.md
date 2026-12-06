# eremite

eremite runs large language models locally on Apple silicon. It streams the
weights of mixture-of-experts models from the SSD into an expert cache that
grows and shrinks with free memory, schedules the requests of several models
on one GPU, and serves an OpenAI- and Codex-compatible API.

## Performance

DeepSeek V4.1 Flash on an Apple M5 Max with 128 GiB (about 81 to 84 GiB free
before each run), `memory` 64 GiB, `reserve` 2 GiB, `lookup` 15, and one
request at a time from a cold expert cache. Prefill reads 11,216 tokens of C
source code. Decoding generates 256 tokens of C code.

| Experts | Prefill (11,216 tokens) | Decoding (`draft` 0) | Decoding (`draft` 3) |
|---|---|---|---|
| UD-IQ1_M | 828.5 token/s | 25.7 token/s | 33.5 token/s |
| MXFP4 | 526.8 token/s | 12.3 token/s | 12.0 token/s |

`docs/performance/deepseek-v4.1-flash.md` gives the setup, kernel scaling,
multi-request results, and measured runs.

Inkling-2-Mini on the same Apple M5 Max with 128 GiB, all weights resident
(~18.7 to 19.8 GiB footprint), and one request at a time. Prefill reads
13,299 tokens of C source code.

| Mode | Prefill (13,299 tokens) | Decoding (128 tokens) |
|---|---|---|
| Plain BF16 (`draft` 0, `lookup` 0) | 2,252.9 token/s | 60.1 token/s |
| Plain FP8 KV (`draft` 0, `lookup` 0, `fp8_kv`) | 2,267.7 token/s | 60.5 token/s |
| MTP + lookup (`draft` 7, `lookup` 15) | 2,297.2 token/s | 104.0 token/s |

`docs/performance/inkling-2-mini.md` gives the setup and the measured runs.

Qwen4-35B-A3B (`Qwen4-35B-A3B-FP8`) on the same Apple M5 Max with 128 GiB,
`reserve` 2 GiB, greedy decoding, and one request at a time. Long-context runs
read 12,009 tokens of Rust source code (`core/src/engine/kv_pages.rs`) with the
QSA sparse indexer active and decode 256 tokens; streaming runs decode 256
tokens from a 33-token prompt from a cold cache.

| Mode | Prefill | Decoding (256 tokens) | Footprint |
|---|---|---|---|
| Resident 72 GiB (`draft` 0, `lookup` off, 12,009 ctx) | 1,354.6 token/s | 66.4 token/s | 55.8 GiB |
| Resident 72 GiB (`draft` 5, `lookup` off, 12,009 ctx) | 1,350.7 token/s | 85.8 token/s | 56.9 GiB |
| Resident 72 GiB (`draft` 5, `lookup` 15, 12,009 ctx) | 1,345.3 token/s | 86.3 token/s | 57.1 GiB |
| Resident 72 GiB (`draft` 3, `lookup` off, 33 ctx) | 91.4 token/s | 92.6 token/s | 56.3 GiB |
| Streaming 24 GiB (`draft` 0, `lookup` off, 33 ctx) | 30.7 token/s | 37.8 token/s | 24.3 GiB |

`docs/performance/qwen4-35b-a3b.md` gives the setup and the measured runs.

## Build

Requirements: macOS 27 with Xcode 27; Rust's stable toolchain from rustup, for
the core, server, and desktop app; and `pkgconf`, `jpeg-turbo` and
`webp` from Homebrew. The GPU code compiles its kernels at run time as
Metal 4.1, which needs macOS 27. JPEG images are decoded with jpeg-turbo, and
images in other formats with ImageIO. WebP images are encoded with libwebp,
because ImageIO does not write them.

```sh
make bundle
open build/eremite.app
```

`make bundle` builds `build/eremite.app`, eremite's desktop app, with the
server inside it. Finder and the Dock open it, and it moves to Applications
whole. It is signed ad hoc, for the Mac that builds it, and its server loads
Homebrew's `jpeg-turbo` and `webp` from where Homebrew keeps them.
`docs/app.md` describes the app.

The workspace uses Cargo (`core`, `server`, and `app` crates, building into
`build/cargo`). `Makefile` wraps the common Cargo commands and builds the macOS
application bundle:

```sh
make bundle       # builds build/eremite.app with eremite-server inside
make cli          # builds build/eremite
make server       # builds build/eremite-server
make app          # builds build/eremite-app (without GPU/media shims)
make test         # core unit tests and compile-fail contract doctests
make guard-test   # core unit tests under macOS Guard Malloc and MallocScribble
make gpu-test     # Metal GPU tests (no checkpoint files required)
make server-test  # server unit and integration tests
make app-test     # desktop app tests
make clippy       # workspace Clippy with warnings denied
make format-check # rustfmt and clang-format (core/objc/ only; never .metal)
```

`make THREADS=pthread` (or `EREMITE_THREADS=pthread`) selects the POSIX thread
pool instead of Grand Central Dispatch. Checkpoint-backed integration tests live
in `core/tests/model/` (and `core/src/model/deepseek/checkpoint_tests.rs` for
internal DeepSeek checks). Each checkpoint test is `#[ignore]` and skips when
its `EREMITE_*` environment variable is unset; run one model process at a time
with `-- --ignored --test-threads=1`.

## First start

At its first start, the app makes what the server needs in `~/.eremite`,
eremite's own folder: `server.json`, the server's settings, with port 8000;
`api-key`, a new random API key; and `models.json`, the models that the server
serves, with none yet. It never writes over a file that is there. Then:

1. Library downloads models (Models, below).
2. In Settings, the Models page turns on Serve for each model to serve.
3. Start server, in the window's footer or in the menu bar item's menu,
   starts the server. Settings writes `server.json` and `models.json`;
   Restart server starts the server again with them.

The app keeps running with its window closed, from its item in the menu bar.
Quit eremite stops the server too.

## API key

Each request to the server sends the API key: `Authorization: Bearer KEY`.
The app's first start makes one: 32 random hex characters in
`~/.eremite/api-key`, which only its owner reads. The server takes a key of 16
to 256 characters. To make a new key:

```sh
openssl rand -hex 16 > ~/.eremite/api-key
chmod 600 ~/.eremite/api-key
```

Then Restart server, in Settings, so that the server reads it. For a client
that asks for the key, `cat ~/.eremite/api-key` shows it. Codex reads it from
the environment variable `EREMITE_API_KEY`. The app's Clients page adds a
shell function, `codex-eremite`, that sets it from the key file and starts
Codex (`docs/app.md`, Clients).

## Models

The app's Library downloads the models from Hugging Face into the models
folder, a part at a time: a checkpoint, a quantization's routed experts, or a
model's other files. The models folder is the one that already holds a served
model's parts, else `~/.eremite/models`. The catalog, `scripts/models.json`,
names the families and their parts. Each part goes into its repository's
folder under the models folder, FOLDER:

- DeepSeek V4.1 Flash's checkpoint (510 GB) into
  `FOLDER/deepseek-ai/DeepSeek-V4.1-Flash-1017`, and the routed experts of its
  UD-IQ2_XXS (165 GB) and UD-IQ1_M (140 GB) GGUF quantizations into
  `FOLDER/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/QUANT`;
- Thinking Machines Lab's Inkling-2-Mini checkpoint (20.2 GB, including
  `mtp.safetensors`) into `FOLDER/thinkingmachines/Inkling-2-Mini`;
- Qwen's Qwen4-35B-A3B FP8 checkpoint (60.2 GB, including its vision encoder
  and MTP draft head) into `FOLDER/Qwen/Qwen4-35B-A3B-FP8`;
- LiquidAI's d1-2B decision model (3.9 GB) into `FOLDER/LiquidAI/d1-2B`;
- MiniMax-H3's image and video metadata and tokenizers into
  `FOLDER/MiniMaxAI/MiniMax-H3-Image` and `FOLDER/MiniMaxAI/MiniMax-H3`, and
  Comfy-Org's quantized checkpoints into `FOLDER/Comfy-Org/MiniMax-H3` (15.7 GB
  text and vision encoder, 21.0 GB FL2VA and REF2VA video DiTs, 2.8 GB Video
  VAE, and 0.6 GB Audio VAE) and `FOLDER/Comfy-Org/MiniMax-H3-Image` (21.0 GB
  image DiT and 1.2 GB image VAE);
- NVIDIA's Nemotron-Labs-Image-30B-A3B checkpoint (133 GB), which eremite does
  not serve, into `FOLDER/nvidia/Nemotron-Labs-Image-30B-A3B`.

A download goes on where a stopped one ended: it keeps the files that are
whole, and fetches the rest.

## Server

The server serves the OpenAI Chat Completions and Responses APIs at
`http://HOST:PORT/v1`, OpenAI's Decisions API at `POST /v1/decisions`,
OpenAI's Images API at `POST /v1/images/generations` and
`POST /v1/images/edits`, OpenAI's Videos API at `/v1/videos`, OpenAI's Audio
API at `POST /v1/audio/transcriptions` and `POST /v1/audio/translations`,
Codex's model catalog at `/v1/codex/models`, and standalone web search at
`POST /v1/alpha/search`.

Its settings are in `~/.eremite/server.json`, and the models that it serves in
`models.json` beside it; the app's Settings window edits both.
`docs/server.md` lists every setting, and explains how the server handles
requests, memory, decision models, image models, video models and audio
transcription models. `docs/codex.md` explains how to use eremite with Codex:
its configuration, model catalog, image tool and web search.
`skills/README.md` describes eremite's agent skills.

`~/.eremite` is eremite's own folder. By default it holds the settings file
and the models file, the saved states, SearXNG, the web search's turn
counters and the videos that the server makes, and the app's log and models
folder.

`scripts/setup-searxng.sh` installs SearXNG in `~/.eremite/searxng`, the
server's default `searxng_dir`. It needs git and Python 3.10 or later, and
downloads about 100 MB.

## Credits

eremite was inspired by [ds4](https://github.com/antirez/ds4), antirez's
local inference engine for DeepSeek 4 Flash and Pro. It also builds on:

- [DeepSeek](https://huggingface.co/deepseek-ai)'s V4.1 Flash,
  [Thinking Machines Lab](https://huggingface.co/thinkingmachines)'s
  Inkling-2-Mini, [Qwen](https://huggingface.co/Qwen)'s Qwen4-35B-A3B,
  [Liquid AI](https://www.liquid.ai)'s d1 decision models
  (with Liquid AI's prompt for reranking),
  [MiniMax](https://huggingface.co/MiniMaxAI)'s MiniMax-H3-Image and
  MiniMax-H3 Video with [Comfy-Org](https://huggingface.co/Comfy-Org)'s
  quantized checkpoints, and [NVIDIA](https://huggingface.co/nvidia)'s
  Nemotron-3.5-Transcribe.
- The ggml library of [llama.cpp](https://github.com/ggml-org/llama.cpp): the
  GGUF format and the codebooks of its i-quants. Their MIT license is in
  `core/kernels/gguf_grids.metal`.
- [Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)'s
  GGUF expert files.
- [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe), which
  renders DeepSeek's prompts and reads its output.
- [SearXNG](https://github.com/searxng/searxng), the search engine behind
  Codex's web tool.
