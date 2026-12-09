# eremite

eremite runs large language and multimodal models locally on Apple silicon. It
is a single Cargo workspace (`core`, `server`, and `app`) with a Rust core,
Metal 4.1 shaders (`core/kernels/*.metal`), and thin native SDK shims
(`core/objc/{metal.m,video.m,jpeg.c}`). README.md covers building, testing, and
use, `docs/server.md` the server's settings, `docs/app.md` the desktop app,
`docs/codex.md` Codex integration, and `docs/performance/` measured speed.

## Build and test

- Cargo compiles all artifacts under `build/cargo` (`.cargo/config.toml`) with
  `debug = 0` in release mode. Build `eremite-app` separately from
  `eremite-server` so Cargo does not enable `eremite-core/engine` for the app.
- `make build`, `make cli`, `make server`, `make app`, `make bundle`,
  `make test`, `make gpu-test`, `make server-test`, and `make app-test`.
  Checkpoint tests in `core/tests/model/` and
  `core/src/model/deepseek/checkpoint_tests.rs` require local checkpoints and run
  with `-- --ignored --test-threads=1`; README.md says how to run them.
- `make format-check` and `make clippy` (`cargo clippy --workspace --release
  --locked --all-targets -- -D warnings`, plus `eremite-core --features engine`)
  must be clean. Never format `.metal` files.
- Run one model process at a time.

## Modules

- `core/src/`: `bytes.rs` and `traits.rs` (`#![forbid(unsafe_code)]` typed byte
  newtypes, RAII proofs, guard-pool accounting, concurrent encoder scopes, and
  model traits), `view/` (shared status views, built with default `serde`-only
  features), `base/`, `platform/`, `memory.rs`, `gpu.rs`, `video.rs`,
  `kernels.rs`, `engine/` (expert cache, weights, cooperative passes, KV pages,
  GGUF, safetensors, tokenizer, sampling, lookup, saved states, and runtime),
  `model/` (`deepseek/`, `inkling2/`, `lfm3/`, `minimax_h3/`, `nemotron/`), and
  `bin/eremite.rs` (CLI).
- `core/kernels/`: Metal 4.1 compute shaders embedded at build time.
- `core/objc/`: thin Objective-C and C SDK shims (`metal.m`, `video.m`,
  `jpeg.c`) with self-contained headers (`shim.h`, `gpu.h`, `video.h`).
- `core/tests/`: Cargo integration suites `gpu/` (Metal tests) and `model/`
  (checkpoint tests).
- `server/src/`: configuration, engine binding, worker, state cache, HTTP, chat
  formats (`ChatFormat` and move-consuming `TokenStateMachine`), Codex and web
  search, decisions, and the terminal UI.
- `app/src/`: GPUI desktop app talking to `eremite-server` over HTTP.
- `server/tests/`, `tests/skills/`, and `scripts/` for SearXNG and the models
  catalog.

## Requirements

- Keep every model family behind the typed contracts in `core/src/bytes.rs`,
  `core/src/gpu.rs`, and `core/src/traits.rs` (`WeightGroupHandle`,
  `ExpertStoreCell`, `ReadyExpertStore`, `ClaimedGpuBuf`, `DeferredGpuBuf`,
  `ClaimedHostBuf`, `ConcurrentCommandEncoder`, `MaxDrafts`, `ModelFamily`).
- Register every model family through `register_family` or
  `register_moe_family` with sealed `EngineLoadEntry`, `EngineIdleEntry`, and
  `EngineIsLoadedEntry` entries so `ModelOps::is_loaded` and MoE pinned-stage
  restoration are enforced at compile time.
- Keep routed expert store scored layers and pinned stage layers in separate
  typed slot domains, and route direct-I/O reads through slice-bounded
  `io_split_slice`.
- Release sequence state GPU buffers through deferred reclamation
  (`DeferredGpuBuf` or `gpu_mark_to_free`), and initialize new cooperative
  passes parked rather than capturing a deletable active state pointer.
- Keep `unsafe` minimal, documented with `/// # Safety`, and confined to FFI,
  syscall, and raw-pointer callback boundaries. Never hold `&mut T` across
  callbacks or recursive re-entry.
- Keep the memory guard pool always active (`occupy_free_memory` stays on).
- Settings come from JSON files. Requests set their own sampling.
- No fixed times or thresholds in logic: use events or measured values. A limit
  on a wait that may never end is a setting with a default.
- Judge policies by measurement: the worst slowdown of any request. Changes
  must not slow down decoding or prefill. Speed results come from measured runs.
- A speedup keeps results the same, unless its setting says it approximates.
- When a feature fails in measurement, fix it. Do not switch it off.
- Assume nothing is installed: scripts set things up, and defaults name only
  eremite's own folders. No machine-specific paths.
- A model's "state" is what it keeps between calls; its "status" is what it is
  doing.
- Docs and comments describe eremite as it is, not its history.

## Style

- Plain English: short, flat sentences and familiar words.
- Every function, type, field, constant, and enum variant has a short comment.
  A field's comment goes above it. No examples, no references to other
  functions.
- A name says exactly what the function does, in the words of its comment.
- No unexplained numbers: name each one and give its reason.
- C/Objective-C shims in `core/objc/`: include guards, `static constexpr`
  constants, few globals, and explicit handle arguments.

## Commits

- Docs change in the same commit as the code they describe.
- Bug fixes: a test that fails first, then the fix.
- Messages: `type(scope): subject`, with a type such as feat, fix, or docs,
  then the problem, the change, results, tests, and limits.
