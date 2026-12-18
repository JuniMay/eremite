---
name: eremite-checks
description: Choose and run Eremite builds, tests, checkpoint checks and performance comparisons. Use for changes to the Rust workspace, Metal kernels, native shims, packaging or project documentation.
---

# Build and verify Eremite

Work from the repository root. See [prerequisites](../../../README.md#quick-start)
and the [Makefile](../../../Makefile). Reuse `build/cargo`. Use
`CARGO_NET_OFFLINE=true` when the locked dependencies are cached.
Set `CARGO_BUILD_JOBS` to limit compilation.

## Choose the checks

Start with the affected tests. Include consumers when shared code changes.
Run `make format-check` and `make clippy` before finishing. Never format
Metal sources.

| Change | Checks |
| --- | --- |
| Core or model code | `make test` includes contract doctests. Use `make guard-test` for allocation or lifetime bugs. |
| GPU dispatch, Metal or native shims | `make gpu-test` runs Metal fixtures without checkpoints. Check the affected model on real weights too. |
| HTTP, scheduler or state cache | `make server-test` rebuilds the server. Set the relevant checkpoint variables for live coverage. |
| Desktop client | `make app-test` |
| Catalog or shared status fields | Check the app and server together. |
| Documentation | Check relative links, examples, settings, routes and benchmark units against their sources. Distinguish commands inspected from those run. |

For a focused test, pass its Rust name as the filter before `--`.
Use `-- --nocapture` to see tests that return early for missing fixtures.

## Checkpoints

Run one model process at a time. Check available memory and confirm each
path names a compatible checkpoint. A passing process with a skip message
does not establish model coverage. Check the executed test names and counts.

For example, set `EREMITE_CHECKPOINT` to the native DeepSeek V4.1 Flash-1214
directory. This tests packed verification, rejection and continuation at
every supported width.

```sh
cargo test --release --locked -p eremite-core --features engine --lib \
  model::deepseek::checkpoint_tests::boundary::model_deepseek_verification_widths \
  -- --exact --ignored --nocapture --test-threads=1
```

For integration tests use the [model suite](../../../core/tests/model/main.rs).
Set `EREMITE_QWEN4_MODEL` for this example.

```sh
cargo test --release --locked -p eremite-core --features engine \
  --test model qwen4:: -- --ignored --nocapture --test-threads=1
```

Other filters include `lfm3::` with `EREMITE_LFM3_MODEL`,
`engine_llm::model_inkling2` with `EREMITE_INKLING2_MODEL` and
`nemotron::model_nemotron_audio` with `EREMITE_NEMOTRON_MODEL`.
[MiniMax](../../../core/tests/model/minimax_h3.rs) tests specify the
files each component needs. Check the prerequisites of the selected
[DeepSeek tests](../../../core/src/model/deepseek/checkpoint_tests.rs)
for input files and memory overrides.

## Build and package

- Use `make cli`, `make server` or `make app` for one executable. `make build`
  builds all three separately. Keep the app free of the core engine feature.
- Use `make THREADS=pthread cli` to test the POSIX backend. The default
  is Grand Central Dispatch. Direct Cargo builds use `EREMITE_THREADS`.
- `make bundle` replaces the app and server executables and stages and
  signs `build/eremite.app`. It also runs `make searxng-check`, as does
  `make server-test`. This checks the Python launcher and, when installed,
  starts SearXNG on a separate socket for a health check. Set
  `EREMITE_SEARXNG_DIR` to require a particular installation.
- Verify the result with `codesign --verify --deep --strict build/eremite.app`
  and `plutil -lint build/eremite.app/Contents/Info.plist`. A running app
  or server can still be using an earlier executable.

## Performance

Match the checkpoint, inputs, sampler, seed, draft and lookup limits,
memory budget, reserve and cache conditions. Record actual cache capacity.
Alternate build order, repeat comparisons and check output bytes, including
reasoning. Report full prefill and emitted-token decode rates separately,
with the worst paired slowdown. For concurrency, report each request's
latency and total throughput. See [measurement definitions](../../../docs/performance/deepseek-v4.1-flash.md#method).
