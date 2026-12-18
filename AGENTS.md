# Eremite

Eremite runs local models on Apple silicon. [Core](core/src/) owns inference
and Metal, the [server](server/src/) schedules requests and serves HTTP,
and the [desktop app](app/src/) is an HTTP client. See the [README](README.md)
for setup and the [server guide](docs/server.md) for behavior.

Use [eremite-checks](.agents/skills/eremite-checks/SKILL.md) to build, test
and benchmark. Use [eremite-troubleshooting](.agents/skills/eremite-troubleshooting/SKILL.md)
to diagnose a running system. Build the app separately from the server
so the app never enables the core engine feature. Run one model process
at a time. Keep formatting and strict Clippy checks clean. Never format
`.metal` files.

## Engine invariants

- Register each family through the [model registry](core/src/model/mod.rs).
  Use Rust types to enforce who owns each resource and when a model
  is ready to run.
- Keep the memory guard enabled. Protect idle headroom from file-cache
  growth. Yield memory proactively as other apps need it and regrow
  within the budget and reserve. Limit GPU mappings independently of
  the RAM cache. See [memory management](docs/server.md#memory).
- Keep separate Rust types for reusable expert slots and slots reserved
  for specific draft experts. The cache scores reusable slots to choose
  which expert to evict. If it releases a reserved buffer while idle,
  restore the expert to its own slot before marking the model ready.
- Use `io_split_slice` to check that each direct read fits its destination
  buffer, including any padding needed for alignment.
- Free sequence buffers only after the GPU finishes using them. Use
  [scoped encoders](core/src/traits.rs) to close each group of parallel
  commands. Overlap independent work only. Use barriers to make dependent
  commands wait for earlier results.
- A cooperative pass can pause while it waits for GPU work or disk reads.
  Start each pass with empty sequence state and token history. Never save
  a pointer to state that could be freed before the pass starts or resumes.
- Limit `unsafe` to calls into foreign code, system calls and callbacks
  that use raw pointers. Document it with `# Safety`. Never hold a mutable
  borrow across callbacks, pass switches or recursive entry.
- Read settings from JSON. Requests control sampling. Use events or
  measurements instead of fixed delays or thresholds. Give potentially
  unbounded waits configurable limits with defaults.

## Changes

- For bugs, reproduce the failure, add a regression test and confirm it
  fails, fix the cause, then repeat the reproduction and relevant tests.
  Keep the regression test.
- Preserve results unless a setting explicitly enables approximation.
  Measure prefill and decoding separately. Neither may slow down.
  Report the worst per-request slowdown. Fix a failing feature instead
  of disabling it.
- Write portable scripts that set up their prerequisites. Default to
  Eremite's own directories. Keep machine-specific paths out of the repo.
- Describe current behavior in plain English. Explain specialized terms
  on first use. State is what a model keeps between calls. Status
  describes current activity.
- Give each function, type, field, constant and enum variant a short
  comment matching its name. Put field comments above fields. Omit
  examples and references to other functions. Name and explain numbers.
- Use include guards, `static constexpr` constants, few globals and
  explicit handles in native shims.
- Commit related code, tests and docs together. Use `type(scope): subject`
  and explain the problem, change, checks, results and limits.
