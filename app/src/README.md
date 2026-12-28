# Desktop implementation

See the [desktop guide](../../docs/app.md) for startup, controls and settings.
The app is an HTTP client. Build it separately from the server to keep
the core engine feature out of the window process.

- [main.rs](main.rs) creates the window and dispatches navigation.
  [chrome.rs](chrome.rs) and [controls.rs](controls.rs) use the
  [shared GPUI library](../../ui/gpui/README.md). [native.rs](native.rs)
  attaches the macOS menus and handles Dock activation.
- [live.rs](live.rs) follows the server and controls its lifecycle.
  [monitor.rs](monitor.rs) uses the [core samplers](../../core/src/view/samples.rs)
  for rates. [states.rs](states.rs) renders the tree and session reader
  whether the server is online or offline. [saved.rs](saved.rs) manages
  offline selection. [saved/store.rs](saved/store.rs) checks the directory
  lock, verifies saved files and protects rows used by other sessions.
  The [index reader](../../core/src/saved/index.rs) and
  [token decoder](../../core/src/decoding.rs) run without inference.
- [library.rs](library.rs) combines local metadata with the shared
  [catalog](catalog.rs) and [recognized model types](../assets/registry.json).
  Update the latter when the engine adds a family. [transfers.rs](transfers.rs)
  binds library actions to the verified [downloader](download.rs).
- [preferences.rs](preferences.rs) validates pending changes with the
  [configuration schema](config.rs) before saving. The [tag editor](cache_tag.rs)
  and server use the [same naming rules](../../core/src/saved/tag.rs).
  [clients.rs](clients.rs) handles Codex and shell configuration separately.

## Layout

[layout.rs](layout.rs) derives shared measurements from
[layout.json](../assets/layout.json) and [style.json](../assets/style.json).
A 26-point header control and two 12-point margins make a 50-point
header. The controls retain 32-point pointer targets. A 28-point reference
and a corner fraction of 0.28 give a 7.84-point corner. The selected tab
inset is one fourteenth of the control height. All four card corners use
the same offset from the control curve at every window position.

Server and settings actions occupy a fixed row below the scrolling page.
The row shares the state reader’s 28-point controls and 12-point top and
bottom insets. The sidebar selection casts a shadow from its own outline.

## Test windows

Use the [disk fixture](../../docs/app.md#inspect-the-same-fixture-manually)
to demonstrate Saved states in the normal app. The separate window-checks
example runs isolated interaction regressions with test data.
`--many-models` shows the overflow case with 48 additional simulated names. Pass `--models` to point a replay at its
fixtures. The fallback is `~/.eremite/models`. They do not connect to an existing
server or use the clipboard. Fixture model tests expect the chat, media
and decision checkpoints named by [samples.json](../assets/samples.json).
Only tests and the window-checks example compile the [simulated responses](simulation.rs).
The production target rejects the snapshots feature.

`make app-wired-test` verifies the ordinary release inputs and inventory,
then runs the Saved states scenario in a self-closing native window. The
launcher supplies the files. The [Rust replay](replay/saved_states.rs)
clicks painted controls inside GPUI and checks the resulting text and
pixels. It uses no external GUI automation. The native replay shares the
desktop source with the production target and requires a graphical session.

## Verification

```sh
make app-test
cargo build --locked --offline --release -p eremite-app --example window-checks --features snapshots
./build/cargo/release/examples/window-checks --smoke
./build/cargo/release/examples/window-checks --smoke --compact
./build/cargo/release/examples/window-checks --motion-check
./build/cargo/release/examples/window-checks --motion-check --compact
./build/cargo/release/examples/window-checks --review-check
./build/cargo/release/examples/window-checks --review-check --compact
./build/cargo/release/examples/window-checks --empty-check
./build/cargo/release/examples/window-checks --edges-check
./build/cargo/release/examples/window-checks --edges-check --compact
./build/cargo/release/examples/window-checks --layout-check
./build/cargo/release/examples/window-checks --layout-check --compact
./build/cargo/release/examples/window-checks --choice-check
./build/cargo/release/examples/window-checks --choice-check --compact
./build/cargo/release/examples/window-checks --visual-check
./build/cargo/release/examples/window-checks --visual-check --compact
./build/cargo/release/examples/window-checks --resize-check
./build/cargo/release/examples/window-checks --sidebar-check
./build/cargo/release/examples/window-checks --sidebar-check --compact
./build/cargo/release/examples/window-checks --library-check
./build/cargo/release/examples/window-checks --scale-check
./build/cargo/release/examples/window-checks --scale-check --compact
./build/cargo/release/examples/window-checks --kv-check
./build/cargo/release/examples/window-checks --kv-check --compact
```

The replays dispatch events inside a test window and close it automatically.
The motion check samples the actual positions of painted content between
clicks and checks the travel direction and intermediate frames.
The review checks measure the drawer, map, reader, playback and inventory.
The visual check measures the ring, bar joins and decision view. The resize
check counts CPU image builds and times Memory view construction at 24
size changes. It excludes layout, painting and display latency. The cache
check covers selection, copying, the expanded graph and both appearances.
During replays the preview routes copies to an in-memory string. It never
reads or writes the system clipboard.

The sidebar checks cover rail travel, both appearances, the status hint,
memory group totals, simulated transfer controls and reduced motion.
Snapshot checks compare the two panel outlines, verify that the footer
icons stay visible and measure straight and diagonal clearances around
the Fit button, close control and search field.

The scale check dispatches GPUI pinch, wheel and two-finger scroll events.
It checks scrollbar visibility at rest, during scrolling, on hover and
during a drag. It also checks that switching pages cancels the fade
timer, and verifies keyboard search and the positions of the graph and
its controls. The Library check requests focus for its own test
window. It measures the time to construct the list, the interval between
successive view builds and the number of new surface images while expanding
and collapsing a row. Inactive windows can have a lower redraw rate.

The edge check measures the header, sidebar, page and footer margins and the insets of
the last visible Library highlight. It also checks that the Server group
contains a visible Guard label. The snapshots cover the preview's drawing.
The native window buttons are outside the captured image.

The layout check samples header and sidebar colors, transition positions,
field and transfer spacing, and corner symmetry. The choice check injects
file and folder results, cancellation and errors in memory. It also exercises
zero, one and several eligible ranking models. It never opens a system
dialog or accesses the example paths.

The empty check supplies an in-memory inventory without scanning a folder.
Snapshot builds write the example's own frames under `build/gpui-server-*.png`.
These disconnected checks never contact the server.


For a connected check, use a private loopback endpoint and pass
`--live-check --config FILE --log FILE` with explicit, isolated files.
The check visits the dashboard, memory map, history, models and settings.
It reads the first session if the first model is a chat model. Use a
fixture endpoint with synthetic content. With `--test-start`, the check
expects an unused port, starts the adjacent server and waits for it to
stop. Keep the test server and app next to each other.
