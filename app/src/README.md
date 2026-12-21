# Server page prototype

This native example uses [eremite-gpui](../../ui/gpui/README.md). It runs separately
from the installed app. The only live information is a read-only inventory of
model files. Server activity, configuration, sessions, client setup and download
progress are local examples. Closing the window discards edits.

Run from the repository root with a models folder.

```sh
cargo run --locked --offline --release -p eremite-app -- --models "$HOME/Models"
```

With no argument the example uses the Models folder in the home directory.
Use `--inventory` to print the inventory and exit without a window. The
columns give name, kind, file status, family recognition, catalog availability
and eligibility for simulated serving.

## Try the workflow

- The window opens at 1000 × 650 points. On macOS the native window
  buttons sit above the navigation. Drag the open part of the page header
  to move the window. Command-Q closes it. Use `--compact` to open at
  780 × 556 points.
- The sidebar button beside the window controls toggles labels. The sidebar
  starts at 152 points in a wide window and 52 points in a narrow one.
  The toggle follows the right edge of the expanded rail. When collapsed
  on macOS it leaves room for the window buttons in the shared header.
  The sidebar tint reaches behind those buttons and fades into the page
  on collapse. The header is 50 points tall at the default scale. A manual
  choice lasts until the window closes. Command-1 through Command-5 jump
  to the five server tabs.
- The bottom row pairs Settings and the sun or moon on the left with a
  status dot on the right. Settings changes to a back arrow inside the
  settings pages. Click the sun or moon to switch appearance. Hover for
  the action name or the simulated server status and address. Collapsing
  the sidebar stacks the icons with Settings at the bottom.
- Click an overview chart, table or reading to inspect it on the right.
  The action at the bottom opens its section. On narrow windows the panel floats
  over the grid. Escape closes it.
- The overview groups GPU load, SSD reads, draft acceptance and state
  memory in one strip. Each reading opens its own details. Vertical
  navigation slides between pages. Horizontal selectors move the pane underneath them.
- **Memory** shows one allocation map. Each model contains its weights,
  experts, workspace and states. Only the four outside corners of each
  group of cells are rounded. Hover over any region to see its full
  name and size. **Server** contains runtime overhead and the releasable
  [guard pool](../../docs/server.md#memory). The server holds that
  memory until another workload needs it. **System** covers the operating
  system, other apps and both parts of the file cache. **Free** separates
  the reserve from unreserved pages. Wired pages already count toward
  usage. Swap is on disk. The Overview ring and its detail pane use the
  same byte counts as the map. The center counts all nonfree pages.
- **Models** expands the selected pill to show its name. Other models show
  an icon. Hover for the full name. If the row overflows, scroll or use
  the previous and next buttons. The horizontal scrollbar fades after
  scrolling. Hover just below the models to reveal it and drag the thumb.
  The graph stays in place as the scrollbar appears. Leaving Models stops
  the scrollbar timer and keeps your position. **All** searches names
  and aliases. Use the arrow keys and Return to choose a result.
  Escape closes the picker without changing models.
- To try a longer strip, add `--many-models` to the preview command.
  When there is an active model, the preview starts on Models with 48 extra
  names sharing the first workload. These names appear only in the model
  selector. Numbers distinguish these samples. They leave the inventory,
  memory figures and decision model picker unchanged.
- **Models → States** opens the full-width key-value (KV) cache tree for
  a chat model. Fork labels show shared token counts. Hover over a run
  for its range. Dotted paths live on disk.
- Pinch on a trackpad, turn the mouse wheel or use Command-scroll over
  the tree to zoom around the pointer. Drag or scroll with two fingers
  to pan. The **+** and **−** buttons zoom around the center. **Fit** or
  the zero key restores the whole tree.
- Click a terminal branch or its label to open its transcript on the
  right. Close the panel with **×** or Escape. The tree retains its zoom
  and pan position. The transcript opens at the latest reply. Use the
  wheel, trackpad, scroll thumb or Page Up and Page Down to read earlier
  messages. Formatted and Raw keep separate positions.
  Raw includes the role tokens and uses a measured monospaced font.
  Drag to select, Shift-click to extend and press Command-C to copy.
  Command-A selects the whole presentation. **Copy** copies the selection
  or the entire presentation when the selection is empty. Soft wraps add
  no newlines. Control works in place of Command for copy and select all.
- **d1-2B** shows an example decision batch. It has no persistent chat
  state in this engine, so the preview hides session and decoding settings.
- **Models → Experts** plays a deterministic route sample for each token.
  Pause holds the current sample. Step advances one token and pauses.
  Reduce motion disables automatic playback and snaps transitions.
  Switching to another view stops the route timer.
- In **Library**, **Choose folder** reads a different models directory.
  This runs the same metadata scan as **Refresh** in the background.
  Canceling or encountering a scan error leaves the current inventory in place.
- Expand a **Library** row to see the local path and any required parts.
  Complete, single-part models only show their path and size. Click again
  during motion to reverse the expansion. Use **Refresh** after changing
  the folder contents. A part lists the missing file count, first missing
  filename, size and action. **Download** starts a simulation. Its progress
  appears only after it starts. Pause, resume or replay the transfer
  without changing any files.
- **Settings** at bottom left or Command-comma opens a full page.
  **Models** lists only recognized checkpoints with complete local files.
  Change **Serve on restart**, then choose **Restart**.
  The simulation updates its active list. Time series and request examples
  remain fixtures. No command starts or signals a process.
- A folder icon in a setting opens a [native chooser](paths.rs) for the
  appropriate type of file or folder. Choosing a path fills that field
  in this window. The preview does not open the selected file or save
  settings. You can type paths directly, including a socket that does
  not exist yet.
- In **Settings → Tools**, **SearXNG** keeps the search engine's order.
  **Decision model** opens the list of complete decision models in the
  simulated running set. Select one to see its serving ID under the label.
  If the list is empty, enable a decision model in **Settings → Models**
  and restart the simulation.

## What the inventory establishes

[The catalog](../../scripts/models.json) gives download sources, required
parts and model recipes. File detection checks nonempty paths, the catalog's
wildcard requirements and every referenced weight shard. Shared components
are checked per recipe. A local revision at another path remains a separate
entry. Unlisted folders with model metadata or weights can appear even if
the catalog offers no download.

[The registry snapshot](../assets/registry.json) maps the model types recognized by
[the engine](../../core/src/model/mod.rs) to example controls and draft
limits. This snapshot can drift. A production client should consume a shared,
engine-independent descriptor or server capability response. File presence
does not prove integrity, supported precision or loadability. No weight
contents are read. No hashes are verified. Discovery skips hidden entries,
symbolic links and directories below seven levels of nesting. The reader
limits JSON manifests to 32 MiB. File sizes are local estimates, and the
same shared part may appear in more than one model.

## Layout and movement

[layout.rs](layout.rs) resolves page measurements from the example's
[sample grid](../assets/samples.json) and [control style](../assets/style.json). The sidebar,
card insets, settings fields, table columns and header controls share
these measurements. The grid gap supplies a 12-point outer margin on
all four sides of each pane. The header contains 26-point buttons and a
15-point title. Navigation uses 14-point icons. The sidebar and header
buttons retain 32-point pointer targets. Overview fills the
remaining height. Short lists keep their natural height.

Change `geometry.corner` in [style.json](../assets/style.json) and rebuild the
example to adjust the shared radius. The preview uses a 28-point control
as its reference, so 0.2 gives a 5.6-point radius throughout. Nested
outlines add their inset to that curve. Overview and the session reader
use the same frame as their adjacent panels. Close buttons follow the
control radius. Circles and model pills keep their round ends.
`geometry.tab_inset` controls the selection gap separately. The default
here is one fourteenth of the strip height, or 2 points on a 28-point strip.

Library and Settings use a lighter outer rule than
their dividers. Highlights and selections use the same inset on all sides.
The disclosure arrow has its own space inside the trailing text boundary.
Each settings row leaves the same clearance above and below its contents,
including the final row. The gap to the right of a field matches the
8-point gap under the last field. Field widths depend
on the type of value and the space available. The [library transitions](../../ui/gpui/src/transition.rs)
own the timing, direction, clipping and interrupted motion. The view
supplies the active index and the available space. Navigation, titles
and the Settings footer slide together. The preview uses critically
damped motion and honors Reduce motion.

The [memory map](memory.rs), [session tree](states.rs) and [reader](reader.rs)
use the [existing shared view code](../../core/src/view/). The dependency
is limited to examples and tests with the engine disabled. The simulation
uses [local messages](../assets/sessions.json) and [sample allocations and route
parameters](../assets/samples.json). No real session text or expert activity is read.

## Verification

```sh
cargo test --locked --offline --release -p eremite-app
cargo build --locked --offline --release -p eremite-app --features snapshots
./build/cargo/release/eremite-app --smoke
./build/cargo/release/eremite-app --smoke --compact
./build/cargo/release/eremite-app --motion-check
./build/cargo/release/eremite-app --motion-check --compact
./build/cargo/release/eremite-app --review-check
./build/cargo/release/eremite-app --review-check --compact
./build/cargo/release/eremite-app --empty-check
./build/cargo/release/eremite-app --edges-check
./build/cargo/release/eremite-app --edges-check --compact
./build/cargo/release/eremite-app --layout-check
./build/cargo/release/eremite-app --layout-check --compact
./build/cargo/release/eremite-app --choice-check
./build/cargo/release/eremite-app --choice-check --compact
./build/cargo/release/eremite-app --visual-check
./build/cargo/release/eremite-app --visual-check --compact
./build/cargo/release/eremite-app --resize-check
./build/cargo/release/eremite-app --sidebar-check
./build/cargo/release/eremite-app --sidebar-check --compact
./build/cargo/release/eremite-app --library-check
./build/cargo/release/eremite-app --scale-check
./build/cargo/release/eremite-app --scale-check --compact
./build/cargo/release/eremite-app --kv-check
./build/cargo/release/eremite-app --kv-check --compact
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
The server is never contacted.
