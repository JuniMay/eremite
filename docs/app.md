# Eremite desktop

Build the macOS app with `make bundle` and open `build/eremite.app`.
The bundle contains the desktop client, its icon and the server executable.
The ad hoc signature is for local use. A copy in Applications stays at the
version you copied.

For development, `make app` builds the desktop separately from `make server`.
Keep the two programs in the same directory so the app can start the server.
The [GPUI library](../ui/gpui/README.md) supplies controls, geometry and motion.
The desktop reads the server over HTTP. It shares [view data](../core/src/view/)
with the server and links no inference engine.

## Startup and connection

On first launch, Eremite creates missing settings, an owner-readable API key
and an empty model list in `~/.eremite`. It leaves existing files in place.
Use an explicit settings file to work with another server.

```sh
build/eremite-app --config "$HOME/.eremite/server.json" --models "$HOME/Models" --log "$HOME/.eremite/server.log"
```

The server file names the address, port, timeout and optional key file.
When no file is named, the client reads `EREMITE_API_KEY`. The key stays
out of rendered content. The client uses loopback for a server listening on
`0.0.0.0`. See the [server guide](server.md#configuration-files) for formats.

When the server is offline, **Startup** shows the server program, settings
file and address separately. It checks the API key length and reports how
many configured model folders exist. **Startup log** shows the last local
startup output.
You can browse Library, change settings and inspect saved states while
stopped. Memory, History and active Models require a connection. If the
server stops on one of those pages, the app returns to Startup.

Use **Start server** to launch the adjacent executable. Starting replaces the
startup log. **Stop server** asks for confirmation. **Restart** saves edits,
requests shutdown at the current address, waits for the local process to
exit and reads the updated settings before launching the replacement.
The app sends termination signals only to its own child.

Closing the window or pressing Command-W leaves the app in the menu bar.
Click the Dock icon or use the status item to reopen it. The menu bar item
also opens Memory and Settings. Command-Q quits and requests server shutdown.
As in the previous app, quitting while connected can stop a server that was
started separately. Closing the window leaves it running.

## Dashboard

On macOS, the expanded sidebar uses native background blur. The folded rail
and the main page are opaque. Drag the right edge to resize the sidebar.
Drag past the fold threshold to switch to icons, or use the sidebar button.
The gear expands Server, Library, Tools, Clients and Appearance above the footer.
The sun or moon switches between light and dark. Hover over the status
dot for the address. The title bar and bottom action row stay in place
while the page scrolls. Start or stop the server at the bottom right.
Library and Saved states keep Refresh at the top. Choose the title bar
scroll treatment in Appearance.

Command-1 through Command-4 select Overview, Memory, History and Models.
Command-5 opens **Settings → Library**. Offline, Command-1 selects Startup
and Command-5 still opens Library. The other three shortcuts are inactive.

- **Overview** plots decode throughput. A request in prefill shows a
  progress bar for processed and reused tokens divided by prompt length.
  Other tiles show memory, GPU activity, SSD reads, draft acceptance,
  state usage, requests and recent log lines. Click a tile to inspect
  its readings on the right or follow its link to a full page.
- **Memory** shows a card for each model, plus Server, System and Free.
  Each model card groups its weights, experts, workspace and states.
  When an allocation is too small to label, a color key above the map
  combines the small allocations of that kind. On short windows the readings
  move beside the server button to preserve the height of the map. Hover a
  tile for its own size.
  Server includes the guard pool. System includes other programs and the
  file cache. Free includes the reserve. Wired and swap are separate counters.
- **History** shows the distinct time windows reported by the server.
  When Recent and History both span 60 seconds, one **1 min** control
  represents both. Activity plots decoding, GPU busy time, SSD reads,
  draft acceptance and lookup acceptance. The request list keeps active
  work and a bounded tail of completed work. Search the log by time,
  source or text.
- **Models** lists the running models. Scroll the row or hover just below it
  to reveal the scroll thumb. **All** searches the overflowing list.
  Chat models open on the state tree. Decision, image, video and audio
  models show their own activity and job counters.
- **Library** groups checkpoints by family. Select a checkpoint to see
  its files or edit its settings. The list and details scroll independently.
  Move the pointer near the right edge of a scrollable pane to reveal its
  scrollbar. It fades when you leave the edge and finish scrolling or dragging.

The app polls `GET /v1/status` and reads new lines from `GET /v1/log`.
A new server run or a different set of model IDs starts a new series.
A dash indicates that there is no measured rate yet.

### Session text and expert routes

Use the mouse wheel, pinch or Command-scroll to zoom around the pointer.
Drag or use two-finger scrolling to pan. **Fit** resets the viewport.
Select an endpoint to fetch its session text. Each session has its own
row even if it shares a prefix with another session. Drag the divider
between the tree and the reader to resize them. Formatted and raw text
have separate scroll positions. Wrapping follows glyph widths. Select
text with the mouse and use Command-C to copy the selection. **Copy**
takes the selection or the whole transcript. Visual line breaks never
change the copied text. Escape closes the panel.

The reader tracks a server model ID and session number across updates.
Unload and Delete operate on that identity. Deletion requires confirmation.
The next status refresh reflects the server's result.

**Experts** shows the latest routed token for each active request. Faint
cells show earlier picks. The counters and source bars count every valid
expert pick in the reported route history, including repeated picks. Each
bar covers one layer. Hover over the information symbol for the sample
size and how the grid handles overlaps.

### Saved states while stopped

Open **Saved states** from Startup or the sidebar. The app uses the saved
state directory in the last loaded server settings. A pending change to the
folder does not redirect removal.

Startup and **Models → States** use one model switcher, branch tree and
conversation reader. Select a model, then a branch. Drag the divider to
resize the reader. Search with Command-F and use Enter or Command-G for the
next match. **Formatted** and **Raw** both support selection and **Copy**.
**Details** shows snapshots and storage usage. Experts and unloading need
a running model.

The desktop reads token IDs from the selected index and decodes them with the
installed model's tokenizer. It checks the saved token mapping before showing
text. It never loads weights. Each uninterrupted run of media positions
appears as `[Media]` in both views. The index records positions, so the reader
can preserve token counts and message boundaries but cannot recover the
original media or distinguish adjacent items.

Older states have no recorded model name or token mapping. In an
**Unidentified** tab, use **Choose tokenizer…** to select a local model
for viewing. The button shows your choice and the tab keeps its name.
The window remembers that choice for the group. If a text token is missing
or a recorded mapping differs, choose a matching model. This choice never
reassigns a cache or enables reuse. The desktop saves no conversation text
in preferences.

The same disk ID in the same directory can follow the selection across a
restart. Live session numbers are temporary. An in-memory session that was
never saved is unavailable after shutdown.

**Delete state** requires confirmation in the reader. Escape cancels. The app
takes the server's exclusive directory lock for the scan and reacquires it
before removal. It checks index checksums and file references,
then removes the confirmed index and files that no other index references.
It leaves other states and unrelated files alone. If a lock is held, a file
is missing, a link replaces a file or an index has an unknown format, the
app stops without attempting repairs. Refresh after resolving the problem.

### Verify the saved-state reader

Run `make app-test` from the checkout with Python 3 available. The check
builds the ordinary release app and inspects Cargo's features and source
dependencies. It rejects test inputs and exercises the rejection with a
deliberately altered dependency list in memory. Rust tests also check the
shared disk path for replay shortcuts.

The [GPUI test](../app/src/saved/tests/disk.rs) starts with a fresh folder.
It clicks the normal controls and checks the labels and text in the rendered
accessibility tree. It replaces a saved index, clicks **Refresh**, and checks
that the reply changes. It runs without a native window or a server.

Run `make app-wired-test` on a Mac with a graphical session. This first
checks the normal release executable's inputs and model discovery. It then
opens the [native replay](../app/src/replay/saved_states.rs) in a separate
`window-checks` executable built from the same desktop source. Rust sends
events directly to that GPUI window and compares its own rendered frames
in memory. It needs no macOS Accessibility or screen recording permission.

Both runs use the same sequence of actions. They check the model tabs,
tokenizer selection and cancellation, recovery from decoding errors, both
text formats and a changed reply after **Refresh**. Closing the
window before the last check fails the run. Use the manual command below to
inspect the ordinary release executable interactively.

### Inspect the same fixture manually

After `make app-test`, open the release executable on synthetic data.

```sh
python3 -I -B scripts/saved-states-fixture.py --binary build/cargo/release/eremite-app
```

Omit `--binary` to inspect a previously built local bundle instead. The
[launcher](../scripts/saved-states-fixture.py) prints the process ID and the
settings path. Match that path on Startup if another instance is open.
The temporary home contains private settings, tokenizers, indexes and
placeholder files. Startup reports a missing `offline-test-key` in this
temporary home. The fixture deliberately omits the key so the client
stays offline without polling any server. The placeholder files support
discovery and reading state. Leave the fixture server stopped.

1. Open **Saved states** and select state 2 in **Unidentified 1**.
   Choose **Beta**. Its vocabulary lacks a text token. The button should
   read **Beta** and the tab should still read **Unidentified 1**.
2. Choose **Alpha**. Both **Formatted** and **Raw** should show one
   `[Media]` marker for the 994 media positions and “Saved text is visible.”
   Reopen the picker to check the selection.
3. Open state 4 in **Beta (mismatch)**. The recorded mapping differs.
   Choose **Alpha** to recover without changing the tab.
4. Open state 3 in **Alpha (fixture)**. The matching model should decode
   the conversation automatically.

Quit the window with Command-Q or press Control-C in the launcher's
terminal. The launcher removes its temporary files on exit. Use `--changed`
to replace the synthetic reply with “Saved text is updated.” Use
`--check` to compare two generated folders and verify discovery without
opening a window.

## Settings

Click the gear to expand the settings list or press Command-comma to open
Server settings. Use the bottom row to save, reset or restart.
Choose **Save** to write changes. **Restart** saves before
restarting the server. While stopped, **Start server** in Settings saves the
changes before launching. **Reset defaults** clears optional overrides on the
current page while preserving required paths, port and authentication settings.

For an optional number, click the checkbox or its label to enable editing.
The field on the right shows the amount and unit. When you clear the
checkbox, the field dims. Enabling it again restores the last valid amount
from this edit. In a narrow pane, long labels move above the field.
Use the folder icon in a path field to choose a file or directory.
Canceling leaves the previous path in place.

Drafts, idle unload and the disk budget use numeric zero when disabled.
Lookup, snapshot intervals and approximate prefill replay use the string
`"off"`.

Eremite checks for edits on disk before saving. It replaces each changed
JSON file by rename. The files are separate, so the pair is not a single
transaction.

- **Server** edits the address, key file path, memory budget, reserve,
  saved states, timeouts and queue limit.
- **Library** lists installed and available models. Manage the scan folders
  and download destination here. Each supported local checkpoint has
  [its own settings](#library).
- **Tools** edits search timeouts, SearXNG paths and result ranking.
  Select SearXNG or a complete decision model enabled in Library for the
  next start. You can choose it while stopped. If you disable or rename the
  selected ranker, choose its replacement before saving.
- **Clients** configures the Codex home, model, image generation and web
  search. **Save** records the home in the adjacent `clients.json`.
  **Set up Codex** writes the provider settings in that home. **Copy launcher**
  copies a shell function that reads the key by path. **Add to profile**
  writes the marked block to the supported shell profile. Review the
  [Codex guide](codex.md) before changing an existing setup.
- **Appearance** sets the expanded sidebar's transparency on macOS.
  The default is 16%. Use the arrow keys for one percentage point or
  Shift and an arrow for ten. Home and End select 0% and 100%.
  Choose the interface and fixed-width fonts independently. Both follow
  the system by default. The fixed-width face applies to paths, addresses,
  cache tags, request IDs, commands and raw messages. **Scroll edge** offers **Fade** (the default) and
  **Line** for the fixed header and the independently scrolling Library
  columns. Profiles that previously selected Shadow open with Fade.
  **Reset defaults** resets the fonts, transparency and scroll edge.

### Desktop preferences

Eremite automatically saves appearance, model folders and the download
destination in `desktop.json` beside the selected server configuration.
The default is `~/.eremite/desktop.json`. Changing Library folders writes
`folders` and `destination` together. A default inferred on launch does
not create a preference file.
Changing these preferences never requires restarting the server. The app
checks the file for outside edits before replacing it. If the file is
invalid, correct the reported issue and reopen the app to load it.

### KV cache tags

Open **Settings → Library → Models**, choose a checkpoint and open
**Settings**. **Cache tag** shows the name the server will use after
you save and restart. Automatic names follow the checkpoint folder
and selected experts. Changing **Name in requests** leaves the tag alone.

Open the arrow in **Cache tag**. Search by tag, model ID, checkpoint
or expert filename. Select a result or enter a new name. The list includes
tags from `models.json` even for checkpoints outside the Library, along
with pending edits. A name appears once, and case matters. **Automatic**
or **Reset** restores naming from the selected weights.

When several models use a tag, the field lists the checkpoints and their
selected experts. **Saved** means the assignment is in the configuration.
**Pending** means it is an edit in this window. These labels describe the
settings. They do not report cache hits. The picker never reads saved
conversations.

**Sharing across quantizations can change answers.** For example, select
`qwen4-35b-a3b` for both Qwen4 FP8 and NVFP4, keeping **FP8 state
compression** the same on both. A custom tag stays in place when switching
between native and GGUF experts. Incompatible states are skipped.

If automatic names collide, choose **Use tag** to adopt the displayed
name explicitly or enter a different name. For configurations containing
the retired `state_sharing` option, reset or edit the tag before saving.
See [saved state matching](server.md#sessions) for layout requirements.

## Library

Open **Settings → Library** or press Command-5. Two tabs divide the work.

- **Models** groups checkpoints by family. Use the filter beside **Search**
  to find supported models, available downloads, local files or missing
  components. Use the arrow keys and Enter to select a filter. Escape or
  a click outside the menu closes it. **Files** and **Settings** apply to
  the selected checkpoint. Switching checkpoints slides the details in
  list order. Each checkpoint keeps separate scroll positions for both tabs.
- **Folders** lists your model directories. **Add folder…** opens a chooser.
  Choose one directory under **Download new models to**. This setting
  applies to future downloads. It never starts a transfer or moves files.
  To remove the destination, first choose another folder. **Remove** only
  removes the reference from Library. Pause transfers before changing the
  destination or removing a directory.

**Refresh** checks every directory for added, removed and changed files.
The app reuses classifications when names, sizes and manifest metadata
are unchanged. Adding a folder reads only the new directory. Changing the
destination reuses the directories already in memory.

Without saved folders, the app uses a recognized catalog entry from
`models.json` or falls back to `~/.eremite/models`. Use `--models` to
set the launch destination. The `--inventory` command uses the same folders
and does not start the server. The catalog lists available downloads. The
scanner reads filenames, sizes, model metadata and shard indexes. It can
recognize local revisions outside the catalog.
File presence does not guarantee loadability or verify file digests.
A server can also report a model outside the scanned folder.

Saving an enabled checkpoint separately records its model and auxiliary
paths. Removing its Library folder leaves that server configuration intact.

Expand a family and select a checkpoint. **Files** shows its location,
support, local parts and available downloads. Click a catalog part name to
open its repository. **Download** starts a separate worker. Pause stops it.
Resume checks which files can be reused. The app refreshes the inventory
when a transfer finishes. Quitting stops outstanding transfers.

**Settings** is available for installed, recognized checkpoints. Enable a
model to include it on the next start. Review context length, draft proposals,
cache policies and media files. The app uses checkpoint metadata when the
server is unavailable. FP8 KV compression is a Qwen4 option. Saving a removal
asks you to confirm by saving again. Entries outside the scanned inventory
stay in the models file.

### DeepSeek auxiliary weights

Keep the native checkpoint. Under **Files**, local GGUF sets appear as
auxiliary files. The list groups numbered shards and reports file counts.
**Use experts** fills the path to the single file or first shard in the draft.
The Files tab can offer a set with an available first shard even if
another shard is missing. That shard may contain only unused tensors. The engine checks the required
tensors when loading. Check the revision before saving. **Use native**
clears the override. You
can also choose a file directly under **Settings**. Unassigned files have
their own GGUF group. The app does not infer tensor compatibility or create
download recipes from filenames. See [GGUF validation](server.md#deepseek-gguf-experts)
for required and optional tensors.

## Downloads

`build/eremite-app --download FAMILY PART --models FOLDER` downloads one
part of the catalog into the models folder, FOLDER: FAMILY is a family's
name and PART a part's id, as `scripts/models.json` gives them. It opens no
window. The Library's Download starts the same download, with the Library's
models folder, and reads its news. It runs Hugging Face's own Rust client,
hf-hub, in a process of its own, so that a stop, which ends the process,
ends every transfer at once.

First it resolves one commit revision per repository on the Hub, lists the
files at that pinned revision, requires a verifiable content digest for every
selected file (SHA-256 for LFS/Xet files, Git blob SHA-1 for Git files), and
checks the files that the part's download takes against the repository's folder
under FOLDER, such as `FOLDER/maker/model`:

- a file as long as the Hub's whose content digest matches the pinned revision
  is whole and stays;
- a shorter file, or a same-length file whose content digest does not match,
  stays untouched on disk while its replacement downloads into a hidden
  `.eremite-staging` subfolder and passes length and digest verification; once
  every file for that repository passes verification, the staged replacements
  move into place atomically;
- a longer file, or one that is not a file, stays as it is, and the download
  names it when it ends;
- a missing file downloads into `.eremite-staging`, passes length and digest
  verification, and moves into place atomically;
- hf-hub's `.incomplete` file beside a file and any stale `.eremite-staging`
  folder from a stopped download are deleted before new transfers begin.

Nothing else in the folder is touched. If the Hub supplies no verifiable
content digest for a selected file, the download fails before changing files on
disk. hf-hub fetches the files one at a time from that pinned revision, by Xet
where the Hub stores them so, else over HTTPS: a batch of Xet files would take
its names only once the whole batch is done, so that a stop would lose every
file of it. A stop leaves working files intact and at most one partial file in
`.eremite-staging`, which the next download clears before retrying.
For a gated repository, it takes a token from `HF_TOKEN`, or from Hugging
Face's token file, `~/.cache/huggingface/token`, as Hugging Face's own tools
do; the download neither shows nor keeps it.

The download tells its news on its output, a line of JSON each: `Started`
with the bytes of all the part's files on the Hub, and the bytes and the
files to fetch, `Progress` with the bytes fetched so far, then `Finished`
with the files kept that differ from the Hub's, or `Failed` with why it
stopped. It exits with 0 when every file is fetched, 1 when it fails, and 2
when its output is gone, as when the app that reads it quits.
