# Eremite desktop

Build the macOS app with `make bundle` and open `build/eremite.app`.
The bundle contains the desktop client, its icon and the server executable.
The ad hoc signature is for local use. A copy in Applications stays at the
version you copied.

For development, `make app` builds the desktop separately from `make server`.
Keep the two programs in the same directory so the app can start the server.
The [GPUI library](../ui/gpui/README.md) supplies controls, geometry and motion.
The desktop reads the server over HTTP. It shares [view data](../core/src/view/)
with the terminal interface and links no inference engine.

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

When the server is offline, Overview checks the executable, configuration,
key and model folders. Use **Startup log** to inspect the latest local
startup output. Library and Settings work with the server stopped.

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

Use the sidebar button to collapse or expand the navigation. The gear and
sun or moon sit at the bottom left. Hover over the status dot for the
connection state and address. The appearance button changes the page and
the native window frame together. Command-1 through Command-5 select pages.

- **Overview** shows throughput, memory, GPU activity, SSD reads, draft
  acceptance, state usage, requests and recent log lines. Click a tile to
  inspect its readings on the right or follow its link to a full page.
- **Memory** draws the server's memory allocations as a treemap. Each model
  groups weights, experts, workspace and states. Server includes the guard
  pool. System includes other programs and the file cache. Free includes
  the reserve. Wired and swap values are separate counters.
- **History** uses the server's sampling intervals. Now, Recent and History
  select the reported time windows. Activity includes decoding, prefill,
  GPU busy time, SSD reads and both sources of speculative proposals.
  The request list keeps active work and a bounded tail of completed work.
  Search the log by time, source or text.
- **Models** lists the running models. Scroll the row or hover just below it
  to reveal the scroll thumb. **All** searches the overflowing list.
  Chat models open on the state tree. Decision, image, video and audio
  models show their own activity and job counters.
- **Library** reads the model directory. Use **Choose folder** to switch
  the directory for this window or **Refresh** to scan again.

The app polls `GET /v1/status` and reads new lines from `GET /v1/log`.
A new server run or a different set of model IDs starts a new series.
A dash indicates that there is no measured rate yet.

### Session text and expert routes

Use the mouse wheel, pinch or Command-scroll to zoom around the pointer.
Drag or use two-finger scrolling to pan. **Fit** resets the viewport.
Select a branch to fetch its session text. The reader has its own scroll
position and formatted and raw presentations. Select text with the mouse
and use Command-C to copy the selection. **Copy** takes the selection or
the whole transcript. Escape closes the panel.

The reader tracks a server model ID and session number across updates.
Unload and Delete operate on that identity. Deletion requires confirmation.
The next status refresh reflects the server's result. **Experts** displays
the latest routes reported by active requests, including recent selections,
memory hits, read-ahead, late reads, substitutions and reads from disk.

## Settings

Open the gear or press Command-comma. Use **Save** to write edited values,
or **Restart** to save and restart the server. Unsaved changes remain local
to the window. **Reset defaults** clears optional overrides on the current
page while preserving required paths, port and authentication settings.
Eremite checks for edits on disk before saving. It replaces each changed
JSON file by rename. The files are separate, so the pair is not a single
transaction.

- **Server** edits the address, key file path, memory budget, reserve,
  saved states, timeouts and queue limit.
- **Models** edits installed checkpoints. Enabling a model resolves the
  paths in its catalog recipe. Non-catalog checkpoints use their local
  path. Review context length, draft proposals, cache policies and media
  files. For DeepSeek, keep **Checkpoint** in **Experts file** for native
  weights or choose the first [GGUF shard](server.md#deepseek-gguf-experts).
  Clear the field to restore native weights. The app reads the family from the
  checkpoint configuration even while the server is offline. FP8 KV
  compression is a Qwen4 option. Saving a removal asks you
  to confirm by saving again. Entries outside the selected inventory stay
  in the models file.
- **Tools** edits search timeouts, SearXNG paths and result ranking. Choose
  SearXNG or select an eligible running decision model.
- **Clients** configures the Codex home, model, image generation and web
  search. **Save** records the home in the adjacent `clients.json`.
  **Set up Codex** writes the provider settings in that home. **Copy launcher**
  copies a shell function that reads the key by path. **Add to profile**
  writes the marked block to the supported shell profile. Review the
  [Codex guide](codex.md) before changing an existing setup.

## Library

The models folder comes from `--models`, a recognized catalog entry in
`models.json` or the default `~/.eremite/models`. The catalog names the
available downloads. The scanner reads filenames, sizes, model metadata
and shard indexes. It can recognize local revisions outside the catalog.
File presence does not guarantee loadability or verify file digests.
A server can also report a model outside the scanned folder.

Expand a model for its path and parts. Click a catalog part name to open
its repository. **Download** starts a separate worker. Pause stops it and
Resume checks which files can be reused. The app refreshes the inventory
when a transfer finishes. Quitting stops outstanding transfers.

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
