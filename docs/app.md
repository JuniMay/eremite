# The desktop app

The [replacement dashboard](../app/src/README.md) currently runs in isolation.
The following describes the server and client behavior for the connected build.

`make app` builds `build/eremite-app`, eremite's desktop app for macOS. It is
written in Rust with GPUI, the UI framework of the Zed editor. It shows what
the server does, with the same views as the server's terminal UI, and keeps
an item in the menu bar.

`make bundle` builds `build/eremite.app`: the app as a Mac app, with the server
inside it, next to the app's program, where the app looks for it. Finder, the
Dock and Spotlight open it, and it shows the app's icon from the start. It moves
to Applications whole, but a copy there keeps the build that it was made from.
It is signed ad hoc, which suits the Mac that built it and no other.

GPUI compiles its Metal shaders when the app starts (its `runtime_shaders`
feature), as the engine compiles its kernels, so a build needs no Metal
toolchain. The app links no engine code: it reads the server over HTTP.

## Component library

The [component library and gallery](../ui/gpui/README.md) use GPUI 0.3.
The desktop app uses the same controls and windowing version. The
[terminal interface](../server/src/ui/) uses Ratatui. The app and the
terminal interface share [view data](../core/src/view/), independently
of their controls.

## The server it reads

The app reads the server's own settings file: the one that
`build/eremite-app --config FILE` names, else `~/.eremite/server.json`, the
server's default, and the models file beside it, `models.json`, which lists
the models that the server serves (`docs/server.md`, Settings). From the
settings file the app takes:

- the server's `host` and `port`; a server on `0.0.0.0` is reached on
  `127.0.0.1`;
- the API key, from `api_key_file`, else from `EREMITE_API_KEY`; the app never
  shows it;
- `http_timeout`, the time that one request may take;
- `tui_history_window`, the seconds that the history charts span.

Once a sample of the history charts, as the terminal UI does, the app asks
`GET /v1/status` (`docs/server.md`, Status) for every model's status, and adds
the answer to the samples that the views draw. It reads a model's status, and
computes its figures, with the terminal UI's own code (`core/src/view/`). Until
the server answers, a sample is `tui_history_window` over the charts' 120
columns; after, the app takes the server's `sample_seconds`. After each status,
it asks `GET /v1/log` for the log lines that it has not read, and keeps as many
of the newest as the server keeps; after the server starts again, it keeps only
the new run's.

## The window

The window's header holds the app's name and a row of five tabs: Overview,
Memory, History, Models and Library. At its right, it says what the server
does: Serving, with how many requests run and wait; Starting, with the seconds
since its start; Stopping; Stopped; Ended with an error; Not reachable, while
the app gets no status: no answer in time, an answer that it cannot read, an
error, or a settings file that it cannot read; or Connecting, before its first
answer. The footer gives the server's address, and why the server gives no
status while it gives none, and holds Settings and the button that starts or
stops the server (Running the
server). The accent, for the chosen tab and for what is on, is a warm brown.
Tiles, cards, groups, lists, the boxes of the logs and the code's box have
smooth corners:
each corner eases in from its straight edges, as the app's icon and a Mac's
windows do, rather than bending at once as a circle's quarter does. Fields,
segments and pills keep plain round corners, at their small radii.

The app's icon, `app/icon/eremite.svg`, is a sandstone tile with smooth corners
and a wide arch, with a flame in the dark cave inside it. It sits on macOS's
icon grid: the tile spans 824 of the canvas's 1024 points. The Dock shows it
while the app runs. The menu bar glyph, `app/icon/menu-bar.svg`, is the arch's
outline and the flame alone, 18 points wide, a template that macOS draws in the
menu bar's color.

The app's menu in the menu bar holds Settings (⌘,), which opens the Settings
window or brings it forward, Services, and Quit eremite (⌘Q). Its Edit menu
holds Cut, Copy, Paste and Select All, for the text fields.

The window's close button hides the window rather than closing it, so that the
app runs on, with its views and its downloads. A click on the Dock's icon while
no window shows brings the window back, as Open eremite in the menu bar item's
menu does. Quit eremite ends the app. While the server runs or starts, Quit
first stops it, as Stop server does; the app does not wait for the server to
end.

The views show rather than explain: they have no keys and no notes about
themselves. When the pointer stops on a tile, a part of a bar, a run or a
mark, a tooltip by the pointer tells what it is; it fades in, fades out when
the pointer moves again, and clears immediately on click, scroll, or leaving
the window. The pointer has stopped once it stays still for at least macOS's
`NSInitialToolTipDelay` default (or 700 ms when unset) and longer than the
longest gap between recent moves (or a tooltip's fade until two moves tell a
gap): a slow hand's moves come further apart than the frames, so a frame
without a move does not end a move. Empty tooltip text claims no hover.
A tooltip shows in the window that the pointer stopped in, the Settings
window too, and in no other. Each view's first row sits a gap below the tabs.

Changes fade rather than jump, over 150 ms: a view fades in when its tab is
chosen, and a session's text when it arrives. A tab, a chip, a session's
label or a mode that becomes chosen fades from its plain colors to the
accent's, and keeps its size: only its colors change.

Bars end round, and the parts of a bar meet in round joints; resting the
pointer on a part shows what it is and its size. A chart's columns touch,
with their edges on whole points, so that no seam shows between them.

Each part that scrolls up and down has a scroll bar while its content is
taller than it, and none while its content fits. The bar is a thin round
thumb in a gutter at the part's right, the margin or padding there, so that
it never covers the content: as long as the share that shows, at the place
of what shows. Dragging the thumb scrolls the part;
a press beside the thumb moves the thumb's middle there, and the drag goes
on from there. While the pointer is on the bar, the thumb is wider and
darker, on a light track. The parts are the session's text, the tree of
sessions, the map of experts, the log, the requests in Overview and in
History, the Library, the server's log on its card, the lists of dropdowns,
and the Settings window's pages and list of models.

## The menu bar item

The app keeps an item in the menu bar, with the arch's glyph, while it runs,
whether or not its window shows. Its menu first says what the header says of the
server: its state, over what the header adds; a click on it shows the window.
GPU memory follows, while the server answers: the memory in use of its limit, as
Overview's GPU memory tile gives it; a click on it shows the Memory tab. Then
come Open eremite (⌘O), which shows the window; Start server or Stop server, as
the footer's button says, dimmed while it does nothing; Settings (⌘,); and Quit
eremite (⌘Q). The menu follows the server while the window is hidden too.

## Overview

Overview shows the work and the memory of the whole system, the requests that
run or wait, and the server's log, with the terminal UI's figures:

- GPU busy: the share of the models' decoding time in which the GPU was busy;
  and SSD read: the GB per second that the server read from the SSD. Each tile
  shows the mean over the "now" window, the recent mean and the mean since the
  start, and the history window as columns.
- Draft accepted (shown while a model has drafting enabled or has offered draft
  tokens): the token-weighted share of draft-head proposals kept over the "now"
  window, the recent and since-start averages, a 0% to 100% history column
  chart, and a tooltip with exact accepted-of-offered counts and mean kept
  tokens per pass.
- GPU memory: what all programs use against the GPU's limit, and the
  server's own memory, over a bar of all models' experts, their weights and
  the rest, against the GPU's limit, or the memory installed when the GPU has
  no limit.
- States: all models' states in memory and the saved states on the SSD, over
  a bar of each model's states in its color. The bar's whole is the largest
  state room of a model (`docs/server.md`, Memory): the most that one model's
  states may take. A model without states has no part.
- Requests: every request that runs or waits, of every model: its number, its
  model, its session, what it does, how far its prefill or its image is (the
  layer or the step of all), its speed and its amount. Every status has the
  same width, so the progress bars line up. The progress takes the room that
  the other columns leave, so that every column shows in the narrowest window.
  Five rows show, and the list scrolls past them.
- Log: the server's log lines, the newest at the bottom, each with its time,
  what it is about (a model's id in a shade of its color, or "server") and its
  text, which wraps onto more lines where it is longer than the row. Lines
  that do not fill the box start at its top. Chips
  choose whose lines show: all, one model's
  or the server's own; when they do not all fit, their row scrolls sideways
  with round arrows at its ends, as the Models tab's chips do. A search
  field keeps the lines that contain its text,
  in any case. The search field is round, filled gray until it edits, with a
  magnifier at its left and, while it holds text, a button that clears it.
  A click elsewhere in the window ends its editing.
  While the list shows its newest line, it follows the new ones; after a
  scroll up, it stays where it is.

GPU busy and SSD read show the history window under their figures, as
columns, one a sample, the newest at the right. The bars of GPU memory and
States are as tall as those columns. A bar gives each part's size in GiB
inside it, with the part's name after the size where both fit, else the size
in GiB, else the size alone, in white or near-black, whichever reads better
on the part. Resting the pointer on a part tells what
it is and its size; on the track, the memory free or the room left.

## Memory

Memory shows the Mac's installed memory. A bar at the top holds each model's
memory, in its color, then the room left under the models' limit, on a track
of the memory installed. Under it is a map of tiles, each as large as its
bytes. The tiles, their bytes and their layout are the terminal UI's
(`core/src/view/`).

- Each model is a group outlined in its color, with its name above its parts:
  its weights, experts, workspace and states, in light tints of its color. The
  title names the model's memory without its states, as the terminal UI's
  title does.
- The rest of the memory is gray, lighter for memory that is free to take: the
  server's other memory, the guard pool while it holds memory, other programs,
  the file cache from before the server started, which it leaves to macOS,
  the reclaimable file cache above it, which counts as available, the reserve
  and the free memory.
- Tiles have 2-pixel gaps between them. A label shrinks to fit its tile: the
  name and the size, else the name above the size, else the size alone, else
  none.
- Resting the pointer on a tile, a group or a part of the bar shows what it is
  and its size: a group adds its states, the limit's part adds the `memory`
  setting when the limit now is less than it, and the bar's track gives the
  memory installed, wired and swapped.

The map lays out at its size in the frame before; when the size changes, it
asks for one more frame.

## History

History shows the speeds of the terminal UI's History, from the same samples:

- Decoding and Prefill, in tokens per second: the mean over the "now" window,
  the recent mean and the mean since the start, of all models and, with
  several models that do not make jobs, of each one, by its dot in its color.
- Draft accepted, % (shown when a model has drafting enabled or has offered
  draft tokens) and Lookup accepted, % (shown when context-copy lookup is on or
  has offered proposals): token-weighted acceptance share and mean kept tokens
  per pass over the "now" window, the recent window and since the start, plus
  per-model rows when multiple models participate.
- Jobs, beside them when a model makes images or videos: for each such model,
  the images and videos that it finished in the "now" window, in the recent
  one and since the start, and its seconds per denoising step, as a mean over
  each window and since the start.

Every name in the tables shows whole, on one line. A table that has no room
beside the others goes on the next line.

The jobs of these models show among the request rows below, as any request
does.

Under the tables are three charts over the history window, one column a
sample, the newest at the right:

- GPU busy: the share of all models' decoding time in which the GPU was busy,
  in the accent, from 0% to 100%.
- Decoding and Prefill: each model's speed, stacked in its color. A chart's
  top is the terminal UI's: the lowest of 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 and 10
  times a power of ten that holds the highest column, and at least 1 token per
  second.
- Draft acceptance (shown alongside its table) and Lookup acceptance (shown
  once lookup proposals have been offered): the token-weighted share kept in
  each sample, from 0% to 100%, with the "now" share at its right.

Each chart names its top, middle and base at its left, and its mean over the
"now" window at its right.

Under the charts, each request that ran in the window has a row, in the order
that the requests first ran: its number and model, a bar over the charts'
columns in the prefill's color while it prefilled and in its model's color
while it decoded or generated, and what it does now (prefill, decoding,
generating or done). A triangle above the rows marks each column in which a
request began to run. The rows scroll when there are more than the room
holds. Under them is the time axis, at the window's quarters and "now".
Resting the pointer on a run tells what the request did and for how long; on
a triangle, which requests began to run.

## Models

Models shows one model at a time. A row of chips names each model, in its
color, with what it does now: loading, not loaded, failed to load, idle,
prefill, decoding, generating or held. A model that is not loaded has a ring
for a dot. When the chips do not all fit, the row scrolls sideways, round
arrows at its ends bring the next hidden chip that way into view, and the row
fades out at an end where more chips lie past it. A click on a chip chooses
its model. The view follows the model's `kind` in
the status.

A model that makes images, videos or transcripts shows its jobs:

- for a model that makes images or videos, its figures since the start, which
  the engine counts: what it made, and its mean seconds for each image or
  video and for each step, which resting the pointer on them names;
- the job that runs: its number, how many of its images or videos are done,
  and its stages: the prompt, then each denoising step, done in the model's
  color, running in a tint of it, and to come on the track. Resting the
  pointer on a stage names it;
- the jobs that wait, each with what it asks for.

Another model shows its States. A model with routed experts also has a
segmented control of States and Experts at the row's right end. Its States
show the memory of its states on the row; resting the pointer on it adds the
model's state room.

Under the chips is the tree of the model's sessions along the token positions,
the terminal UI's tree (`core/src/view/`):

- A run that several sessions share is dark, and thicker for more sessions,
  up to a ceiling. A session's own run is in the accent while a request runs
  in it, and gray while it is idle. A run that only sessions on the SSD hold
  is a line of small dots, of one size however many sessions share it: their
  states were unloaded or evicted from memory, and a prompt that goes on from
  one loads it from the SSD.
- A run that parts from its parent's row leaves it on a curve, and a ring
  marks where runs part. A tick marks each snapshot of a session's state,
  where a prompt can resume: at each prompt's end, at each generation's end,
  and at each branch point, on the run that holds its position, and on its
  curve where the run still leaves its parent's row there.
- A label at each session's end gives its number, "on the SSD" for a session
  on the SSD only, and its GiB, in memory or on the SSD. While a request runs
  in the session, the label starts with a dot in the accent, and resting the
  pointer on it tells whether the request prefills or decodes. It sits on the
  line where the row ends. Where the row goes on past the session's end, it
  sits above the line, or under it after a label above, so that no label
  covers the next. A click on a label chooses the session; without a choice,
  the session used last is chosen.
- Resting the pointer on a run tells how many sessions share it, or whose it
  is, and its token positions; on a tick, the snapshot's kind and position; on
  a label, what the session's request does or how long it has been idle, and
  its tokens.
- The positions' axis takes the smallest step of 1, 2 or 5 times a power of
  ten that leaves at most five steps among the positions that show, and room
  for each mark's number before the next mark, as the app measures the
  numbers' text. The tree scrolls when its rows are more than the room holds.
- A scroll with ⌘ over the tree or its axis zooms the positions around the
  pointer: up zooms in, until a token is 8 points wide, and down zooms out,
  until every position fits the room again. Zoomed in, the tree scrolls
  sideways too, and the axis names the marks that show. Another model's tree
  fits its room again.

Beside the tree, a panel shows the chosen session, as its state holds it
(`GET /v1/models/{id}/sessions/{session}`, in `docs/server.md`). The app asks
for it again when the session's tokens change:

- its number, "on the SSD" for a session on the SSD only, and its GiB, a
  segmented control of Formatted and Raw, and a bar
  of how much of the model's context window its tokens fill, with a mark at
  each of its snapshots, as the tree's ticks, which tells the snapshot's
  kind and position under the pointer;
- its text in a monospaced font, the newest first and earlier text above.
  Formatted, each message has its role and its token positions, then its
  text as it reads, with every other special token in line, such as the
  start of thinking or a tool call's markup, in the accent on a tinted
  ground. Raw, the text reads as the session's tokens do, with every
  special token in place, the roles' tokens too;
- Copy, which copies the text as the panel shows it, and does nothing before
  the text arrived; Unload, which asks the server to save the session's state
  on the SSD and free its memory
  (`POST /v1/models/{id}/sessions/{session}/unload`); and Delete state, which
  turns red at a first click and at a second deletes the session's state
  (`DELETE /v1/models/{id}/sessions/{session}`): from memory, unsaved, or,
  for a session on the SSD only, its saved state on the SSD. Choosing another
  session or model forgets the first click. Unload and Delete state do
  nothing for a session that a request runs in; Unload does nothing for a
  session on the SSD only, nor when the server saves no states on the SSD. The server keeps a state in memory when it
  cannot save it, and its log says why.

The panel closes with its × button, and then no label is chosen; a click on
a session's label opens it again. Dragging the edge between the tree and the panel widens or narrows the
panel, and the tree takes the rest: the panel keeps room for its header, and
the tree for its labels and some of its runs. A line shows on the edge while
the pointer is on it.

The Experts show where the routed experts were that a decoding request's
latest tokens chose, from the request's routes in the model's status:

- a line of the model's hit rate, the experts in memory, read ahead or late,
  and its read wait per decoded token, both over the recent window of the
  status's samples; the chosen request's tokens per second; and a segmented
  control of the decoding requests by number, the first chosen at first.
  Resting the pointer on a figure tells what it measures;
- a map with a row for each layer with routed experts and a column for each
  expert, the experts' numbers along the top every 64, and a label for the
  first layer and every fifth. The latest token's experts are in the color of
  where each one was: in memory, read ahead, late, substituted or from the
  SSD. Those of the tokens before it are gray. Resting the pointer on a row
  tells where the latest token's experts of its layer were;
- at each row's right, a bar that shares out the layer's experts of all those
  tokens by where each one was, each part telling its share on hover.

The rows scroll when they are more than the room holds. Without a decoding
request, the view says so. The status carries no routes of a draft head, so
the map shows none.

## Settings

The footer's Settings opens the Settings window, or brings it forward. It edits
the server's settings in the settings file that the app reads, and the models'
settings in the models file beside it (`docs/server.md`, Settings). A toolbar at
its top holds a button for each page, an icon over its name; a click shows the
page, and the title row and the window's title name it. The icons are Lucide's
0.468.0, a free set of icons under the ISC license, in `app/icons` with their
license; the app holds them from its build. The Server page holds four groups:

- Serving: the address, the port and the API key file;
- Memory: the memory for all models and the reserve for other programs, in
  GiB;
- Saved states: the SSD space for states in GiB, their folder, the tokens
  from which a state is saved, whether to snapshot after every prefill, the
  snapshot interval in tokens or off, and the seconds after which an idle model
  unloads;
- Waits: the longest wait for the GPU and the longest step of a request, in
  seconds, and the most requests that wait for one model.

The Models page lists the models file's models at its left: each one's dot
in its color, its name and, while the server answers, what it does, or
"served at the next start" for an entry that the server does not serve yet.
After them come the catalog's models whose parts lie in the models folder
(Library) and that the file does not serve: each with a ring and "not
served". A click on a model shows its name and its checkpoint's folder at
the right, with its Serve switch. The switch is on, in the accent, while an
entry of the file names the model's folder. Turning it on adds the catalog's
entry, its paths under the models folder; turning it off removes the entry.
An entry that holds settings that the catalog's does not, or that names no
model of the catalog, turns the switch red at a first click and goes at a
second.
A served model's settings show under its heading, in up to five groups:

- Model lets you set the name used in requests.
- Memory: its own memory in GiB, 0 for none; the most states that it keeps
  in memory; whether to snapshot after every prefill; its snapshot interval in
  tokens or off; the name under which it shares its saved states with the other
  models of its family that give the same name (`state_tag`, in
  `docs/server.md`); and the seconds idle after which it unloads, 0 for
  never;
- Context and decoding: its context in tokens; the most draft proposals per
  pass, from a dropdown capped at the model's supported limit; the context-copy
  proposals per pass, or off; the tokens that an approximate prefill replays,
  or off; and whether its state is approximate in FP8, from a switch;
- Images and videos: its text and vision encoder, its diffusion transformer,
  its decoder and its audio decoder, from the catalog's files on disk; the
  size of an image whose size is auto; its denoising steps; its video and
  audio shifts; and its task, from a segmented control;
- Adapter: an adapter's file and its strength.

A row shows only for a key that the model's entry takes: those that the
server's status names for the model (`docs/server.md`, Status), or, while
the server does not serve it, those that every model takes and those that
its entry gives. When the server begins or stops serving the chosen model,
its rows follow, unless a field is being edited. A setting saves into the
model's entry only while the entry at that place names the same folder;
else the page says that the file no longer lists it there. The draft dropdown
runs from `0 (off)` to the model's `max_drafts` from `/v1/status` (falling back
to the family limit when the server is stopped). The limits are 5 for DeepSeek,
8 for Qwen4-35B-A3B and Nemotron-3.5-Transcribe, or 15 when unknown. Choosing
`0 (off)` removes `draft` from the entry, and an existing out-of-range or
invalid file value stays shown until replaced.

The Tools page holds the tools that the server gives a client's agent, each
in its groups. Web search is the first:

- Web search: what ranks each query's results, from a dropdown of SearXNG's
  order and each decision model that the server serves; the seconds that
  each fetch, search and check may take; the seconds without a web call
  after which the tool forgets a session's pages; and the folder of its turn
  counters;
- SearXNG: its folder, its socket, and the seconds without a search after
  which it stops.

The Clients page sets up the Codex home whose config.toml sends Codex's
model, image and search calls to this server, as `docs/codex.md` (Setup)
gives it. It shows a home that already has eremite's provider, and writes
only eremite's lines into its config.toml.

- Codex: Set up, and the home's folder: the folder that `clients.json`
  keeps, else the hidden folder in the home folder whose config.toml has a
  `[model_providers.eremite]` table and changed last, else
  `~/.codex-eremite`, until another is typed or chosen with the folder
  button. The page looks only in hidden folders, as Codex keeps its homes
  there: reading the others could make macOS ask for access to Desktop,
  Documents or Downloads. Set up writes eremite's lines into a config.toml
  that has eremite's provider: `model_provider`, the model, the web search
  mode, the provider's address and model catalog, and the lines that the
  image tool and the web search need while they are on. It adds the
  provider's name, key variable and API while the file gives none, and
  keeps the file's other lines, comments, spacing and permissions, and a
  link that the file is. Into a missing or empty folder, which it makes, it
  writes the Setup's file. It refuses a config.toml without eremite's
  provider, and a folder that holds other files: either may be a Codex
  home of its own. Set up is dimmed while it has nothing to write, or while
  it has no model to name or no server address from the settings file.
- What the home gets: its default model, from a dropdown of the chat
  models that the server serves, after the model that the home's file
  names when the server does not serve it; its image tool, from a dropdown
  of off and on, which takes the image model's name when the server serves
  one; and its web search, from a switch. They show what the home's
  config.toml says, read again each time the page shows; a new home's image
  tool is on while the server serves one image model. While the file has
  eremite's provider, a choice writes its own line into it at once, as the
  other settings do: the model, `image_generation`, or the web search mode,
  with the lines that turn the tool or the search on when they are missing.
  Codex offers the image tool while the provider sends the
  `x-openai-actor-authorization` header, unless `image_generation` is
  false.
- Start Codex with codex-eremite: the shell function `codex-eremite`, which
  starts Codex with the home and Codex's own arguments, whole, one
  setting to a line, on a light shade with a copy button at its top right.
  The function reads the API key from the server's key file, when the
  settings file names one; the config.toml names only the key's variable,
  `EREMITE_API_KEY`. Add to shell profile, beside the title, writes the
  same function into the profile of the shell that `SHELL` names:
  `~/.zshrc` for zsh, or `~/.bash_profile` for bash, which a Mac's
  terminals start as a login shell. The function sits in a block between
  two marked lines, which the button writes again in its place; the
  profile's other lines stay as they are. A line over the page says what
  Set up or the button did, or why the page cannot write the home's
  config.toml: a choice that failed, or a file without eremite's provider.
- config.toml: the file as Set up leaves it, on a light shade: the home's
  file with eremite's lines, or a new home's file.

The home's folder is the app's own choice, not the server's: `clients.json`,
beside the settings file that the app reads, keeps it once it is typed or
chosen. The home's config.toml keeps the other choices.

Each field saves its setting to its file when its editing ends: at Return,
or when the focus leaves it, as when another field or the page takes a
click. A switch, a segment, or a choice in a dropdown, saves its choice when
clicked. A setting that is on or off, such as snapshotting after every prefill
or FP8 state compression, has a switch: a round track, in the accent while on,
with a white knob, which slides as the track takes its new color. Toggling a
switch back to its effective default removes the key from the file. A choice
among named options, such as a video model's task, is a segmented control, as
a Mac's: a gray track with a segment for each concrete choice, the chosen one
raised on white, which slides to a new choice; picking the default choice
removes the key from the file.
Both move over 150 ms, and neither moves as it first shows. A dropdown is a
light gray well, as a field is, with a chevron, which shows its choice; a
click opens its list under it, at least as wide as the button, and a click
outside the list closes it, as a Mac's pop-up button does. The list fades
in. Its title names what it chooses; its rows, under it, check the choice in
a room at their left, shade the row under the pointer, and scroll past eight
rows. Models are chosen from dropdowns, as more of them may come. Each file
keeps its other keys in their order, and only a file whose settings change is
written. An empty field removes its key, so that the server's default holds,
and shows that concrete default value in muted gray (inheriting server-wide
defaults on the Models page where applicable); a port cannot be empty. A
customized segmented control or optional dropdown shows an inline Reset button
beside it to remove its override and return to the default. Reset to defaults,
at the left of the window's foot, clears all resettable overrides on the current
page or chosen model in one save while keeping the server port, API key file,
required checkpoint paths, and video task; it dims while every resettable
setting already uses its default. A text that does not read as its
setting, such as a number past the server's range or an address that is not IPv4
or localhost, rings its field in red, says at the page's top what it must be,
and saves nothing. The server reads the files when it starts: Restart server, at
the window's foot, stops the server and starts it again, or starts it when it
does not run, and the window follows the address and key that the settings
file gives then.

A text field edits one line. The arrows move the caret, and with Shift they
select; Command with the arrows, Home and End go to the ends; Command A, C,
X and V select all, copy, cut and paste. Input methods compose text, and
Control Command Space opens the character palette. A field is a light gray
well, 28 points high with no border, which darkens under the pointer; while
it edits, it turns white inside a solid ring of the accent, two points wide.
A field whose text is wrong wears a red ring. The ring lies outside the
field, and its corners round about the same centers as the field's. The
caret is the accent's, two points wide with round ends.

A path's field has a folder button inside its right end, which opens the
Mac's own chooser, for a file or a folder as the setting takes, and saves
the path chosen; a socket's path, which the server makes, is typed. A
model's path that the catalog's parts can fill is a dropdown instead: its
concrete default label (`Checkpoint` or `None`) first when the setting is
optional, then the parts' files that lie in the models folder, by their
names; the file that the models file gives, by its name, when it is none of
them; and last Choose a file…, which opens the chooser. A model chooses only
from the parts that it needs and its optional parts, so a family's image model
never gets its video model's decoder. A field that holds an explicit setting
has a clear button inside its right end, before a path's folder button, which
empties the field and removes the key to reset to default; a port has none. A
number's unit follows its text inside the field for both explicit values and
numeric defaults (omitted when the shown default is `off` or `none`). Every
line's control ends at one edge.

## Running the server

At its start, without `--config`, the app makes what the server needs in
`~/.eremite` while it is missing: `server.json`, which names port 8000 and the
key file beside it by its whole path, as the server reads that path as it is;
that key file, `api-key`, with a new random key of 32 hex characters, which
only its owner reads; and `models.json`, with no models. It never writes over
a file that is there.

The app starts the server's program, `eremite-server` next to its own, with
the settings file that it reads, as a process of its own. The server's output
goes to the log file that `build/eremite-app --log FILE` names, else to
`~/.eremite/server.log`, which each start begins anew. Each start reads the
settings file again, as the server does at its start, and the window then
reads the status at the address and with the key that the file gives. Stop server asks the server to stop (`POST /v1/control/stop`, `docs/server.md`),
falling back to `SIGTERM` if the HTTP request fails for a server the app
started; a server that the app started and that has not answered yet receives
`SIGTERM` first (falling back to `SIGKILL` after a short grace period), and the
run is Stopped. A server that the app started may still save its
states after its address stops answering, so the run is Stopped, and Restart
server starts the new server, only once that server's process has ended.

While nothing listens at the server's address, a card in the middle of the
window stands for the views, all but Library:

- Ready to start: the checks of what a start needs, each passed or not: the
  server's program, the settings file with the address it gives, the API key,
  which the server takes with 16 to 256 characters, and each model's folder
  that the models file names; then Start, Settings and Quit eremite. The card
  shows too while the window cannot read the settings file, with the check
  that says why.
- Starting: the seconds since the start and the log's last line, with Stop
  and Log.
- Ended with an error, for a server that the app started and that ended before
  it answered: how long after its start it ended, with its exit status or its
  signal, and the log's last line, or why the app could not start it; then
  Start again, Log and Settings.

Log shows the log file's last 200 lines in the card, or hides them again.

## Library

Library lists the families of models of the catalog, `scripts/models.json`,
which the app holds from its build: the catalog, not the app's code, names
the models. For each part, the catalog gives its size and what it downloads:
from each of the part's repositories on Hugging Face, the files whose paths
its include patterns match, or every file, less those that its exclude
patterns match. Library reads no status, so it shows
whether or not the server runs.

The models folder is the one that `build/eremite-app --models FOLDER` names,
else the folder under which an entry of the models file keeps a part of
the catalog, else `~/.eremite/models`, in eremite's own folder. A line over
the cards gives the folder and the bytes of the parts that lie in it.

Each family has a card: a toggle, the family's name and what its models do,
and the bytes of its parts on disk, or "not on disk". The toggle shows or
hides the family's parts, the first family's shown at the start. Each part,
a download of its own, shows its name and what it is for; under them, on one
line, its place on this Mac, then a link to each Hugging Face repository
that it comes from, which opens the repository's page. The place is the
part's own folder under the models folder, or else the folder that holds the
folders of its repositories. The link of one repository says Hugging Face;
the links of several name their repositories, past the folders that they
share, and each link's tooltip gives its repository's whole name. A place
too long for its line shortens, and the links stay whole. At the row's right
are the part's size, or for a part partly on disk its bytes on disk of its
size, and then, for a part on disk, a check and "on disk"; for a part not on
disk, Download; and for a part partly on disk, Resume. A click starts the
part's download, as Downloads below tells: the line under the part's name
says "Checking the files on disk", then becomes a bar of the part's bytes on
disk, whose fill keeps the bar's round left end however little it is. The
sizes give those bytes of all the part's bytes, over the speed so far and
the time left at that speed, in figures that are all as wide, so that they
keep their width as they change; and the button turns to Stop, which ends
the download at once. A download that fails shows why in red, whole in its
tooltip, with Try again. Once a download ends, the Library reads the disk
again; a download still running ends when the app quits. As the toggle shows
or hides them, its chevron turns between right and down, and the card grows
or shrinks while the parts fade in or out. A part is on disk, with a check,
when every file that the catalog names for it is there, and every shard that
a checkpoint's index among them names; with only some of them, it is partly
on disk. The Library reads the disk when the app starts and each time its
tab is chosen.

A part's text keeps the same room from its row's four edges: less above and
below it than at the sides, by the room that a line keeps above its
capitals and below its baseline, so that the four margins look the same.
Its two lines stand closer together than that, so that they read together.

The catalog also names each model that the server can serve from a family's
parts. It lists required and optional parts and the entry for the models
file. A server test validates each entry. The Models page lists the files
available for each setting using the keys, labels and paths in the
catalog.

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
