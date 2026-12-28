# eremite-gpui

Reusable controls for GPUI 0.3 with light and dark appearances. The host
owns the window and input state. The crate runs independently of the
desktop app, the server and any model.

## Open the gallery

From the Eremite root, run

```sh
cargo run --locked --release -p eremite-gpui --example gallery
```

The gallery reads its own sample data. It never sends a message or connects
to a server. Command-I toggles the inspector. Command-Q or Control-Q closes
the window. Changes stay in memory. **Reset** restores the settings supplied at launch
and leaves the user's Reduce motion choice alone. Double-click a slider or
the dial to restore just that value.

Try the following interactions.

- Click **Pin** to release it, then click again. The latched face keeps
  its inner shadow when the pointer leaves.
- Under **Browse**, move from Woodland diagonally toward Willow. Then
  repeat the movement and stop on Orchard. The row and child panel move
  together after the delay. Straight vertical movement changes rows immediately.
- Drag the **Rim light** dial counterclockwise, then press Escape. Turning
  is relative to the initial angle. A radial movement leaves the value alone.
- In **Fine tune**, adjust type size, corner extent and spacing. Use the
  chip at the bottom to compare tab bounce and the switch to reduce motion.

## Use the library

Keep a [Design](src/design.rs) and a [Paint](src/surface.rs) per view.
Call `paint.begin(design)` before building controls, then `paint.end(window)`
once after the last control. Rectangles contain left, top, width and height
in logical points relative to the parent. Use the same bounds for drawing
and pointer input.

For solid regions that change size, `Paint::wash` draws the boundary as a
vector path using the same corner shape as the shaded controls. Resizing a
solid region does not allocate a new image of its interior.
Use `wash_corners` with `gpui::Corners<bool>` to keep shared corners of
neighboring regions square. For a panel that surrounds controls, pass a
`gpui::Corners<surface::Corner>` to `Paint::panel`. Match each adjacent
face with `Corner::new`. Use `Corner::well` for text fields and `Corner::tab`
for segmented controls.
Apply `outset` with the same gap used for layout. The panel and border
follow the normals of each curve, including the circular end of a button.

| Need | API |
| --- | --- |
| Buttons, latching toggles, icons and check marks | [widgets](src/widgets.rs) |
| Editable text, selections, grapheme boundaries and input methods | [field](src/field.rs) |
| Directional panels, selection and expandable rows | [Transitions](src/transition.rs) |
| Segment, switch and slider motion | [track](src/track.rs) and [motion](src/motion.rs) |
| Sidebar and scrollable choices | [list](src/list.rs) |
| Pickers and cascading menus | [menu](src/menu.rs) and [navigation](src/navigation.rs) |
| Editable message bar and anchored options | [composer](src/composer.rs) |
| Rotary adjustment, plots and progress | [meter](src/meter.rs) |

The [icon renderer](src/icons.rs) embeds its SVG artwork. The folder, box,
server and wrench come from Lucide 0.468.0. Keep their [ISC notice](assets/icons/LICENSE)
with redistributed copies. The same notice is available as
`eremite_gpui::icons::LUCIDE_LICENSE`. The other symbols use original
paths with matching round ends and joins.

Supply the menu labels and their child counts in matching order. Zero
children represents a direct action. Rebuild the menu state if the child
counts change. Deliver pointer positions in window coordinates. Pass the
drawing origin and the visible viewport to the menu so it can distinguish
a diagonal aimed at its visible edge from movement toward another row.

Call `Transitions::begin_with_appearance` once per frame to animate the
palette. Use the updated design for both the controls and their surfaces.
For numeric fields, pass the measured value and unit widths to
`Input::measured_width`. It includes the same spacing and caret width as
the editor.

Use a monotonic clock for animation. Request a new frame while a control
is moving. When idle, schedule a wake-up for the earliest pending menu
or scroll deadline. The first frame after a delayed selection starts at
the displayed position. The time spent waiting never advances the new
animation.

Use `Paint::card` for a themed group of related controls. Its fill and
outline use the four `card_surface` colors. The same vector path supports
a stationary card and hover or press feedback. Derive all four corners
from the same reference control and apply `outset` once with the panel
inset. The selection in a list uses the same smooth outline for its face
and its cached contact shadow.

For a segmented progress bar, `meter::paint_distribution` paints rounded
fills from the longest to the shortest. Each end overlaps the next color.
Read the fractions along the horizontal centerline. A fill shorter than
the track height starts as a dot that stays inside the track.

To align the cards that meet a rounded window edge, call `Paint::align_cards`
after `Paint::begin` with a `surface::WindowInset`. The host supplies the
gap and the inner contour. The renderer uses the card's final position
and adjusts only corners near both edges. `Corner::boundary` samples the
same curve as the renderer.

Use `menu::dismissible` on the popup itself. It sees presses anywhere
outside the popup, even if the trigger belongs to a narrower pane.
Only the open popup handles dismissal. Keep keyboard handling in the host.

## Lists and split views

Use `list::Row` for one- or two-line items. Put `list::selection` underneath
the selected item. The selection moves independently of the row's hit box.
The same selection surface backs `SelectList`. For groups that share a
selection, animate its vertical position in the parent list with one stable
key. `Row::indented` moves the labels inward without moving the row's
trailing value or narrowing the hit target. Use `Row::styled` to give
a secondary line its own typeface, such as a monospace font for a path.
Use `list::disclosure_face` for row hover feedback. Its contents remain
visible at rest. Give each row a label and the correct selected state.

Give each scrollable column a [Pane](src/viewport.rs). Call `layout` with
the viewport and content heights, `advance` once per frame and `render`
inside its bounds. Forward captured pointer movement to `drag` and clear
`scroll.drag` on release. Include `scroll.wake_up()` in the window's
animation deadlines. A pane consumes its own wheel events. Draw a fixed
header and its divider outside the pane so the viewport cannot paint a
line across a partially visible row. Put start and end padding inside the
scrolling content. Apply `viewport::ScrollEdge::paint` over the viewport
when the leading content moves out of view. Use a fade or a one-pixel line
at a fixed header or inside a scrolling column. The overlay leaves pointer
events to the content. Pointer proximity reveals the thumb without
scrolling. Use `viewport::edge` around custom scrollbars and
`Wheel::indicator` for their opacity. A fitting view has no grip.

Use `Divider::handle` to start a drag and `Divider::grab` to retain the
initial pointer offset. Pass the requested position and both minimum widths
to `Divider::split`. Deduct the handle gap from the available width first.

## Animate content changes

Keep one `Transitions` per view. Give each selector, panel group and
disclosure a stable ID. Call `begin` at the start of a render and `end`
after drawing the view. The library schedules frames until movement stops.
It discards controls that leave the view.

```rust
use eremite_gpui::{Axis, Design, Rect, Transitions};
use std::time::Instant;

fn draw_tabs(
    motion: &mut Transitions,
    design: Design,
    selected: usize,
    viewport: Rect,
    content: impl FnMut(usize) -> gpui::Div,
    window: &mut gpui::Window,
) -> gpui::Div {
    motion.begin(design, Instant::now());
    let pages = motion.panels("content", Axis::Horizontal, selected);
    let body = pages.paint(viewport, content);
    motion.end(window);
    body
}
```

Place the selector outside the moving viewport. A higher index enters
from the right on a horizontal strip and from below on a vertical one.
The content closure builds both the selected panel and any visible
outgoing panels. Read the supplied index inside the closure. Keep actions
in event handlers so a transition never executes an action twice.
`with_gap` overrides the space between panels during travel.

Use `strip` or `switch` for a selector controlled by view state. Use
`selection` to animate a custom indicator along a list. For a foldable
row, call `disclosure` even when closed. Use its `angle()` for the arrow,
`height(full)` for the next row's position and `clip(bounds, child)` for
the unscaled content. All use the same frame progress and honor
`Design::reduced`. Layout measurements and the order of sections belong
to the consumer.

For more tabs than fit on one row, make a `widgets::Strip` with the number
of visible slots. Move its cells with `scrolled` and pass it to
`Transitions::strip_view` inside a clipped container. Use the same strip
for hit testing. Pass the unshifted strip's `reveal` result to
`Wheel::reveal` to bring a new selection into view. Manual scrolling
continues to use the configured glide time. When the view closes, call
`Wheel::cancel` to keep the current offset, stop the glide and clear
the scrollbar fade deadline. For a pressed toggle button, pass the
selection animation to `widgets::toggle`.

Use `disclosure.trailing` to place a side panel. It returns the available
content bounds and the moving panel bounds from one spring. Supply the
host's panel width, gap and choice of docked or overlay layout. A docked
panel resizes the available content while an overlay preserves it.

## Customize a view

All controls share one renderer. A [style](assets/style.json) defines
typography, geometry, lighting, animation and instrument scales. A
[theme](assets/theme.json) defines light and dark colors, including fills,
edges, shadows, selection, focus and switch colors. Both defaults are
embedded. The library accepts strings and Rust values. The host decides
whether to read files.

The gallery accepts either or both overrides at launch. Replace the two
paths below with your own JSON files.

```sh
cargo run --locked --release -p eremite-gpui --example gallery -- \
  --style path/to/style.json --theme path/to/theme.json
```

A style file can change just the spacing, corners and tint.

```json
{
  "geometry": { "shape": "rounded", "corner": 0.2, "tab_inset": 0.0625 },
  "lighting": { "selected_tint": 0.12 },
  "motion": { "settling_ms": 180, "overshoot": 0.02 }
}
```

A theme file can change the ink and accent independently for each appearance.

```json
{
  "light": { "text": "#18191D", "accent": "#343434" },
  "dark": { "text": "#F1F3F7", "accent": "#DADADA" }
}
```

Missing properties inherit the current values. Repeating a flag applies
the files in order. Arrays replace all their entries together. A malformed
document, unknown property, invalid color or out-of-range value fails
before the gallery opens. The error includes the file and the offending
property or JSON location. The gallery never watches or writes files.

### Rust

Use `from_json` to start from the built-in values. Use `overlay` to
derive a child from a loaded style or theme. A window can start from the
app's design and narrow the changes to a group or a single control.

```rust
use eremite_gpui::{Button, ButtonVariant, ConfigError, Design, Paint, Param, Shape, Style, Theme};

fn design_for_window(style: &str, theme: &str) -> Result<Design, ConfigError> {
    Ok(Design::default()
        .with_style(Style::from_json(style)?)
        .with_theme(Theme::from_json(theme)?))
}

fn controls(paint: &Paint, window: Design) -> Result<gpui::Div, ConfigError> {
    let compact = window.style().with(Param::Font, 12.)?;
    let sidebar = window.with_style(compact)
        .with_shape(Shape::Rounded)
        .with_clearance(0.18)?;
    let button = Button::new("Confirm")
        .variant(ButtonVariant::Primary)
        .height(32.);
    Ok(paint.with_design(sidebar, |paint, design| {
        button.paint(paint, design, [0., 0.], 120., (0., 0.).into())
    }))
}
```

Call `controls` between the window's `paint.begin(window_design)` and
`paint.end(window)`. The scope restores the parent and keeps the same layer
order. Only the changed layers need new pixels. For a Rust color override,
copy `design.theme` and set `theme.light.accent` or `theme.dark.accent` as
an RGB integer. Use `theme.with_accent(0x343434)` to set both.

### Radius and tab inset

For a shared radius, set `geometry.shape` to `"rounded"` and set
`geometry.corner` once. Apply `Design::with_corner_reference(Some(28.0))`
to the view's design. A fraction of 0.2 then gives buttons, fields, tab
faces, and highlights a 5.6-point radius. It is capped at half the available
height. Nested frames follow the same curve plus their actual clearance.
With a shared reference, close buttons use the button radius too.
Use `None` to return to proportional sizing and circular close buttons.

- `geometry.tab_inset` sets the gap on **each** side of the selected face
  as a fraction of strip height. A value of 0.0625 leaves 2 points on
  either side of a 28-point face in a 32-point strip. It does not change
  the outer control height, field padding or text size. The value must be
  at least zero and less than 0.5.
- An optional `geometry.button_corner` overrides the common corner for
  buttons and tab faces only. Its range is zero through 0.5, relative
  to the face height. Leave it unset for a single shared radius.
- The Rust equivalents are `Style::with_tab_inset` and
  `Style::with_button_corner`. Both accept `Some(fraction)`.
  JSON `null` or Rust `None` restores the general clearance or corner
  rule. Omitting a property preserves the inherited value.

### Units and scope

- A clearance of `0.18` is 18% of the larger of the symbol size and line
  height. Nested outlines follow the same clearance along the normal.
  Shape accepts `"pill"` and `"rounded"`.
- JSON uses unit fractions for percentages. The inspector and
  `Style::with` use percentages on percentage controls. The
  [parameter table](src/design.rs) gives each supported range and scale.
  The `with_clearance` convenience method takes a fraction.
- The four colors of a surface specify top fill, bottom fill, top edge
  and bottom edge. Use `#RRGGBB` for opaque colors and `#RRGGBBAA`
  for shadows, field selection, separators and the scroll thumb.
  Signed switch and accent offsets mix toward black or white.
- A zero `lighting.selected_tint` preserves the neutral selection.
  Increasing it blends the accent into selected rows. The separate
  `lighting.feedback` value controls quiet actions and picker arrows.
- A style can adjust animation timing. The built-in `interaction` group
  records the existing drag and menu thresholds. Visual overrides cannot
  change those values or the host's reduced motion and tab bounce choices.
- The [gallery](examples/gallery/main.rs) owns the inspector labels,
  adjustment steps, tone picker choices, sample placement and progress
  playback in [samples.json](examples/gallery/samples.json).

## Verify

Run the checks from the repository root. The gallery's snapshot feature
enables in-process rendering tests. Each replay closes its own window and
writes any preview images under `build/gpui-*.png`.

```sh
cargo test -p eremite-gpui --locked --release --all-targets --features snapshots
cargo clippy -p eremite-gpui --locked --release --all-targets --all-features -- -D warnings
cargo build -p eremite-gpui --locked --release --example gallery --features snapshots
./build/cargo/release/examples/gallery --theme-check
./build/cargo/release/examples/gallery --gallery-smoke
./build/cargo/release/examples/gallery --gallery-smoke --aim-check
./build/cargo/release/examples/gallery --gallery-smoke --stop-check
./build/cargo/release/examples/gallery --gallery-smoke --pin-check
./build/cargo/release/examples/gallery --gallery-smoke --popover-check
./build/cargo/release/examples/gallery --gallery-smoke --dial-check
./build/cargo/release/examples/gallery --gallery-smoke --picker-check
./build/cargo/release/examples/gallery --gallery-smoke --wheel --active-wheel
```

The wheel replay uses synthetic events. It measures frame callbacks,
view construction time and redraws, independently of physical input latency.
