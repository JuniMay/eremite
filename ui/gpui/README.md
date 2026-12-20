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

| Need | API |
| --- | --- |
| Buttons, latching toggles, icons and check marks | [widgets](src/widgets.rs) |
| Editable text, selections, grapheme boundaries and input methods | [field](src/field.rs) |
| Segment, switch and slider motion | [track](src/track.rs) and [motion](src/motion.rs) |
| Sidebar and scrollable choices | [list](src/list.rs) |
| Pickers and cascading menus | [menu](src/menu.rs) and [navigation](src/navigation.rs) |
| Editable message bar and anchored options | [composer](src/composer.rs) |
| Rotary adjustment, plots and progress | [meter](src/meter.rs) |

Supply the menu labels and their child counts in matching order. Zero
children represents a direct action. Rebuild the menu state if the child
counts change. Deliver pointer positions in window coordinates. Pass the
drawing origin and the visible viewport to the menu so it can distinguish
a diagonal aimed at its visible edge from movement toward another row.

Use a monotonic clock for animation. Request a new frame while a control
is moving. When idle, schedule a wake-up for the earliest pending menu
or scroll deadline. The first frame after a delayed selection starts at
the displayed position. The time spent waiting never advances the new
animation.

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
  "geometry": { "shape": "rounded", "clearance": 0.18 },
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
