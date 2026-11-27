//! The Memory tab: the Mac's installed memory as a map of tiles, each as large
//! as its bytes. The tiles and their layout are the terminal UI's. Each model
//! is its name bar, in a shade of its color, with its parts below in tints of
//! that color. The rest of the memory is gray, lighter for memory that is free
//! to take. The line above the map gives the figures that the tiles do not
//! show. Under the map, a line names the tiles too small for a label, and a
//! key names the parts' tints.

use eremite_status_view::memory::{MemoryTile, TileKind, format_tile_gib, list_memory_tiles};
use eremite_status_view::status::ModelStatus;
use eremite_status_view::treemap::{Rectangle, lay_out_squarified};
use gpui::{
    AnyElement, App, Bounds, ContentMask, Font, FontWeight, IntoElement, ParentElement, Pixels,
    SharedString, Styled, TextRun, Window, canvas, div, fill, point, px, rgb, rgba, size,
};

use crate::feed::ServerStatus;
use crate::text::{format_gib, render_message, section_label};
use crate::theme;

/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;
/// The gap between two tiles, so that tiles side by side stay apart.
const TILE_GAP: f64 = 2.0;
/// The radius of a tile's corners: small, so that the map stays flat.
const TILE_RADIUS: f32 = 2.0;
/// The height of a model's name bar: one line of its label, with room above
/// and below it.
const NAME_BAR_HEIGHT: f64 = 22.0;
/// The space between a tile's left edge and its label, and between its label
/// and its right edge.
const LABEL_INDENT: f64 = 8.0;
/// The most space between a tile's top edge and its label. A low tile puts
/// its one line in its middle instead.
const LABEL_TOP: f64 = 6.0;
/// The height of a line of a tile's label.
const LABEL_LINE_HEIGHT: f64 = 15.0;
/// The height under the map of the line that names the tiles too small for
/// a label.
const NOTE_HEIGHT: f64 = 20.0;
/// The text of a name bar: white, on the bar's dark shade.
const NAME_BAR_INK: u32 = 0xFFFFFF;
/// The share of a model's color in its name bar, the rest black: dark enough
/// for white text.
const NAME_BAR_SHARE: f32 = 0.78;
/// The share of a model's color in its parts' labels, the rest black: dark
/// enough for small text on the parts' tints.
const PART_INK_SHARE: f32 = 0.32;
/// The share of a model's color in its weights' tile, the rest white: the
/// darkest part, so that the parts side by side stay apart.
const WEIGHTS_SHARE: f32 = 0.55;
/// The share of a model's color in its experts' tile.
const EXPERTS_SHARE: f32 = 0.36;
/// The share of a model's color in its states' tile.
const STATES_SHARE: f32 = 0.21;
/// The share of a model's color in its workspace's tile: the lightest part.
const WORKSPACE_SHARE: f32 = 0.10;
/// The gray of the server's memory that no model counts: the darkest gray.
const SERVER_GRAY: u32 = 0xBDBDC2;
/// The gray of the guard pool, between the server's and other programs'.
const GUARD_POOL_GRAY: u32 = 0xC7C7CC;
/// The gray of other programs' memory.
const PROGRAMS_GRAY: u32 = 0xD1D1D6;
/// The gray of the file cache that the system keeps.
const FILE_CACHE_GRAY: u32 = 0xE3E3E8;
/// The gray of the free file cache: lighter, as it is free to take.
const FREE_FILE_CACHE_GRAY: u32 = 0xECECF0;
/// The gray of the reserve.
const RESERVE_GRAY: u32 = 0xF0F0F3;
/// The gray of the free memory: the lightest.
const FREE_GRAY: u32 = 0xF8F8FA;
/// The width and height of a swatch in the key.
const SWATCH_SIZE: f32 = 10.0;
/// The height of the rule between the key's swatches and its words: about a
/// line of its text.
const KEY_RULE_HEIGHT: f32 = 14.0;

/// Returns the Memory tab of `status`: the line of figures, the map and its
/// key.
pub fn render_memory(status: &ServerStatus) -> AnyElement {
    let Some(first) = status.models.first() else {
        return render_message("The server serves no models".into());
    };
    let tiles = list_memory_tiles(&first.status);
    let figures = describe_memory(&first.status, &tiles);
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(section_label("This Mac's memory"))
                .child(
                    div()
                        .text_size(theme::SMALL_TEXT_SIZE)
                        .text_color(rgb(theme::INK_SECONDARY))
                        .child(SharedString::from(figures)),
                ),
        )
        .child(render_map(tiles))
        .child(render_key())
        .into_any_element()
}

/// Returns the line of the figures that the map does not show: the memory
/// installed, all models' memory against their limit, their states, the wired
/// memory and the swap in use.
fn describe_memory(status: &ModelStatus, tiles: &[MemoryTile]) -> String {
    let memory = &status.engine_counters.memory;
    let models: u64 = tiles
        .iter()
        .filter(|tile| tile.kind == TileKind::Model)
        .map(|tile| tile.bytes)
        .sum();
    let states: u64 = status.model_memory.iter().map(|model| model.states).sum();
    let setting = if status.memory_gib > 0.0 {
        format!(" (setting {} GiB)", status.memory_gib)
    } else {
        String::new()
    };
    format!(
        "{:.0} GiB installed · models {} of {} GiB limit{setting} · states {} GiB · \
         wired {} GiB · swap {} GiB",
        memory.total as f64 / GIB,
        format_gib(models),
        format_gib(status.model_memory_budget.limit),
        format_gib(states),
        format_gib(memory.wired),
        format_gib(memory.swap_used),
    )
}

/// Returns the map of `tiles`, which takes the room left, with the line under
/// it that names the tiles too small for a label.
fn render_map(tiles: Vec<MemoryTile>) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds, _, window, cx| paint_map(&tiles, bounds, window, cx),
    )
    .flex_1()
    .min_h_0()
    .w_full()
}

/// Paints the map of `tiles` in `bounds`, and the line under it that names the
/// tiles too small for a label.
fn paint_map(tiles: &[MemoryTile], bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
    let font = window.text_style().font();
    let bold = Font {
        weight: FontWeight::SEMIBOLD,
        ..font.clone()
    };
    let text_system = window.text_system().clone();
    let shape = |text: &str, bold_text: bool, color: u32| {
        let run = TextRun {
            len: text.len(),
            font: if bold_text { &bold } else { &font }.clone(),
            color: rgb(color).into(),
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let text = SharedString::from(text.to_string());
        text_system.shape_line(text, theme::SMALL_TEXT_SIZE, &[run], None)
    };
    let measure = |text: &str, bold_text: bool| f64::from(shape(text, bold_text, theme::INK).width);
    let area = Rectangle {
        x: 0.0,
        y: 0.0,
        width: f64::from(bounds.size.width).floor(),
        height: (f64::from(bounds.size.height) - NOTE_HEIGHT).floor(),
    };
    let (placed, unlabeled) = place_tiles(tiles, area, &measure);
    let at = |x: f64, y: f64| {
        point(
            bounds.origin.x + px(x as f32),
            bounds.origin.y + px(y as f32),
        )
    };
    let line_height = px(LABEL_LINE_HEIGHT as f32);
    window.with_content_mask(Some(ContentMask { bounds }), |window| {
        for tile in &placed {
            let rect = tile.rect;
            let tile_size = size(px(rect.width as f32), px(rect.height as f32));
            let quad = fill(Bounds::new(at(rect.x, rect.y), tile_size), rgb(tile.fill));
            window.paint_quad(quad.corner_radii(px(TILE_RADIUS)));
            let top = rect.y + find_label_top(rect.height);
            for (i, line) in tile.lines.iter().enumerate() {
                let origin = at(rect.x + LABEL_INDENT, top + i as f64 * LABEL_LINE_HEIGHT);
                // A line that fails to paint stays blank.
                let _ = shape(line, tile.bold, tile.ink).paint(origin, line_height, window, cx);
            }
        }
        if let Some(note) = describe_unlabeled(&unlabeled) {
            let origin = at(0.0, area.height + (NOTE_HEIGHT - LABEL_LINE_HEIGHT) / 2.0);
            let _ = shape(&note, false, theme::INK_TERTIARY).paint(origin, line_height, window, cx);
        }
    });
}

/// A tile as the map paints it.
#[derive(Clone, Debug, PartialEq)]
struct PlacedTile {
    /// Where it goes, from the map's top left corner.
    rect: Rectangle,
    /// Its color.
    fill: u32,
    /// The lines of its label, from the top; none when no label fits.
    lines: Vec<String>,
    /// The color of its label.
    ink: u32,
    /// Whether its label is bold, as a name bar's is.
    bold: bool,
}

/// A tile too small for a label.
#[derive(Clone, Debug, PartialEq)]
struct Unlabeled {
    /// The model that it belongs to, for a model's part.
    owner: Option<String>,
    /// Its name and size.
    what: String,
}

/// Places `tiles` in `area`, each with its colors and the label that fits it.
/// `measure` gives a text's width, bold or not. Returns the tiles to paint and
/// the tiles too small for a label.
fn place_tiles(
    tiles: &[MemoryTile],
    area: Rectangle,
    measure: &dyn Fn(&str, bool) -> f64,
) -> (Vec<PlacedTile>, Vec<Unlabeled>) {
    let mut placed = Vec::new();
    let mut unlabeled = Vec::new();
    let sizes: Vec<u64> = tiles.iter().map(|tile| tile.bytes).collect();
    for (tile, rect) in tiles.iter().zip(lay_out_with_gaps(&sizes, area)) {
        if tile.bytes == 0 {
            continue;
        }
        if tile.kind == TileKind::Model {
            let (model_tiles, model_unlabeled) = place_model(tile, rect, measure);
            placed.extend(model_tiles);
            unlabeled.extend(model_unlabeled);
            continue;
        }
        let (part, left_out) = place_part(tile, rect, find_colors(tile.kind, 0), measure);
        if rect.width > 0.0 && rect.height > 0.0 {
            placed.push(part);
        }
        unlabeled.extend(left_out.map(|what| Unlabeled { owner: None, what }));
    }
    (placed, unlabeled)
}

/// Places a model's tile in `rect`: its name bar on top, in a shade of its
/// color, and its parts below, in tints of it. The parts too small for a
/// label follow on the name bar while they fit there. Returns the tiles to
/// paint and the tiles too small for a label.
fn place_model(
    tile: &MemoryTile,
    rect: Rectangle,
    measure: &dyn Fn(&str, bool) -> f64,
) -> (Vec<PlacedTile>, Vec<Unlabeled>) {
    let color = theme::model_color(tile.model.unwrap_or_default());
    let below = Rectangle {
        y: rect.y + NAME_BAR_HEIGHT + TILE_GAP,
        height: (rect.height - NAME_BAR_HEIGHT - TILE_GAP).max(0.0),
        ..rect
    };
    let sizes: Vec<u64> = tile.parts.iter().map(|part| part.bytes).collect();
    let mut parts = Vec::new();
    let mut small = Vec::new();
    for (part, part_rect) in tile.parts.iter().zip(lay_out_with_gaps(&sizes, below)) {
        let colors = find_colors(part.kind, color);
        let (placed, left_out) = place_part(part, part_rect, colors, measure);
        if part_rect.width > 0.0 && part_rect.height > 0.0 {
            parts.push(placed);
        }
        small.extend(left_out);
    }
    let (fill, ink) = find_colors(TileKind::Model, color);
    let size = format_tile_gib(tile.title_bytes);
    let bar_measure = |text: &str| measure(text, true);
    let (label, left_out) = choose_bar_label(&tile.name, &size, small, rect.width, &bar_measure);
    let mut unlabeled: Vec<Unlabeled> = left_out
        .into_iter()
        .map(|what| Unlabeled {
            owner: Some(tile.name.clone()),
            what,
        })
        .collect();
    if label.is_empty() {
        unlabeled.insert(
            0,
            Unlabeled {
                owner: None,
                what: format!("{} {size}", tile.name),
            },
        );
    }
    let bar = PlacedTile {
        rect: Rectangle {
            height: rect.height.min(NAME_BAR_HEIGHT),
            ..rect
        },
        fill,
        lines: [label]
            .into_iter()
            .filter(|line| !line.is_empty())
            .collect(),
        ink,
        bold: true,
    };
    let mut placed = Vec::new();
    if bar.rect.width > 0.0 && bar.rect.height > 0.0 {
        placed.push(bar);
    }
    placed.extend(parts);
    (placed, unlabeled)
}

/// Places a tile without parts in `rect`, with its fill and its label's color
/// in `colors`. Returns the tile and, when no label fits, its name and size.
fn place_part(
    tile: &MemoryTile,
    rect: Rectangle,
    (fill, ink): (u32, u32),
    measure: &dyn Fn(&str, bool) -> f64,
) -> (PlacedTile, Option<String>) {
    let size = format_tile_gib(tile.bytes);
    let lines = choose_label(&tile.name, &size, rect, &|text| measure(text, false));
    let left_out = lines.is_empty().then(|| format!("{} {size}", tile.name));
    let placed = PlacedTile {
        rect,
        fill,
        lines,
        ink,
        bold: false,
    };
    (placed, left_out)
}

/// Lays out `sizes` in `area` with a gap between neighbours and none at the
/// area's edges: the layout tiles the area grown by a gap, and each rectangle
/// gives up a gap at its right and its bottom. The edges round to whole
/// pixels, so that every gap is as wide.
fn lay_out_with_gaps(sizes: &[u64], area: Rectangle) -> Vec<Rectangle> {
    lay_out_squarified(sizes, area.width + TILE_GAP, area.height + TILE_GAP)
        .into_iter()
        .map(|rect| {
            let (left, top) = (rect.x.round(), rect.y.round());
            let right = (rect.x + rect.width).round();
            let bottom = (rect.y + rect.height).round();
            Rectangle {
                x: area.x + left,
                y: area.y + top,
                width: (right - left - TILE_GAP).max(0.0),
                height: (bottom - top - TILE_GAP).max(0.0),
            }
        })
        .collect()
}

/// Returns the fill and the label's color of a tile of `kind`. A model's name
/// bar is a shade of `color`, the model's, with white text, and its parts are
/// tints of it. The rest is gray, whatever `color` is.
fn find_colors(kind: TileKind, color: u32) -> (u32, u32) {
    let part = |share| {
        (
            theme::tint(color, share),
            theme::shade(color, PART_INK_SHARE),
        )
    };
    match kind {
        TileKind::Model => (theme::shade(color, NAME_BAR_SHARE), NAME_BAR_INK),
        TileKind::Weights => part(WEIGHTS_SHARE),
        TileKind::Experts => part(EXPERTS_SHARE),
        TileKind::Workspace => part(WORKSPACE_SHARE),
        TileKind::States => part(STATES_SHARE),
        TileKind::OtherServer => (SERVER_GRAY, theme::INK),
        TileKind::GuardPool => (GUARD_POOL_GRAY, theme::INK),
        TileKind::OtherPrograms => (PROGRAMS_GRAY, theme::INK),
        TileKind::FileCache => (FILE_CACHE_GRAY, theme::INK),
        TileKind::FreeFileCache => (FREE_FILE_CACHE_GRAY, theme::INK_SECONDARY),
        TileKind::Reserve => (RESERVE_GRAY, theme::INK_SECONDARY),
        TileKind::Free => (FREE_GRAY, theme::INK_SECONDARY),
    }
}

/// Chooses the lines of a tile's label in `rect`: its name and size on one
/// line when they fit, else its name above its size, else its size alone.
/// Returns no lines when not even its size fits. `measure` gives a text's
/// width.
fn choose_label(
    name: &str,
    size: &str,
    rect: Rectangle,
    measure: &dyn Fn(&str) -> f64,
) -> Vec<String> {
    let room = rect.width - 2.0 * LABEL_INDENT;
    let rows = ((rect.height - 2.0 * find_label_top(rect.height)) / LABEL_LINE_HEIGHT).floor();
    let whole = format!("{name} · {size}");
    if rows >= 1.0 && measure(&whole) <= room {
        vec![whole]
    } else if rows >= 2.0 && measure(name) <= room && measure(size) <= room {
        vec![name.to_string(), size.to_string()]
    } else if rows >= 1.0 && measure(size) <= room {
        vec![size.to_string()]
    } else {
        Vec::new()
    }
}

/// Chooses the label of a model's name bar of `width`: its name and size, the
/// name cut short when it must be, else its size alone. The parts in `small`
/// follow while they fit. `measure` gives a text's width. Returns the label,
/// empty when not even the size fits, and the parts that did not fit.
fn choose_bar_label(
    name: &str,
    size: &str,
    small: Vec<String>,
    width: f64,
    measure: &dyn Fn(&str) -> f64,
) -> (String, Vec<String>) {
    let room = width - 2.0 * LABEL_INDENT;
    let mut label = fit_name(name, size, room, measure);
    let mut left_out = Vec::new();
    let mut added = 0;
    for what in small {
        let gap = if added == 0 { "   " } else { " · " };
        let longer = format!("{label}{gap}{what}");
        if !label.is_empty() && measure(&longer) <= room {
            label = longer;
            added += 1;
        } else {
            left_out.push(what);
        }
    }
    (label, left_out)
}

/// Returns "name · size" when it fits in `room`, else the longest start of the
/// name that fits, cut with an ellipsis, before the size, else the size
/// alone, else nothing. `measure` gives a text's width.
fn fit_name(name: &str, size: &str, room: f64, measure: &dyn Fn(&str) -> f64) -> String {
    let whole = format!("{name} · {size}");
    if measure(&whole) <= room {
        return whole;
    }
    let cuts = name.char_indices().map(|(at, _)| at).filter(|&at| at > 0);
    for at in cuts.rev() {
        let cut = format!("{}… · {size}", &name[..at]);
        if measure(&cut) <= room {
            return cut;
        }
    }
    if measure(size) <= room {
        size.to_string()
    } else {
        String::new()
    }
}

/// Returns the space above the label of a tile of `height`: LABEL_TOP, or
/// less in a low tile, so that its one line sits in its middle.
fn find_label_top(height: f64) -> f64 {
    LABEL_TOP.min((height - LABEL_LINE_HEIGHT) / 2.0).max(0.0)
}

/// Returns the line that names the tiles too small for a label, each part
/// after the model that it belongs to, or None when every tile has a label.
fn describe_unlabeled(unlabeled: &[Unlabeled]) -> Option<String> {
    if unlabeled.is_empty() {
        return None;
    }
    let mut groups: Vec<(Option<&str>, Vec<&str>)> = Vec::new();
    for tile in unlabeled {
        match groups.last_mut() {
            Some((owner, list)) if *owner == tile.owner.as_deref() => list.push(&tile.what),
            _ => groups.push((tile.owner.as_deref(), vec![&tile.what])),
        }
    }
    let named: Vec<String> = groups
        .into_iter()
        .map(|(owner, list)| match owner {
            Some(owner) => format!("{owner}: {}", list.join(", ")),
            None => list.join(", "),
        })
        .collect();
    Some(format!("too small to label: {}", named.join("; ")))
}

/// Returns the key under the map: the tints of the first model's parts, and
/// what the colors say.
fn render_key() -> impl IntoElement {
    let color = theme::model_color(0);
    div()
        .flex()
        .items_center()
        .gap_4()
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(theme::INK_SECONDARY))
        .children(TileKind::PARTS.map(|kind| {
            div()
                .flex()
                .items_center()
                .gap_1p5()
                .child(
                    div()
                        .size(px(SWATCH_SIZE))
                        .rounded(px(TILE_RADIUS))
                        .bg(rgb(find_colors(kind, color).0)),
                )
                .child(kind.name())
        }))
        .child(
            div()
                .w_px()
                .h(px(KEY_RULE_HEIGHT))
                .bg(rgba(theme::HAIRLINE)),
        )
        .child(
            div()
                .text_color(rgb(theme::INK_TERTIARY))
                .child("each model in its own color: its name bar dark, its parts light"),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The width of a character in the tests' text: about the width of an
    /// average character of the labels' size.
    const CHARACTER_WIDTH: f64 = 6.0;

    /// Measures `text` at CHARACTER_WIDTH for each character.
    fn measure(text: &str, _bold: bool) -> f64 {
        text.chars().count() as f64 * CHARACTER_WIDTH
    }

    /// The bytes of `gib` GiB.
    fn bytes(gib: f64) -> u64 {
        (gib * GIB) as u64
    }

    /// A model's tile of `parts`, as the status lists them.
    fn model(name: &str, index: usize, parts: &[(TileKind, f64)]) -> MemoryTile {
        let parts: Vec<MemoryTile> = parts.iter().map(|&(kind, gib)| part(kind, gib)).collect();
        let held: u64 = parts.iter().map(|part| part.bytes).sum();
        let states: u64 = parts
            .iter()
            .filter(|part| part.kind == TileKind::States)
            .map(|part| part.bytes)
            .sum();
        MemoryTile {
            name: name.into(),
            kind: TileKind::Model,
            bytes: held,
            title_bytes: held - states,
            parts,
            model: Some(index),
        }
    }

    /// A tile of `kind` without parts.
    fn part(kind: TileKind, gib: f64) -> MemoryTile {
        MemoryTile {
            name: kind.name().into(),
            kind,
            bytes: bytes(gib),
            title_bytes: bytes(gib),
            parts: Vec::new(),
            model: None,
        }
    }

    /// The tiles of a Mac of 128 GiB with two models, the second one small.
    fn tiles() -> Vec<MemoryTile> {
        vec![
            model(
                "deepseek-v4.1-flash",
                0,
                &[
                    (TileKind::Weights, 7.2),
                    (TileKind::Experts, 44.1),
                    (TileKind::Workspace, 0.06),
                    (TileKind::States, 0.33),
                ],
            ),
            model(
                "d1-2b",
                2,
                &[(TileKind::Weights, 3.6), (TileKind::States, 0.2)],
            ),
            part(TileKind::OtherServer, 0.9),
            part(TileKind::OtherPrograms, 19.4),
            part(TileKind::FileCache, 3.6),
            part(TileKind::FreeFileCache, 6.2),
            part(TileKind::Reserve, 10.0),
            part(TileKind::Free, 0.0),
        ]
    }

    /// The map's area in the tests.
    const AREA: Rectangle = Rectangle {
        x: 0.0,
        y: 0.0,
        width: 1000.0,
        height: 500.0,
    };

    #[test]
    fn the_tiles_fill_the_area_with_gaps_between_them() {
        let (placed, _) = place_tiles(&tiles(), AREA, &measure);
        for tile in &placed {
            let rect = tile.rect;
            assert!(rect.x >= 0.0 && rect.y >= 0.0, "{rect:?}");
            assert!(rect.x + rect.width <= AREA.width, "{rect:?}");
            assert!(rect.y + rect.height <= AREA.height, "{rect:?}");
            assert_eq!((rect.x.fract(), rect.width.fract()), (0.0, 0.0));
        }
        // no two tiles come nearer than the gap
        for (i, a) in placed.iter().enumerate() {
            for b in &placed[i + 1..] {
                let (a, b) = (a.rect, b.rect);
                let across = a.x.max(b.x) - (a.x + a.width).min(b.x + b.width);
                let down = a.y.max(b.y) - (a.y + a.height).min(b.y + b.height);
                assert!(across >= TILE_GAP || down >= TILE_GAP, "{a:?} {b:?}");
            }
        }
        // the outer tiles reach the area's edges
        let right = placed
            .iter()
            .map(|t| t.rect.x + t.rect.width)
            .fold(0.0, f64::max);
        let bottom = placed
            .iter()
            .map(|t| t.rect.y + t.rect.height)
            .fold(0.0, f64::max);
        assert_eq!((right, bottom), (AREA.width, AREA.height));
    }

    #[test]
    fn a_model_is_its_name_bar_with_its_parts_below() {
        let (placed, unlabeled) = place_tiles(&tiles(), AREA, &measure);
        let color = theme::model_color(0);
        let bar = &placed[0];
        assert_eq!(bar.rect.height, NAME_BAR_HEIGHT);
        assert_eq!(bar.fill, theme::shade(color, NAME_BAR_SHARE));
        assert!(bar.bold);
        // the bar names the memory without the states, then the workspace,
        // too small for its own label
        assert_eq!(
            bar.lines,
            ["deepseek-v4.1-flash · 51.4 GiB   workspace 0.06 GiB"]
        );
        let experts = placed
            .iter()
            .find(|tile| tile.lines.first().is_some_and(|l| l.starts_with("experts")))
            .expect("the experts' tile");
        assert_eq!(experts.lines, ["experts · 44.1 GiB"]);
        assert_eq!(experts.fill, theme::tint(color, EXPERTS_SHARE));
        assert!(experts.rect.y >= bar.rect.y + NAME_BAR_HEIGHT + TILE_GAP);
        // the states have room for their size alone
        let states_fill = theme::tint(color, STATES_SHARE);
        let states = placed.iter().find(|tile| tile.fill == states_fill);
        assert_eq!(
            states.map(|tile| tile.lines.clone()),
            Some(vec!["0.33 GiB".into()])
        );
        // the third model's parts take the third model color's tints
        let d1_weights = theme::tint(theme::model_color(2), WEIGHTS_SHARE);
        assert!(placed.iter().any(|tile| tile.fill == d1_weights));
        // the empty free memory has no tile
        assert!(!placed.iter().any(|tile| tile.fill == FREE_GRAY));
        // the small model's states have no room on its name bar either, and
        // the server's other memory is too narrow: both are named under the map
        let named = |owner: Option<&str>, what: &str| Unlabeled {
            owner: owner.map(String::from),
            what: what.into(),
        };
        assert_eq!(
            unlabeled,
            [
                named(Some("d1-2b"), "states 0.20 GiB"),
                named(None, "other server memory 0.90 GiB")
            ]
        );
    }

    #[test]
    fn a_label_shrinks_to_fit_its_tile() {
        let rect = |width, height| Rectangle {
            width,
            height,
            ..Rectangle::default()
        };
        let label = |width, height| {
            choose_label("experts", "44.1 GiB", rect(width, height), &|t| {
                measure(t, false)
            })
        };
        assert_eq!(label(200.0, 30.0), ["experts · 44.1 GiB"]);
        assert_eq!(label(80.0, 60.0), ["experts", "44.1 GiB"]);
        assert_eq!(label(80.0, 30.0), ["44.1 GiB"]);
        assert_eq!(label(40.0, 60.0), Vec::<String>::new());
        assert_eq!(label(200.0, 10.0), Vec::<String>::new());
        let bar = |width| {
            fit_name("deepseek-v4.1-flash", "51.4 GiB", width, &|t| {
                measure(t, true)
            })
        };
        assert_eq!(bar(200.0), "deepseek-v4.1-flash · 51.4 GiB");
        assert_eq!(bar(120.0), "deepseek… · 51.4 GiB");
        assert_eq!(bar(60.0), "51.4 GiB");
        assert_eq!(bar(40.0), "");
    }

    #[test]
    fn the_tiles_too_small_for_a_label_are_named_under_the_map() {
        let small = Rectangle {
            width: 300.0,
            height: 40.0,
            ..AREA
        };
        let (_, unlabeled) = place_tiles(&tiles(), small, &measure);
        let note = describe_unlabeled(&unlabeled).expect("some tiles are too small");
        assert!(note.starts_with("too small to label: "), "{note}");
        assert!(note.contains("d1-2b"), "{note}");
        assert_eq!(describe_unlabeled(&[]), None);
        let grouped = describe_unlabeled(&[
            Unlabeled {
                owner: Some("d1-2b".into()),
                what: "states 0.20 GiB".into(),
            },
            Unlabeled {
                owner: Some("d1-2b".into()),
                what: "weights 3.6 GiB".into(),
            },
            Unlabeled {
                owner: None,
                what: "guard pool 0.01 GiB".into(),
            },
        ]);
        assert_eq!(
            grouped.as_deref(),
            Some(
                "too small to label: d1-2b: states 0.20 GiB, weights 3.6 GiB; guard pool 0.01 GiB"
            )
        );
    }
}
