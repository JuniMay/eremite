//! The Memory tab: the Mac's installed memory. A bar at the top holds each
//! model's memory, in its color, and the room left under the models' limit.
//! Under it is a map of tiles, each as large as its bytes: the terminal UI's
//! tiles and layout. Each model is a group outlined in its color, with its
//! name above its parts, which are tints of that color. The rest of the
//! memory is gray, lighter for memory that is free to take. Resting the
//! pointer on a tile, a group or a part of the bar shows what it is and its
//! size.

use std::cell::Cell;
use std::rc::Rc;

use eremite_status_view::memory::{MemoryTile, TileKind, format_tile_gib, list_memory_tiles};
use eremite_status_view::status::ModelStatus;
use eremite_status_view::treemap::{Rectangle, lay_out_squarified};
use gpui::{
    AnyElement, EntityId, Font, FontWeight, IntoElement, ParentElement, Pixels, SharedString, Size,
    Stateful, Styled, TextRun, Window, canvas, div, prelude::*, px, rgb, transparent_black,
};

use crate::bar::{BarPart, render_bar};
use crate::feed::ServerStatus;
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::text::{format_gib, render_message};
use crate::theme;
use crate::tooltip::show_on_hover;

/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;
/// The gap between two tiles, so that tiles side by side stay apart.
const TILE_GAP: f64 = 2.0;
/// The radius of a tile's corners: small, so that the map stays flat.
const TILE_RADIUS: f32 = 2.0;
/// The height of a model's title, above its parts.
const TITLE_HEIGHT: f64 = 20.0;
/// The space between a model's outline and its parts.
const GROUP_INSET: f64 = 3.0;
/// The radius of a model's outline's corners.
const GROUP_RADIUS: f32 = 4.0;
/// The share of a model's color in its title, the rest black: dark enough for
/// small text on the window's ground.
const TITLE_SHARE: f32 = 0.6;
/// The space between a tile's left edge and its label, and between its label
/// and its right edge.
const LABEL_INDENT: f64 = 8.0;
/// The most space between a tile's top edge and its label. A low tile puts
/// its one line in its middle instead.
const LABEL_TOP: f64 = 6.0;
/// The height of a line of a tile's label.
const LABEL_LINE_HEIGHT: f64 = 15.0;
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
/// The share of the accent in the bar's room left under the models' limit,
/// the rest white.
const LIMIT_ROOM_SHARE: f32 = 0.2;
/// The gray of the server's memory that no model counts: the darkest gray.
const SERVER_GRAY: u32 = 0xBDBDC2;
/// The gray of the guard pool, between the server's and other programs'.
const GUARD_POOL_GRAY: u32 = 0xC7C7CC;
/// The gray of other programs' memory.
const PROGRAMS_GRAY: u32 = 0xD1D1D6;
/// The gray of the file cache that the server leaves to the system.
const FILE_CACHE_GRAY: u32 = 0xE3E3E8;
/// The gray of the reclaimable file cache: lighter, as it counts as
/// available.
const RECLAIMABLE_FILE_CACHE_GRAY: u32 = 0xECECF0;
/// The gray of the reserve.
const RESERVE_GRAY: u32 = 0xF0F0F3;
/// The gray of the free memory: the lightest.
const FREE_GRAY: u32 = 0xF8F8FA;

/// Returns the Memory tab of `status`: the bar of the models' memory, and the
/// map of the memory's tiles in the room left. The map lays out at its size
/// in the last frame, which `map_size` keeps; when the size changes, the map
/// asks the view `view` for a new frame. `window` measures the labels.
pub fn render_memory(
    status: &ServerStatus,
    map_size: &Rc<Cell<Size<Pixels>>>,
    view: EntityId,
    window: &Window,
) -> AnyElement {
    let Some(first) = status.models.first() else {
        return render_message("The server serves no models".into());
    };
    let tiles = list_memory_tiles(&first.status);
    let size = map_size.get();
    let area = Rectangle {
        x: 0.0,
        y: 0.0,
        width: f64::from(size.width).floor(),
        height: f64::from(size.height).floor(),
    };
    let measure = |text: &str, bold: bool| measure_label(window, text, bold);
    let placed = place_tiles(&tiles, area, &measure);
    let measured = map_size.clone();
    let measurer = canvas(
        move |bounds, window, _| {
            if measured.get() != bounds.size {
                measured.set(bounds.size);
                // A view that changes while the window draws gets no frame
                // of its own, so the change asks for the next frame.
                window.on_next_frame(move |_, cx| cx.notify(view));
            }
        },
        |_, _, _, _| {},
    )
    .absolute()
    .size_full();
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(render_bar(
            "models-memory",
            list_limit_parts(&first.status, &tiles),
            Some(describe_installed(&first.status)),
            theme::BAR_HEIGHT,
        ))
        .child(
            div()
                .flex_1()
                .min_h_0()
                .relative()
                .child(measurer)
                .children(placed.into_iter().enumerate().map(render_tile)),
        )
        .into_any_element()
}

/// Lists the parts of the bar of the models' memory, against the memory
/// installed: each model's memory in its color, then the room left under the
/// models' limit in a tint of the accent.
fn list_limit_parts(status: &ModelStatus, tiles: &[MemoryTile]) -> Vec<BarPart> {
    let installed = status.engine_counters.memory.total.max(1) as f64;
    let models = tiles.iter().filter(|tile| tile.kind == TileKind::Model);
    let mut parts: Vec<BarPart> = models
        .clone()
        .map(|tile| BarPart {
            share: tile.bytes as f64 / installed,
            color: theme::model_color(tile.model.unwrap_or_default()),
            tip: Some(format!("{}: {} GiB", tile.name, format_gib(tile.bytes))),
        })
        .collect();
    let held: u64 = models.map(|tile| tile.bytes).sum();
    let limit = status.model_memory_budget.limit;
    parts.push(BarPart {
        share: limit.saturating_sub(held) as f64 / installed,
        color: theme::tint(theme::ACCENT, LIMIT_ROOM_SHARE),
        tip: Some(describe_limit(limit, status.memory_gib)),
    });
    parts
}

/// Returns what the room under the models' limit says: the limit now, and the
/// setting `memory_gib` too when the limit now is less than it, as when other
/// programs take memory. A setting of 0 sets no fixed limit.
fn describe_limit(limit: u64, memory_gib: f64) -> String {
    let now = format_gib(limit);
    let set = format!("{memory_gib:.1}");
    if memory_gib > 0.0 && now != set {
        format!("Models' limit: {now} GiB now, {set} GiB set")
    } else {
        format!("Models' limit: {now} GiB")
    }
}

/// Returns what the bar's track says: the memory installed, wired and
/// swapped.
fn describe_installed(status: &ModelStatus) -> String {
    let memory = &status.engine_counters.memory;
    format!(
        "Installed: {:.0} GiB, wired {} GiB, swap {} GiB",
        memory.total as f64 / GIB,
        format_gib(memory.wired),
        format_gib(memory.swap_used)
    )
}

/// Returns the width of `text` in the views' small text, bold or not, as the
/// window's text system lays it out.
fn measure_label(window: &Window, text: &str, bold: bool) -> f64 {
    let font = window.text_style().font();
    let font = if bold {
        Font {
            weight: FontWeight::SEMIBOLD,
            ..font
        }
    } else {
        font
    };
    let run = TextRun {
        len: text.len(),
        font,
        color: rgb(theme::INK).into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    let text = SharedString::from(text.to_string());
    let line = window
        .text_system()
        .shape_line(text, theme::SMALL_TEXT_SIZE, &[run], None);
    f64::from(line.width)
}

/// How a tile of the map looks.
#[derive(Clone, Copy, Debug, PartialEq)]
enum TileLook {
    /// A model's group: an outline in this color around its title and its
    /// parts.
    Group(u32),
    /// A tile filled with this color.
    Fill(u32),
}

/// A tile as the map draws it.
#[derive(Clone, Debug, PartialEq)]
struct PlacedTile {
    /// Where it goes, from the map's top left corner.
    rect: Rectangle,
    /// How it looks.
    look: TileLook,
    /// The lines of its label, from the top; none when no label fits. A
    /// group's label is its title.
    lines: Vec<String>,
    /// The color of its label.
    ink: u32,
    /// What its tooltip says.
    tip: String,
}

/// Places `tiles` in `area`, each with its look, the label that fits it and
/// its tooltip. A model's group comes before its parts, so that its parts lie
/// over it. `measure` gives a text's width, bold or not.
fn place_tiles(
    tiles: &[MemoryTile],
    area: Rectangle,
    measure: &dyn Fn(&str, bool) -> f64,
) -> Vec<PlacedTile> {
    let mut placed = Vec::new();
    let sizes: Vec<u64> = tiles.iter().map(|tile| tile.bytes).collect();
    for (tile, rect) in tiles.iter().zip(lay_out_with_gaps(&sizes, area)) {
        if tile.bytes == 0 || rect.width <= 0.0 || rect.height <= 0.0 {
            continue;
        }
        if tile.kind == TileKind::Model {
            placed.extend(place_model(tile, rect, measure));
            continue;
        }
        let size = format_tile_gib(tile.bytes);
        let (fill, ink) = find_colors(tile.kind, 0);
        placed.push(PlacedTile {
            rect,
            look: TileLook::Fill(fill),
            lines: choose_label(&tile.name, &size, rect, &|text| measure(text, false)),
            ink,
            tip: format!("{}: {size}", capitalize_first(&tile.name)),
        });
    }
    placed
}

/// Places a model's tile in `rect`: its group, outlined in its color with its
/// name and size above its parts, and its parts inside, in tints of its
/// color. Returns the group, then the parts with room in the group.
fn place_model(
    tile: &MemoryTile,
    rect: Rectangle,
    measure: &dyn Fn(&str, bool) -> f64,
) -> Vec<PlacedTile> {
    let color = theme::model_color(tile.model.unwrap_or_default());
    let size = format_tile_gib(tile.title_bytes);
    let title_rect = Rectangle {
        height: TITLE_HEIGHT.min(rect.height),
        ..rect
    };
    let states = tile.bytes - tile.title_bytes;
    let tip = match states {
        0 => format!("{}: {size}", tile.name),
        _ => format!(
            "{}: {size} and {} of states",
            tile.name,
            format_tile_gib(states)
        ),
    };
    let mut placed = vec![PlacedTile {
        rect,
        look: TileLook::Group(color),
        lines: choose_label(&tile.name, &size, title_rect, &|text| measure(text, true)),
        ink: theme::shade(color, TITLE_SHARE),
        tip,
    }];
    let inside = Rectangle {
        x: rect.x + GROUP_INSET,
        y: rect.y + TITLE_HEIGHT,
        width: (rect.width - 2.0 * GROUP_INSET).max(0.0),
        height: (rect.height - TITLE_HEIGHT - GROUP_INSET).max(0.0),
    };
    let sizes: Vec<u64> = tile.parts.iter().map(|part| part.bytes).collect();
    for (part, part_rect) in tile.parts.iter().zip(lay_out_with_gaps(&sizes, inside)) {
        if part_rect.width <= 0.0 || part_rect.height <= 0.0 {
            continue;
        }
        let (fill, ink) = find_colors(part.kind, color);
        let part_size = format_tile_gib(part.bytes);
        placed.push(PlacedTile {
            rect: part_rect,
            look: TileLook::Fill(fill),
            lines: choose_label(&part.name, &part_size, part_rect, &|text| {
                measure(text, false)
            }),
            ink,
            tip: format!("{} {}: {part_size}", tile.name, part.name),
        });
    }
    placed
}

/// Returns `text` with its first letter upper case, as a tooltip begins.
fn capitalize_first(text: &str) -> String {
    let mut letters = text.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => String::new(),
    }
}

/// Returns the tile at `index` of the map: its group's outline or its fill,
/// its label, and its tooltip.
fn render_tile((index, tile): (usize, PlacedTile)) -> Stateful<gpui::Div> {
    let rect = tile.rect;
    let (label_top, bold) = match tile.look {
        TileLook::Group(_) => (find_label_top(TITLE_HEIGHT.min(rect.height)), true),
        TileLook::Fill(_) => (find_label_top(rect.height), false),
    };
    let label = div()
        .absolute()
        .left(px(LABEL_INDENT as f32))
        .top(px(label_top as f32))
        .line_height(px(LABEL_LINE_HEIGHT as f32))
        .whitespace_nowrap()
        .children(
            tile.lines
                .into_iter()
                .map(|line| div().child(SharedString::from(line))),
        );
    let base = div()
        .id(("memory-tile", index))
        .absolute()
        .left(px(rect.x as f32))
        .top(px(rect.y as f32))
        .w(px(rect.width as f32))
        .h(px(rect.height as f32))
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(tile.ink))
        .when(bold, |tile| tile.font_weight(FontWeight::SEMIBOLD))
        .block_mouse_except_scroll()
        .on_hover(show_on_hover(tile.tip));
    let (base, ground) = match tile.look {
        TileLook::Group(outline) => (
            base.border_1().border_color(transparent_black()),
            SmoothLook {
                radius: px(GROUP_RADIUS),
                fill: None,
                border: Some((px(1.0), rgb(outline))),
            },
        ),
        TileLook::Fill(fill) => (
            base,
            SmoothLook {
                radius: px(TILE_RADIUS),
                fill: Some(rgb(fill)),
                border: None,
            },
        ),
    };
    base.child(render_smooth_ground(ground)).child(label)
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

/// Returns the fill and the label's color of a tile of `kind`. A model's
/// parts are tints of `color`, the model's, and its group is outlined in it.
/// The rest is gray, whatever `color` is.
fn find_colors(kind: TileKind, color: u32) -> (u32, u32) {
    let part = |share| {
        (
            theme::tint(color, share),
            theme::shade(color, PART_INK_SHARE),
        )
    };
    match kind {
        TileKind::Model => (color, theme::shade(color, TITLE_SHARE)),
        TileKind::Weights => part(WEIGHTS_SHARE),
        TileKind::Experts => part(EXPERTS_SHARE),
        TileKind::Workspace => part(WORKSPACE_SHARE),
        TileKind::States => part(STATES_SHARE),
        TileKind::OtherServer => (SERVER_GRAY, theme::INK),
        TileKind::GuardPool => (GUARD_POOL_GRAY, theme::INK),
        TileKind::OtherPrograms => (PROGRAMS_GRAY, theme::INK),
        TileKind::FileCache => (FILE_CACHE_GRAY, theme::INK),
        TileKind::ReclaimableFileCache => (RECLAIMABLE_FILE_CACHE_GRAY, theme::INK_SECONDARY),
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

/// Returns the space above the label of a tile of `height`: LABEL_TOP, or
/// less in a low tile, so that its one line sits in its middle.
fn find_label_top(height: f64) -> f64 {
    LABEL_TOP.min((height - LABEL_LINE_HEIGHT) / 2.0).max(0.0)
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
            part(TileKind::ReclaimableFileCache, 6.2),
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
        let placed = place_tiles(&tiles(), AREA, &measure);
        let fills: Vec<Rectangle> = placed
            .iter()
            .filter(|tile| matches!(tile.look, TileLook::Fill(_)))
            .map(|tile| tile.rect)
            .collect();
        for rect in &fills {
            assert!(rect.x >= 0.0 && rect.y >= 0.0, "{rect:?}");
            assert!(rect.x + rect.width <= AREA.width, "{rect:?}");
            assert!(rect.y + rect.height <= AREA.height, "{rect:?}");
            assert_eq!((rect.x.fract(), rect.width.fract()), (0.0, 0.0));
        }
        // no two filled tiles come nearer than the gap
        for (i, a) in fills.iter().enumerate() {
            for b in &fills[i + 1..] {
                let across = a.x.max(b.x) - (a.x + a.width).min(b.x + b.width);
                let down = a.y.max(b.y) - (a.y + a.height).min(b.y + b.height);
                assert!(across >= TILE_GAP || down >= TILE_GAP, "{a:?} {b:?}");
            }
        }
        // the outer tiles reach the area's edges
        let right = placed
            .iter()
            .map(|tile| tile.rect.x + tile.rect.width)
            .fold(0.0, f64::max);
        let bottom = placed
            .iter()
            .map(|tile| tile.rect.y + tile.rect.height)
            .fold(0.0, f64::max);
        assert_eq!((right, bottom), (AREA.width, AREA.height));
        // every tile tells what it is on hover
        assert!(placed.iter().all(|tile| !tile.tip.is_empty()));
    }

    #[test]
    fn a_model_is_a_group_with_its_title_above_its_parts() {
        let placed = place_tiles(&tiles(), AREA, &measure);
        let color = theme::model_color(0);
        let group = &placed[0];
        assert_eq!(group.look, TileLook::Group(color));
        // the title names the memory without the states; the states show on
        // hover
        assert_eq!(group.lines, ["deepseek-v4.1-flash · 51.4 GiB"]);
        assert_eq!(
            group.tip,
            "deepseek-v4.1-flash: 51.4 GiB and 0.33 GiB of states"
        );
        let experts_fill = theme::tint(color, EXPERTS_SHARE);
        let experts = placed
            .iter()
            .find(|tile| tile.look == TileLook::Fill(experts_fill))
            .expect("the experts' tile");
        assert_eq!(experts.lines, ["experts · 44.1 GiB"]);
        assert_eq!(experts.tip, "deepseek-v4.1-flash experts: 44.1 GiB");
        // the parts lie inside the group, under its title
        let inside = |rect: Rectangle| {
            rect.x >= group.rect.x + GROUP_INSET
                && rect.y >= group.rect.y + TITLE_HEIGHT
                && rect.x + rect.width <= group.rect.x + group.rect.width - GROUP_INSET
                && rect.y + rect.height <= group.rect.y + group.rect.height - GROUP_INSET
        };
        assert!(
            inside(experts.rect),
            "{:?} in {:?}",
            experts.rect,
            group.rect
        );
        // the third model's parts take the third model color's tints
        let d1_weights = theme::tint(theme::model_color(2), WEIGHTS_SHARE);
        assert!(
            placed
                .iter()
                .any(|tile| tile.look == TileLook::Fill(d1_weights))
        );
        // the empty free memory has no tile, and the rest reads in sentence
        // case
        assert!(
            !placed
                .iter()
                .any(|tile| tile.look == TileLook::Fill(FREE_GRAY))
        );
        assert!(
            placed
                .iter()
                .any(|tile| tile.tip == "Other programs: 19.4 GiB")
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
            choose_label("experts", "44.1 GiB", rect(width, height), &|text| {
                measure(text, false)
            })
        };
        assert_eq!(label(200.0, 30.0), ["experts · 44.1 GiB"]);
        assert_eq!(label(80.0, 60.0), ["experts", "44.1 GiB"]);
        assert_eq!(label(80.0, 30.0), ["44.1 GiB"]);
        assert_eq!(label(40.0, 60.0), Vec::<String>::new());
        assert_eq!(label(200.0, 10.0), Vec::<String>::new());
        assert_eq!(
            capitalize_first("reclaimable file cache"),
            "Reclaimable file cache"
        );
        assert_eq!(capitalize_first(""), "");
    }

    #[test]
    fn the_bar_holds_each_model_then_the_room_under_the_limit() {
        let json = format!(
            r#"{{"memory_gib": 80.0, "model_memory_budget": {{"limit": {}}},
            "engine_counters": {{"memory": {{"total": {}, "wired": {}}}}}}}"#,
            bytes(80.0),
            bytes(128.0),
            bytes(79.0),
        );
        let status: ModelStatus = serde_json::from_str(&json).expect("the worker's form");
        let tiles = tiles();
        let parts = list_limit_parts(&status, &tiles);
        let tips: Vec<&str> = parts
            .iter()
            .map(|part| part.tip.as_deref().unwrap_or_default())
            .collect();
        assert_eq!(
            tips,
            [
                "deepseek-v4.1-flash: 51.7 GiB",
                "d1-2b: 3.8 GiB",
                "Models' limit: 80.0 GiB"
            ]
        );
        // the setting shows only when the limit now is less
        assert_eq!(
            describe_limit(bytes(68.0), 80.0),
            "Models' limit: 68.0 GiB now, 80.0 GiB set"
        );
        assert_eq!(describe_limit(bytes(68.0), 0.0), "Models' limit: 68.0 GiB");
        assert_eq!(parts[0].color, theme::model_color(0));
        assert_eq!(parts[1].color, theme::model_color(2));
        let held = tiles[0].bytes + tiles[1].bytes;
        let room = (bytes(80.0) - held) as f64 / bytes(128.0) as f64;
        assert!((parts[2].share - room).abs() < f64::EPSILON);
        assert_eq!(
            describe_installed(&status),
            "Installed: 128 GiB, wired 79.0 GiB, swap 0.0 GiB"
        );
    }
}
