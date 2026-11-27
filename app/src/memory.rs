//! The Memory tab: the Mac's installed memory as a map of tiles, each as large
//! as its bytes. The tiles and their layout are the terminal UI's. Each model
//! is its name bar, in a shade of its color, with its parts below in tints of
//! that color. The rest of the memory is gray, lighter for memory that is free
//! to take. The line above the map gives the figures that the tiles do not
//! show, and a key under the map names the parts' tints.

use eremite_status_view::memory::{MemoryTile, TileKind, list_memory_tiles};
use eremite_status_view::status::ModelStatus;
use eremite_status_view::treemap::{Rectangle, lay_out_squarified};
use gpui::{
    AnyElement, Bounds, IntoElement, ParentElement, Pixels, SharedString, Styled, Window, canvas,
    div, fill, point, px, rgb, rgba, size,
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

/// Returns the map of `tiles`, which takes the room left.
fn render_map(tiles: Vec<MemoryTile>) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds, _, window, _| paint_map(&tiles, bounds, window),
    )
    .flex_1()
    .min_h_0()
    .w_full()
}

/// Paints the map of `tiles` in `bounds`.
fn paint_map(tiles: &[MemoryTile], bounds: Bounds<Pixels>, window: &mut Window) {
    let area = Rectangle {
        x: 0.0,
        y: 0.0,
        width: f64::from(bounds.size.width).floor(),
        height: f64::from(bounds.size.height).floor(),
    };
    let at = |x: f64, y: f64| {
        point(
            bounds.origin.x + px(x as f32),
            bounds.origin.y + px(y as f32),
        )
    };
    for tile in place_tiles(tiles, area) {
        let rect = tile.rect;
        let tile_size = size(px(rect.width as f32), px(rect.height as f32));
        let quad = fill(Bounds::new(at(rect.x, rect.y), tile_size), rgb(tile.fill));
        window.paint_quad(quad.corner_radii(px(TILE_RADIUS)));
    }
}

/// A tile as the map paints it.
#[derive(Clone, Debug, PartialEq)]
struct PlacedTile {
    /// Where it goes, from the map's top left corner.
    rect: Rectangle,
    /// Its color.
    fill: u32,
}

/// Places `tiles` in `area`, each in its color. Returns the tiles to paint:
/// those with room in the map.
fn place_tiles(tiles: &[MemoryTile], area: Rectangle) -> Vec<PlacedTile> {
    let mut placed = Vec::new();
    let sizes: Vec<u64> = tiles.iter().map(|tile| tile.bytes).collect();
    for (tile, rect) in tiles.iter().zip(lay_out_with_gaps(&sizes, area)) {
        if tile.kind == TileKind::Model {
            placed.extend(place_model(tile, rect));
        } else if rect.width > 0.0 && rect.height > 0.0 {
            let (fill, _) = find_colors(tile.kind, 0);
            placed.push(PlacedTile { rect, fill });
        }
    }
    placed
}

/// Places a model's tile in `rect`: its name bar on top, in a shade of its
/// color, and its parts below, in tints of it. Returns the tiles to paint.
fn place_model(tile: &MemoryTile, rect: Rectangle) -> Vec<PlacedTile> {
    let color = theme::model_color(tile.model.unwrap_or_default());
    let bar = PlacedTile {
        rect: Rectangle {
            height: rect.height.min(NAME_BAR_HEIGHT),
            ..rect
        },
        fill: find_colors(TileKind::Model, color).0,
    };
    let below = Rectangle {
        y: rect.y + NAME_BAR_HEIGHT + TILE_GAP,
        height: (rect.height - NAME_BAR_HEIGHT - TILE_GAP).max(0.0),
        ..rect
    };
    let sizes: Vec<u64> = tile.parts.iter().map(|part| part.bytes).collect();
    let parts = tile
        .parts
        .iter()
        .zip(lay_out_with_gaps(&sizes, below))
        .map(|(part, part_rect)| PlacedTile {
            rect: part_rect,
            fill: find_colors(part.kind, color).0,
        });
    [bar]
        .into_iter()
        .chain(parts)
        .filter(|placed| placed.rect.width > 0.0 && placed.rect.height > 0.0)
        .collect()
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
        let placed = place_tiles(&tiles(), AREA);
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
        let placed = place_tiles(&tiles(), AREA);
        let color = theme::model_color(0);
        let bar = &placed[0];
        assert_eq!(bar.rect.height, NAME_BAR_HEIGHT);
        assert_eq!(bar.fill, theme::shade(color, NAME_BAR_SHARE));
        let experts_fill = theme::tint(color, EXPERTS_SHARE);
        let experts = placed
            .iter()
            .find(|tile| tile.fill == experts_fill)
            .expect("the experts' tile");
        assert!(experts.rect.y >= bar.rect.y + NAME_BAR_HEIGHT + TILE_GAP);
        // the third model's parts take the third model color's tints
        let d1_weights = theme::tint(theme::model_color(2), WEIGHTS_SHARE);
        assert!(placed.iter().any(|tile| tile.fill == d1_weights));
        // the empty free memory has no tile
        assert!(!placed.iter().any(|tile| tile.fill == FREE_GRAY));
    }
}
