//! The Library tab: the families of models that scripts/download-models.sh
//! fetches, from the catalog in scripts/models.json, each with its parts:
//! the checkpoints and files that its models need. The catalog, not the
//! app's code, names the models.

use gpui::{
    AnyElement, Bounds, ClickEvent, Context, FontWeight, Hsla, IntoElement, ParentElement,
    PathBuilder, Pixels, SharedString, Styled, Window, canvas, div, point, prelude::*, px, rgb,
    rgba,
};
use serde::Deserialize;

use crate::motion::fade_in;
use crate::text::render_message;
use crate::theme;

/// The catalog, built into the app from the repository's scripts folder.
const CATALOG: &str = include_str!("../../scripts/models.json");
/// The height of a family's row.
const FAMILY_ROW_HEIGHT: f32 = 54.0;
/// The height of a part's row.
const PART_ROW_HEIGHT: f32 = 30.0;
/// The size of the button that shows or hides a family's parts.
const TOGGLE_SIZE: f32 = 22.0;
/// The size of the chevron in that button.
const CHEVRON_SIZE: f32 = 10.0;
/// The width of the chevron's line.
const CHEVRON_STROKE: f32 = 1.5;
/// The width of a family's summary at its row's right.
const SUMMARY_WIDTH: f32 = 170.0;
/// The width of a part's size.
const SIZE_WIDTH: f32 = 80.0;
/// The space at the left of a family's parts: under its name, past the
/// toggle.
const PARTS_INDENT: f32 = 42.0;
/// The room between a card's edges and what it holds at its right and at
/// its foot: the family's summary and the box of its parts, whose right
/// edges align, and the space under the box.
const CARD_INSET: f32 = 14.0;
/// The radius of the corners of a family's parts.
const PARTS_RADIUS: f32 = 10.0;
/// The size of a family's name.
const FAMILY_NAME_SIZE: f32 = 13.0;
/// The bytes in a kilobyte, as disks count them.
const BYTES_PER_KILOBYTE: f64 = 1000.0;

/// A family of models in the catalog: the models of one maker that share
/// their parts.
#[derive(Clone, Debug, Deserialize)]
pub struct Family {
    /// Its name.
    pub name: String,
    /// What its models do.
    #[serde(rename = "use")]
    pub purpose: String,
    /// Its parts, in the order that they show.
    pub parts: Vec<Part>,
}

/// A part of a family: a checkpoint or files that its models need.
#[derive(Clone, Debug, Deserialize)]
pub struct Part {
    /// What its row says.
    pub name: String,
    /// What it is for, or empty.
    #[serde(default)]
    pub note: String,
    /// The files that it holds, under the models folder; a * in a name
    /// stands for any text.
    pub files: Vec<String>,
    /// Its size, as the download script gives it.
    pub bytes: u64,
}

/// The catalog of the models that the download script fetches.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Catalog {
    /// The families, in the order that they show.
    pub families: Vec<Family>,
}

/// Returns the catalog that the app holds, or why it cannot be read.
pub fn read_catalog() -> Result<Catalog, String> {
    serde_json::from_str(CATALOG).map_err(|error| format!("cannot read the catalog: {error}"))
}

/// Returns the repositories that `family`'s parts come from, each once: the
/// first two folders of their files' paths, the maker's and the model's.
pub fn list_repositories(family: &Family) -> Vec<String> {
    let mut repositories: Vec<String> = Vec::new();
    for file in family.parts.iter().flat_map(|part| &part.files) {
        let mut folders = file.splitn(3, '/');
        if let (Some(maker), Some(model), Some(_)) =
            (folders.next(), folders.next(), folders.next())
        {
            let repository = format!("{maker}/{model}");
            if !repositories.contains(&repository) {
                repositories.push(repository);
            }
        }
    }
    repositories
}

/// Returns `bytes` as disks count them, in kB, MB, GB or TB, with tenths
/// below 100 of its unit.
pub fn format_disk_bytes(bytes: u64) -> String {
    /// The units, each a kilobyte times the one before.
    const UNITS: [&str; 4] = ["kB", "MB", "GB", "TB"];
    /// The size from which a figure shows no tenths.
    const WHOLE_FROM: f64 = 100.0;
    let mut size = bytes as f64 / BYTES_PER_KILOBYTE;
    let mut unit = 0;
    while size >= BYTES_PER_KILOBYTE && unit + 1 < UNITS.len() {
        size /= BYTES_PER_KILOBYTE;
        unit += 1;
    }
    if size >= WHOLE_FROM {
        format!("{size:.0} {}", UNITS[unit])
    } else {
        format!("{size:.1} {}", UNITS[unit])
    }
}

/// The Library tab's state: the catalog, and which families show their
/// parts.
pub struct LibraryView {
    /// The catalog, or why it cannot be read.
    catalog: Result<Catalog, String>,
    /// Whether each family, by its place in the catalog, shows its parts.
    expanded: Vec<bool>,
}

impl LibraryView {
    /// Returns the tab's state with the app's catalog, the first family's
    /// parts shown.
    pub fn new() -> LibraryView {
        let catalog = read_catalog();
        let count = catalog.as_ref().map_or(0, |catalog| catalog.families.len());
        let expanded = (0..count).map(|index| index == 0).collect();
        LibraryView { catalog, expanded }
    }
}

/// Paints a chevron in `bounds`, in `color`: pointing right, or down when
/// `open`.
fn paint_chevron(bounds: Bounds<Pixels>, open: bool, color: Hsla, window: &mut Window) {
    // The chevron's three points in a box CHEVRON_SIZE wide: a right angle
    // whose tip is at the box's middle.
    let points: [(f32, f32); 3] = if open {
        [(2.0, 3.5), (5.0, 6.5), (8.0, 3.5)]
    } else {
        [(3.5, 2.0), (6.5, 5.0), (3.5, 8.0)]
    };
    let origin = bounds.center() - point(px(CHEVRON_SIZE / 2.0), px(CHEVRON_SIZE / 2.0));
    let mut path = PathBuilder::stroke(px(CHEVRON_STROKE));
    let points: Vec<_> = points
        .iter()
        .map(|&(left, top)| origin + point(px(left), px(top)))
        .collect();
    path.add_polygon(&points, false);
    if let Ok(path) = path.build() {
        window.paint_path(path, color);
    }
}

/// Returns the row of `part`: its name and what it is for, and its size.
fn render_part(part: &Part) -> impl IntoElement {
    div()
        .h(px(PART_ROW_HEIGHT))
        .px_3()
        .flex()
        .items_center()
        .gap_2p5()
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_baseline()
                .gap_2()
                .child(SharedString::from(part.name.clone()))
                .child(
                    div()
                        .truncate()
                        .text_size(theme::SMALL_TEXT_SIZE)
                        .text_color(rgb(theme::INK_TERTIARY))
                        .child(SharedString::from(part.note.clone())),
                ),
        )
        .child(
            div()
                .flex_none()
                .w(px(SIZE_WIDTH))
                .flex()
                .justify_end()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_SECONDARY))
                .child(format_disk_bytes(part.bytes)),
        )
}

/// Returns the card of `family`, the family at `index`: its toggle, its name
/// and what its models do, its repositories, and its size; with its parts
/// under them when `expanded`. A click on the toggle shows or hides the
/// parts, through `library_of`, the tab's state in `V`.
fn render_family<V: 'static>(
    (index, family): (usize, &Family),
    expanded: bool,
    library_of: fn(&mut V) -> &mut LibraryView,
    cx: &mut Context<V>,
) -> AnyElement {
    let chevron = canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            paint_chevron(bounds, expanded, rgb(theme::INK_SECONDARY).into(), window);
        },
    )
    .size(px(CHEVRON_SIZE));
    let toggle = div()
        .id(("library-toggle", index))
        .flex_none()
        .size(px(TOGGLE_SIZE))
        .rounded(px(TOGGLE_SIZE / 4.0))
        .flex()
        .items_center()
        .justify_center()
        .hover(|toggle| toggle.bg(rgba(theme::TRACK)))
        .child(chevron)
        .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
            let library = library_of(view);
            if let Some(shown) = library.expanded.get_mut(index) {
                *shown = !*shown;
            }
            cx.notify();
        }));
    let bytes: u64 = family.parts.iter().map(|part| part.bytes).sum();
    let row = div()
        .h(px(FAMILY_ROW_HEIGHT))
        .pl_2p5()
        .pr(px(CARD_INSET))
        .flex()
        .items_center()
        .gap_2p5()
        .child(toggle)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap_0p5()
                .child(
                    div()
                        .flex()
                        .items_baseline()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(FAMILY_NAME_SIZE))
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(SharedString::from(family.name.clone())),
                        )
                        .child(
                            div()
                                .text_size(theme::SMALL_TEXT_SIZE)
                                .text_color(rgb(theme::INK_SECONDARY))
                                .child(SharedString::from(family.purpose.clone())),
                        ),
                )
                .child(
                    div()
                        .truncate()
                        .text_size(theme::SMALL_TEXT_SIZE)
                        .text_color(rgb(theme::INK_TERTIARY))
                        .child(SharedString::from(list_repositories(family).join(" · "))),
                ),
        )
        .child(
            div()
                .flex_none()
                .w(px(SUMMARY_WIDTH))
                .flex()
                .justify_end()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_SECONDARY))
                .child(format!("{} in all", format_disk_bytes(bytes))),
        );
    let parts = expanded.then(|| {
        let last = family.parts.len().saturating_sub(1);
        let rows = family.parts.iter().enumerate().map(|(place, part)| {
            div()
                .when(place < last, |row| {
                    row.border_b_1().border_color(rgba(theme::HAIRLINE))
                })
                .child(render_part(part))
        });
        fade_in(
            div()
                .ml(px(PARTS_INDENT))
                .mr(px(CARD_INSET))
                .mb(px(CARD_INSET))
                .rounded(px(PARTS_RADIUS))
                .bg(rgb(theme::GROUND))
                .border_1()
                .border_color(rgba(theme::HAIRLINE))
                .flex()
                .flex_col()
                .children(rows),
            ("library-parts", index),
        )
    });
    div()
        .flex_none()
        .rounded(theme::TILE_RADIUS)
        .bg(rgb(theme::PANEL))
        .flex()
        .flex_col()
        .child(row)
        .children(parts)
        .into_any_element()
}

/// Returns the Library tab: a card for each family of the catalog, or why
/// the catalog cannot be read. Clicks change `library`, the tab's state,
/// through `library_of`.
pub fn render_library<V: 'static>(
    library: &LibraryView,
    library_of: fn(&mut V) -> &mut LibraryView,
    cx: &mut Context<V>,
) -> AnyElement {
    let catalog = match &library.catalog {
        Ok(catalog) => catalog,
        Err(trouble) => return render_message(trouble.clone()),
    };
    let cards: Vec<AnyElement> = catalog
        .families
        .iter()
        .enumerate()
        .map(|(index, family)| {
            let expanded = library.expanded.get(index).copied().unwrap_or(false);
            render_family((index, family), expanded, library_of, cx)
        })
        .collect();
    // The same margins as the other views.
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(
            div()
                .id("library")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .flex()
                .flex_col()
                .gap_1p5()
                .children(cards),
        )
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The catalog reads, each family has parts, and a part's name is unique
    /// in its family.
    #[test]
    fn the_catalog_reads_and_names_its_parts_once() {
        let catalog = read_catalog().unwrap();
        assert!(!catalog.families.is_empty());
        for family in &catalog.families {
            assert!(!family.parts.is_empty(), "{}", family.name);
            for (index, part) in family.parts.iter().enumerate() {
                let again = family.parts[index + 1..]
                    .iter()
                    .any(|other| other.name == part.name);
                assert!(!again, "{}: {} twice", family.name, part.name);
                assert!(!part.files.is_empty() && part.bytes > 0, "{}", part.name);
            }
            assert!(!list_repositories(family).is_empty(), "{}", family.name);
        }
    }

    #[test]
    fn a_size_shows_three_figures_in_its_unit() {
        assert_eq!(format_disk_bytes(510_000_000_000), "510 GB");
        assert_eq!(format_disk_bytes(20_200_000_000), "20.2 GB");
        assert_eq!(format_disk_bytes(46_000_000), "46.0 MB");
        assert_eq!(format_disk_bytes(3_900_000_000), "3.9 GB");
        assert_eq!(format_disk_bytes(1_210_000_000_000), "1.2 TB");
    }
}
