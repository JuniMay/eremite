//! The Library tab: the families of models of the catalog in
//! scripts/models.json, each with its parts: the checkpoints and files that
//! its models need, what of each lies in the models folder, and their
//! downloads. The catalog, not the app's code, names the models.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use futures::StreamExt;
use futures::channel::mpsc::UnboundedSender;
use gpui::{
    Animation, AnimationExt, AnyElement, Bounds, Canvas, ClickEvent, ContentMask, Context, Div,
    ElementId, FontWeight, Hsla, IntoElement, ParentElement, PathBuilder, Pixels, SharedString,
    Stateful, Styled, Window, canvas, div, ease_out_quint, fill, point, prelude::*, px, rgb, rgba,
    size, transparent_black,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::download::{DownloadNews, DownloadState, PartDownload, describe_held, describe_pace};
use crate::scroll_bar::{keep_scroll_handle, render_scroll_bar};
use crate::settings::expand_home;
use crate::settings_window::read_settings_file;
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::text::{render_message, section_label, tabular_figures};
use crate::theme;
use crate::tooltip::show_on_hover;

/// The catalog, built into the app from the repository's scripts folder.
const CATALOG: &str = include_str!("../../scripts/models.json");
/// The models folder under the home folder when nothing else names one: in
/// eremite's own folder.
const DEFAULT_MODELS_FOLDER: &str = ".eremite/models";
/// The argument before the models folder.
pub const MODELS_ARGUMENT: &str = "--models";
/// The keys of a model's entry in the models file that name a part's
/// folder or file.
pub const PATH_KEYS: [&str; 5] = ["model", "text_encoder", "dit", "vae", "audio_vae"];
/// The end of the name of a checkpoint's index, which names its shards.
const INDEX_SUFFIX: &str = ".safetensors.index.json";
/// The width of the room at a part's right: its download's button, or what
/// of it lies on disk, at most a figure and "on disk".
const ACTION_WIDTH: f32 = 110.0;
/// The height of a part's download button: room for small text.
const PART_BUTTON_HEIGHT: f32 = 24.0;
/// The height of a download's bar: a thin line under the part's name.
const PROGRESS_HEIGHT: f32 = 6.0;
/// The height of a family's row.
const FAMILY_ROW_HEIGHT: f32 = 42.0;
/// The room between a part's box and its text at the sides.
const PART_PAD: f32 = 12.0;
/// The room that a line of a part's text keeps above its capitals and below
/// its baseline, at the line heights below. The room above and below the
/// text is less than at the sides by it, so that the four margins look the
/// same.
const LINE_ROOM: f32 = 3.0;
/// The height of a part's first line, its name in 12-point text, with
/// little room around the letters.
const NAME_LINE_HEIGHT: f32 = 15.0;
/// The height of a part's second line, in 11.5-point text, with little room
/// around the letters.
const DETAIL_LINE_HEIGHT: f32 = 14.0;
/// The space between a part's two lines: less than its margins, so that the
/// lines read together.
const LINE_GAP: f32 = 3.0;
/// The height of a part's row: its name over its repositories and places,
/// and the room above and below them.
const PART_ROW_HEIGHT: f32 =
    2.0 * (PART_PAD - LINE_ROOM) + NAME_LINE_HEIGHT + LINE_GAP + DETAIL_LINE_HEIGHT;
/// The address of a repository's page on Hugging Face, before its name.
const HUB_PAGE: &str = "https://huggingface.co/";
/// The name of the site of the repositories, which the link of a part from
/// one repository gives.
const HUB_NAME: &str = "Hugging Face";
/// The size of the button that shows or hides a family's parts.
const TOGGLE_SIZE: f32 = 22.0;
/// The size of the chevron in that button.
const CHEVRON_SIZE: f32 = 10.0;
/// The width of the chevron's line.
const CHEVRON_STROKE: f32 = 1.5;
/// The chevron's three points, pointing right, in a box CHEVRON_SIZE wide: a
/// right angle whose tip is at the box's middle.
const CHEVRON_POINTS: [(f32, f32); 3] = [(3.5, 2.0), (6.5, 5.0), (3.5, 8.0)];
/// The width of a family's summary at its row's right.
const SUMMARY_WIDTH: f32 = 170.0;
/// The width of a part's sizes: room for its bytes on disk of its size,
/// and under them a download's speed and time left, such as "99.9 MB/s
/// · 23 h 59 min left".
const SIZE_WIDTH: f32 = 170.0;
/// The space at the left of a family's parts: under its name, past the
/// toggle.
const PARTS_INDENT: f32 = 42.0;
/// The room between a card's edges and what it holds at its right and at
/// its foot: the family's summary and the box of its parts, whose right
/// edges align, and the space under the box.
const CARD_INSET: f32 = 14.0;
/// The radius of the corners of a family's parts.
const PARTS_RADIUS: f32 = 10.0;
/// The width of the lines of a family's parts: their box's border, and the
/// line between two parts.
const PARTS_LINE: f32 = 1.0;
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
    /// The models that the server can serve from its parts.
    #[serde(default)]
    pub models: Vec<CatalogModel>,
}

/// A model that the server can serve from a family's parts: the entry that
/// serves it in the models file.
#[derive(Clone, Debug, Deserialize)]
pub struct CatalogModel {
    /// Its name.
    pub name: String,
    /// The ids of the parts that must lie on disk to serve it.
    pub needs: Vec<String>,
    /// IDs of optional parts available to this model's settings.
    #[serde(default)]
    pub options: Vec<String>,
    /// Its entry in the models file's list. A path, under one of
    /// PATH_KEYS, lies under the models folder; a * in it stands for any
    /// text.
    pub entry: Map<String, Value>,
}

/// A file of a part that can fill a setting of a model's entry.
#[derive(Clone, Debug, Deserialize)]
pub struct Fill {
    /// The setting's key in the entry.
    pub key: String,
    /// What its choice says.
    pub name: String,
    /// The file's path under the models folder; a * in it stands for any
    /// text.
    pub path: String,
}

/// What a part downloads from one repository on Hugging Face: the files
/// whose paths match its include patterns, or all of the repository's,
/// less those that match its exclude patterns, into the repository's
/// folder under the models folder. A * in a pattern stands for any text.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Fetch {
    /// The repository: its maker's name and its model's.
    pub repository: String,
    /// The paths in the repository of the files that it fetches; none
    /// fetches every file.
    #[serde(default)]
    pub include: Vec<String>,
    /// The paths in the repository of the files that it leaves out.
    #[serde(default)]
    pub exclude: Vec<String>,
}

/// A part of a family: a checkpoint or files that its models need.
#[derive(Clone, Debug, Deserialize)]
pub struct Part {
    /// The part's name in the catalog, unique in its family.
    pub id: String,
    /// What its row says.
    pub name: String,
    /// What it is for, or empty.
    #[serde(default)]
    pub note: String,
    /// The folder that the part fills, under the models folder, when it
    /// fills one: its bytes are all of the folder's.
    #[serde(default)]
    pub folder: Option<String>,
    /// The files that it holds, under the models folder; a * in a name
    /// stands for any text.
    pub files: Vec<String>,
    /// What it downloads; nothing for a part that is not downloaded.
    #[serde(default)]
    pub download: Vec<Fetch>,
    /// The settings of a model's entry that its files can fill.
    #[serde(default)]
    pub fills: Vec<Fill>,
    /// Its size: about the bytes that it downloads.
    pub bytes: u64,
}

/// The catalog of the models that the Library downloads.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Catalog {
    /// The families, in the order that they show.
    pub families: Vec<Family>,
}

/// Returns the catalog that the app holds, or why it cannot be read.
pub fn read_catalog() -> Result<Catalog, String> {
    serde_json::from_str(CATALOG).map_err(|error| format!("cannot read the catalog: {error}"))
}

/// Returns the repositories that `part` comes from, each once: the first
/// two folders of its files' paths, the maker's and the model's.
pub fn list_repositories(part: &Part) -> Vec<String> {
    let mut repositories: Vec<String> = Vec::new();
    for file in &part.files {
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

/// What of a part lies on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartState {
    /// Every file that the catalog names, and every shard that an index of
    /// them names.
    OnDisk,
    /// Some of its files, not all.
    Partial,
    /// None of its files.
    Missing,
}

/// A part's files on disk: what of them lies there, and their bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartDisk {
    /// What of the part lies on disk.
    pub state: PartState,
    /// The bytes of its files on disk.
    pub bytes: u64,
}

/// Returns whether `name` matches `pattern`, in which a * stands for any
/// text.
fn match_name(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, tail)) => {
            let Some(rest) = name.strip_prefix(head) else {
                return false;
            };
            // The * takes as little text as lets the rest match.
            (0..=rest.len())
                .filter(|&at| rest.is_char_boundary(at))
                .any(|at| match_name(tail, &rest[at..]))
        }
    }
}

/// Returns the files under `root` that `pattern` names: names split by /,
/// each of which may hold a *.
pub fn find_files(root: &Path, pattern: &str) -> Vec<PathBuf> {
    let mut found = vec![root.to_path_buf()];
    for name in pattern.split('/') {
        let mut next = Vec::new();
        for folder in &found {
            if !name.contains('*') {
                next.push(folder.join(name));
                continue;
            }
            let Ok(entries) = std::fs::read_dir(folder) else {
                continue;
            };
            let mut matched: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .filter(|entry| match_name(name, &entry.file_name().to_string_lossy()))
                .map(|entry| entry.path())
                .collect();
            matched.sort();
            next.extend(matched);
        }
        found = next;
    }
    found.retain(|path| path.is_file());
    found
}

/// Returns the bytes of the files under `folder`, those of its subfolders
/// too, but those of hidden folders, such as a download's cache.
fn measure_folder(folder: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| {
            let path = entry.path();
            let hidden = entry.file_name().to_string_lossy().starts_with('.');
            match entry.metadata() {
                Ok(metadata) if metadata.is_dir() && !hidden => measure_folder(&path),
                Ok(metadata) if metadata.is_file() => metadata.len(),
                _ => 0,
            }
        })
        .sum()
}

/// Returns whether every shard that the checkpoint's index at `index` names
/// lies beside it.
fn holds_every_shard(index: &Path) -> bool {
    let Some(folder) = index.parent() else {
        return false;
    };
    let Ok(text) = std::fs::read_to_string(index) else {
        return false;
    };
    let Ok(Value::Object(index)) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let Some(Value::Object(shards)) = index.get("weight_map") else {
        return false;
    };
    shards
        .values()
        .filter_map(Value::as_str)
        .all(|shard| folder.join(shard).is_file())
}

/// Returns what of `part` lies under `models`, the models folder: on disk
/// when every file that the catalog names is there, and every shard that an
/// index among them names.
pub fn read_part_disk(models: &Path, part: &Part) -> PartDisk {
    let mut every = true;
    let mut files = Vec::new();
    for pattern in &part.files {
        let found = find_files(models, pattern);
        let whole = found
            .iter()
            .all(|file| !file.to_string_lossy().ends_with(INDEX_SUFFIX) || holds_every_shard(file));
        every &= !found.is_empty() && whole;
        files.extend(found);
    }
    let bytes = match &part.folder {
        Some(folder) => measure_folder(&models.join(folder)),
        None => files
            .iter()
            .filter_map(|file| std::fs::metadata(file).ok())
            .map(|metadata| metadata.len())
            .sum(),
    };
    let state = match (every, files.is_empty() && bytes == 0) {
        (true, _) => PartState::OnDisk,
        (false, false) => PartState::Partial,
        (false, true) => PartState::Missing,
    };
    PartDisk { state, bytes }
}

/// Returns the folder that `arguments` name after --models.
pub fn find_models_argument(arguments: &[String]) -> Option<PathBuf> {
    let at = arguments
        .iter()
        .position(|argument| argument == MODELS_ARGUMENT)?;
    arguments.get(at + 1).map(PathBuf::from)
}

/// Returns `path` less the names at its end that `pattern` matches, when
/// they match: the folder under which `path` lies as `pattern` says.
fn strip_pattern(path: &Path, pattern: &str) -> Option<PathBuf> {
    let names: Vec<&str> = pattern.split('/').collect();
    let parts: Vec<_> = path.iter().collect();
    let kept = parts
        .len()
        .checked_sub(names.len())
        .filter(|&kept| kept > 0)?;
    let matches = names
        .iter()
        .zip(&parts[kept..])
        .all(|(name, part)| match_name(name, &part.to_string_lossy()));
    matches.then(|| parts[..kept].iter().collect())
}

/// Returns the folder under which an entry of `settings`' models list keeps
/// a part of `catalog`: the entry's path less the part's folder or file.
fn find_folder_of_entries(settings: &Map<String, Value>, catalog: &Catalog) -> Option<PathBuf> {
    let entries = settings.get("models")?.as_array()?;
    let paths = entries.iter().flat_map(|entry| {
        PATH_KEYS
            .iter()
            .filter_map(|key| entry.get(*key)?.as_str())
            .map(expand_home)
    });
    let patterns: Vec<&String> = catalog
        .families
        .iter()
        .flat_map(|family| &family.parts)
        .flat_map(|part| part.folder.iter().chain(&part.files))
        .collect();
    for path in paths {
        if let Some(folder) = patterns
            .iter()
            .find_map(|pattern| strip_pattern(&path, pattern))
        {
            return Some(folder);
        }
    }
    None
}

/// Returns the models folder: `named`, the folder that --models names; else
/// the folder under which an entry of `settings` keeps a part of `catalog`;
/// else eremite's own folder of models under the home folder.
pub fn find_models_folder(
    named: Option<PathBuf>,
    settings: Option<&Map<String, Value>>,
    catalog: &Catalog,
) -> Option<PathBuf> {
    named
        .or_else(|| settings.and_then(|settings| find_folder_of_entries(settings, catalog)))
        .or_else(|| {
            std::env::var_os("HOME").map(|home| Path::new(&home).join(DEFAULT_MODELS_FOLDER))
        })
}

/// Returns `path` as the Library shows it: with ~ for the home folder.
fn write_home_path(path: &Path) -> String {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    match home
        .as_deref()
        .and_then(|home| path.strip_prefix(home).ok())
    {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}

/// The Library tab's state: the catalog, which families show their parts,
/// the models folder, and what of each part lies in it.
pub struct LibraryView {
    /// The catalog, or why it cannot be read.
    catalog: Result<Catalog, String>,
    /// Whether each family, by its place in the catalog, shows its parts.
    expanded: Vec<bool>,
    /// The family whose card opened or closed last, by its place in the
    /// catalog: its chevron turns, and its parts grow or shrink. None once
    /// the tab hides, so that no card turns again when it shows.
    turned: Option<usize>,
    /// The folder under which the parts' files lie, if one is known.
    folder: Option<PathBuf>,
    /// What of each part lies on disk, by its family and its place.
    disk: Vec<Vec<PartDisk>>,
    /// The parts' downloads that run or failed, by the part's family and
    /// place, each with the number that its news carries.
    downloads: HashMap<(usize, usize), (u64, PartDownload)>,
    /// The number of the next download, which tells its news from that of
    /// an earlier download of the same part.
    next_download: u64,
}

impl LibraryView {
    /// Returns the tab's state with the app's catalog, the first family's
    /// parts shown. The models folder is `named`, which --models names, else
    /// the one that the settings file at `settings` keeps parts under, else
    /// eremite's own.
    pub fn new(named: Option<PathBuf>, settings: Option<&Path>) -> LibraryView {
        let catalog = read_catalog();
        let count = catalog.as_ref().map_or(0, |catalog| catalog.families.len());
        let expanded = (0..count).map(|index| index == 0).collect();
        let entries = settings.and_then(|path| read_settings_file(path).ok());
        let folder = match &catalog {
            Ok(catalog) => find_models_folder(named, entries.as_ref(), catalog),
            Err(_) => named,
        };
        let mut library = LibraryView {
            catalog,
            expanded,
            turned: None,
            folder,
            disk: Vec::new(),
            downloads: HashMap::new(),
            next_download: 0,
        };
        library.read_disk();
        library
    }

    /// Returns the models folder, if one is known.
    pub fn folder(&self) -> Option<&Path> {
        self.folder.as_deref()
    }

    /// Settles the cards: none turns, so that the card that opened or closed
    /// last does not turn again when the tab shows again.
    pub fn settle_cards(&mut self) {
        self.turned = None;
    }

    /// Reads again what of each part lies in the models folder.
    pub fn read_disk(&mut self) {
        self.disk = match (&self.catalog, &self.folder) {
            (Ok(catalog), Some(folder)) => catalog
                .families
                .iter()
                .map(|family| {
                    family
                        .parts
                        .iter()
                        .map(|part| read_part_disk(folder, part))
                        .collect()
                })
                .collect(),
            _ => Vec::new(),
        };
    }

    /// Starts downloading the part at `key`, its family's place and its own,
    /// into the models folder; its news goes to `news`. Returns the number
    /// that its news carries, or None when the part or the folder is unknown.
    fn start_download(
        &mut self,
        key: (usize, usize),
        news: UnboundedSender<Option<DownloadNews>>,
    ) -> Option<u64> {
        let (Ok(catalog), Some(folder)) = (&self.catalog, &self.folder) else {
            return None;
        };
        let family = catalog.families.get(key.0)?;
        let part = family.parts.get(key.1)?;
        let download = PartDownload::start((&family.name, &part.id), folder, news);
        let id = self.next_download;
        self.next_download += 1;
        self.downloads.insert(key, (id, download));
        Some(id)
    }

    /// Stops the download of the part at `key`.
    fn stop_download(&mut self, key: (usize, usize)) {
        if let Some((_, download)) = self.downloads.get_mut(&key) {
            download.stop();
        }
    }

    /// Takes `news` from the download numbered `id` of the part at `key`;
    /// news of an earlier download of the part counts for nothing. A
    /// download that is over goes. Once a download ends, as it finishes,
    /// fails or stops, what lies on disk is read again.
    fn take_download_news(&mut self, (key, id): ((usize, usize), u64), news: Option<DownloadNews>) {
        let Some((current, download)) = self.downloads.get_mut(&key) else {
            return;
        };
        if *current != id {
            return;
        }
        let ends = matches!(
            news,
            None | Some(DownloadNews::Finished { .. } | DownloadNews::Failed { .. })
        );
        if download.take_news(news) {
            self.downloads.remove(&key);
        }
        if ends {
            self.read_disk();
        }
    }

    /// Returns what the download of the part at `part` of the family at
    /// `family` does, while one runs or after it failed.
    fn find_download(&self, family: usize, part: usize) -> Option<&DownloadState> {
        self.downloads
            .get(&(family, part))
            .map(|(_, download)| &download.state)
    }

    /// Returns what of the part at `part` of the family at `family` lies on
    /// disk, as last read.
    fn find_disk(&self, family: usize, part: usize) -> PartDisk {
        self.disk
            .get(family)
            .and_then(|parts| parts.get(part))
            .copied()
            .unwrap_or(PartDisk {
                state: PartState::Missing,
                bytes: 0,
            })
    }
}

/// Returns the height of the box of a family's `count` parts: their rows, and
/// the lines between and around them.
fn find_parts_height(count: usize) -> f32 {
    count as f32 * PART_ROW_HEIGHT + (count + 1) as f32 * PARTS_LINE
}

/// Returns the chevron's three points in its box, turned clockwise by `turn`
/// of a quarter turn: at 0 it points right, at 1 down.
fn list_chevron_points(turn: f32) -> [(f32, f32); 3] {
    let (sin, cos) = (turn * std::f32::consts::FRAC_PI_2).sin_cos();
    let middle = CHEVRON_SIZE / 2.0;
    CHEVRON_POINTS.map(|(left, top)| {
        let (right_of, below) = (left - middle, top - middle);
        (
            middle + right_of * cos - below * sin,
            middle + right_of * sin + below * cos,
        )
    })
}

/// Returns a card's chevron, turned by `turn` of a quarter turn: at 0 it
/// points right, at 1 down.
fn render_chevron(turn: f32) -> Canvas<()> {
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            paint_chevron(bounds, turn, rgb(theme::INK_SECONDARY).into(), window);
        },
    )
    .size(px(CHEVRON_SIZE))
}

/// Paints a chevron in `bounds`, in `color`, turned by `turn` of a quarter
/// turn: at 0 it points right, at 1 down.
fn paint_chevron(bounds: Bounds<Pixels>, turn: f32, color: Hsla, window: &mut Window) {
    let points = list_chevron_points(turn);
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

/// Paints a check mark in `bounds`, in `color`.
fn paint_check(bounds: Bounds<Pixels>, color: Hsla, window: &mut Window) {
    // The check's three points in a box CHEVRON_SIZE wide.
    let points: [(f32, f32); 3] = [(1.5, 5.2), (3.8, 7.5), (8.5, 2.5)];
    let mut path = PathBuilder::stroke(px(CHEVRON_STROKE));
    let points: Vec<_> = points
        .iter()
        .map(|&(left, top)| bounds.origin + point(px(left), px(top)))
        .collect();
    path.add_polygon(&points, false);
    if let Ok(path) = path.build() {
        window.paint_path(path, color);
    }
}

/// Returns what of a part lies on disk, as `disk` says: a check and "on
/// disk", the bytes that lie there of a part that is not whole, or "not on
/// disk".
fn render_part_state(disk: PartDisk) -> impl IntoElement {
    let state = div()
        .flex_none()
        .flex()
        .items_center()
        .justify_end()
        .gap_1p5()
        .text_size(theme::SMALL_TEXT_SIZE);
    match disk.state {
        PartState::OnDisk => state
            .text_color(rgb(theme::INK_SECONDARY))
            .child(
                canvas(
                    |_, _, _| (),
                    |bounds, (), window, _| {
                        paint_check(bounds, rgb(theme::GENERATING_INK).into(), window);
                    },
                )
                .size(px(CHEVRON_SIZE)),
            )
            .child("on disk"),
        PartState::Partial => state
            .text_color(rgb(theme::WAITING_INK))
            .child(format!("{} on disk", format_disk_bytes(disk.bytes))),
        PartState::Missing => state
            .text_color(rgb(theme::INK_TERTIARY))
            .child("not on disk"),
    }
}

/// Returns the folders, from the start of their names, that all of
/// `repositories` share: the whole name of one repository, the maker's
/// folder of several of one maker, or none.
fn find_shared_folders(repositories: &[String]) -> Vec<&str> {
    let Some((first, rest)) = repositories.split_first() else {
        return Vec::new();
    };
    let mut shared: Vec<&str> = first.split('/').collect();
    for repository in rest {
        let same = shared
            .iter()
            .zip(repository.split('/'))
            .take_while(|(folder, other)| *folder == other)
            .count();
        shared.truncate(same);
    }
    shared
}

/// Returns the place of `part` under `models`, the models folder: its own
/// folder, when it fills one; else the folder that holds the folders of all
/// the repositories that it comes from.
fn find_part_place(part: &Part, models: &Path) -> PathBuf {
    let mut place = models.to_path_buf();
    match &part.folder {
        Some(folder) => place.push(folder),
        None => place.extend(find_shared_folders(&list_repositories(part))),
    }
    place
}

/// Returns the row of `part`, the part at `place` of the family at `index`:
/// its name and what it is for, over one line: its place under `models`,
/// the models folder, and a link to each repository that it comes from;
/// or, while `download` runs or after it failed, what it does. At its
/// right, its sizes, as its `disk` and its download say, then `action`.
fn render_part(
    (index, place, part): (usize, usize, &Part),
    (disk, download): (PartDisk, Option<&DownloadState>),
    models: Option<&Path>,
    action: AnyElement,
) -> impl IntoElement {
    let repositories = list_repositories(part);
    let shared = find_shared_folders(&repositories).join("/");
    // The link of one repository names the site; the links of several each
    // name their repository, past the folders that they share. A link's
    // tooltip gives its repository's whole name.
    let links = repositories.iter().enumerate().map(|(source, repository)| {
        let page = format!("{HUB_PAGE}{repository}");
        let name = if repositories.len() == 1 {
            HUB_NAME
        } else {
            let rest = repository
                .strip_prefix(shared.as_str())
                .unwrap_or(repository);
            rest.trim_start_matches('/')
        };
        div()
            .id(ElementId::Name(
                format!("library-link-{index}-{place}-{source}").into(),
            ))
            .debug_selector(|| format!("library-link-{index}-{place}-{source}"))
            .flex_none()
            .text_color(rgb(theme::ACCENT))
            .cursor_pointer()
            .hover(|link| link.underline())
            .on_hover(show_on_hover(repository.clone()))
            .child(format!("{name} ↗"))
            .on_click(move |_: &ClickEvent, _, cx| cx.open_url(&page))
            .into_any_element()
    });
    let place_line = models.map(|models| {
        let folder = write_home_path(&find_part_place(part, models));
        div()
            .debug_selector(|| format!("library-place-{index}-{place}"))
            .min_w_0()
            .truncate()
            .child(SharedString::from(folder))
            .into_any_element()
    });
    // A dot stands between two pieces of the line.
    let mut line: Vec<AnyElement> = Vec::new();
    for piece in place_line.into_iter().chain(links) {
        if !line.is_empty() {
            line.push(div().flex_none().child("·").into_any_element());
        }
        line.push(piece);
    }
    let line = match download {
        Some(state) => vec![render_download_line((index, place), state)],
        None => line,
    };
    div()
        .h(px(PART_ROW_HEIGHT))
        .px(px(PART_PAD))
        .flex()
        .items_center()
        .gap_2p5()
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .flex()
                .flex_col()
                .gap(px(LINE_GAP))
                .child(
                    div()
                        .h(px(NAME_LINE_HEIGHT))
                        .line_height(px(NAME_LINE_HEIGHT))
                        .min_w_0()
                        .flex()
                        .items_baseline()
                        .gap_2()
                        .child(
                            div()
                                .flex_none()
                                .child(SharedString::from(part.name.clone())),
                        )
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme::SMALL_TEXT_SIZE)
                                .text_color(rgb(theme::INK_TERTIARY))
                                .child(SharedString::from(part.note.clone())),
                        ),
                )
                .child(
                    div()
                        .h(px(DETAIL_LINE_HEIGHT))
                        .line_height(px(DETAIL_LINE_HEIGHT))
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap_1p5()
                        .text_size(theme::SMALL_TEXT_SIZE)
                        .text_color(rgb(theme::INK_TERTIARY))
                        .children(line),
                ),
        )
        .child(render_part_sizes((index, place, part), (disk, download)))
        .child(
            div()
                .flex_none()
                .w(px(ACTION_WIDTH))
                .flex()
                .justify_end()
                .child(action),
        )
}

/// Returns the sizes of `part`, the part at `place` of the family at
/// `index`, in two lines beside its own. While `download` fetches: the
/// bytes on disk of all the part's bytes, over the speed so far and the
/// time left. Else: for a part partly on disk, as its `disk` says, the
/// bytes on disk of its size; for another, its size. The figures are all
/// as wide, so that the sizes keep their width as they change.
fn render_part_sizes(
    (index, place, part): (usize, usize, &Part),
    (disk, download): (PartDisk, Option<&DownloadState>),
) -> impl IntoElement {
    let (held, pace) = match download {
        Some(DownloadState::Fetching {
            total,
            bytes,
            done,
            since,
        }) => (
            describe_held(total.saturating_sub(*bytes) + done, *total),
            describe_pace(*bytes, *done, since.elapsed()),
        ),
        _ if disk.state == PartState::Partial => (describe_held(disk.bytes, part.bytes), None),
        _ => (format_disk_bytes(part.bytes), None),
    };
    let mut sizes = div()
        .debug_selector(|| format!("library-size-{index}-{place}"))
        .flex_none()
        .w(px(SIZE_WIDTH))
        .flex()
        .flex_col()
        .items_end()
        .gap(px(LINE_GAP))
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(theme::INK_SECONDARY))
        .child(
            div()
                .h(px(NAME_LINE_HEIGHT))
                .line_height(px(NAME_LINE_HEIGHT))
                .child(held),
        )
        .child(
            div()
                .h(px(DETAIL_LINE_HEIGHT))
                .line_height(px(DETAIL_LINE_HEIGHT))
                .children(pace),
        );
    sizes
        .text_style()
        .get_or_insert_with(Default::default)
        .font_features = Some(tabular_figures());
    sizes
}

/// Paints a download's bar in `bounds`: its track, a capsule, then the same
/// capsule in the accent, cut off at `share` of its width, so that the fill
/// keeps the track's round left end however little it is.
fn paint_progress(bounds: Bounds<Pixels>, share: f32, window: &mut Window) {
    let radius = bounds.size.height / 2.0;
    window.paint_quad(fill(bounds, rgba(theme::TRACK)).corner_radii(radius));
    let filled = Bounds::new(
        bounds.origin,
        size(bounds.size.width * share, bounds.size.height),
    );
    window.with_content_mask(Some(ContentMask { bounds: filled }), |window| {
        window.paint_quad(fill(bounds, rgb(theme::ACCENT)).corner_radii(radius));
    });
}

/// Returns the line of the download of the part at `key` in place of its
/// place and links: what it does, as `state` says. A fetch shows a bar of
/// the bytes fetched, with the speed so far and the time left; a failure
/// shows why, whole in its tooltip.
fn render_download_line(key: (usize, usize), state: &DownloadState) -> AnyElement {
    match state {
        DownloadState::Checking => div()
            .truncate()
            .child("Checking the files on disk")
            .into_any_element(),
        DownloadState::Fetching {
            total, bytes, done, ..
        } => {
            // The bar shows the part's bytes on disk, those of an earlier
            // download among them.
            let held = total.saturating_sub(*bytes) + done;
            let share = match total {
                0 => 1.0,
                total => (held as f32 / *total as f32).min(1.0),
            };
            let (index, place) = key;
            // The bar takes the whole line: the figures stand in the sizes.
            div()
                .debug_selector(|| format!("library-bar-{index}-{place}"))
                .flex_1()
                .min_w_0()
                .h(px(PROGRESS_HEIGHT))
                .child(
                    canvas(
                        |_, _, _| (),
                        move |bounds, (), window, _| paint_progress(bounds, share, window),
                    )
                    .size_full(),
                )
                .into_any_element()
        }
        DownloadState::Failed(why) => {
            let (index, place) = key;
            div()
                .id(ElementId::Name(
                    format!("library-failed-{index}-{place}").into(),
                ))
                .min_w_0()
                .truncate()
                .text_color(rgb(theme::DANGER))
                .on_hover(show_on_hover(why.clone()))
                .child(SharedString::from(why.clone()))
                .into_any_element()
        }
    }
}

/// Returns a part's button named `id` with `label`: the accent on its tint
/// when `primary`, as a download's, else gray, as a stop's.
fn render_part_button(id: ElementId, label: &'static str, primary: bool) -> Stateful<Div> {
    let (ground, ink) = if primary {
        (rgba(theme::ACCENT_TINT), rgb(theme::ACCENT))
    } else {
        (rgba(theme::TRACK), rgb(theme::INK_SECONDARY))
    };
    div()
        .id(id)
        .flex_none()
        .h(px(PART_BUTTON_HEIGHT))
        .px_3()
        .flex()
        .items_center()
        .rounded_full()
        .bg(ground)
        .text_color(ink)
        .text_size(theme::SMALL_TEXT_SIZE)
        .font_weight(FontWeight::MEDIUM)
        .cursor_pointer()
        .child(label)
}

/// Returns what stands at the right of the part at `key`, as its `disk`
/// and its `download` say: Stop while its download runs; Try again after
/// it failed; Download, or Resume for a part partly on disk, when
/// `folder_known`, a models folder is known; else what of it lies on disk.
/// Its clicks change the tab's state through `library_of`.
fn render_part_action<V: 'static>(
    key: (usize, usize),
    (disk, download): (PartDisk, Option<&DownloadState>),
    (folder_known, library_of): (bool, fn(&mut V) -> &mut LibraryView),
    cx: &mut Context<V>,
) -> AnyElement {
    let (index, place) = key;
    let named = |name: &str| ElementId::Name(format!("library-{name}-{index}-{place}").into());
    let start = move |view: &mut V, _: &ClickEvent, _: &mut Window, cx: &mut Context<V>| {
        start_part_download(view, key, library_of, cx);
    };
    match download {
        Some(DownloadState::Checking | DownloadState::Fetching { .. }) => {
            render_part_button(named("stop"), "Stop", false)
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                    library_of(view).stop_download(key);
                    cx.notify();
                }))
                .into_any_element()
        }
        Some(DownloadState::Failed(_)) => render_part_button(named("again"), "Try again", true)
            .on_click(cx.listener(start))
            .into_any_element(),
        None if folder_known && disk.state == PartState::Missing => {
            render_part_button(named("download"), "Download", true)
                .on_click(cx.listener(start))
                .into_any_element()
        }
        None if folder_known && disk.state == PartState::Partial => {
            render_part_button(named("download"), "Resume", true)
                .on_click(cx.listener(start))
                .into_any_element()
        }
        None => render_part_state(disk).into_any_element(),
    }
}

/// Starts downloading the part at `key`, and follows its news: each batch
/// of news that has come changes the tab's state, through `library_of`, and
/// draws the window again.
fn start_part_download<V: 'static>(
    view: &mut V,
    key: (usize, usize),
    library_of: fn(&mut V) -> &mut LibraryView,
    cx: &mut Context<V>,
) {
    let (news, mut coming) = futures::channel::mpsc::unbounded();
    let Some(id) = library_of(view).start_download(key, news) else {
        return;
    };
    cx.notify();
    cx.spawn(async move |view, cx| {
        while let Some(first) = coming.next().await {
            let mut batch = vec![first];
            while let Ok(more) = coming.try_recv() {
                batch.push(more);
            }
            let taken = view.update(cx, |view, cx| {
                let library = library_of(view);
                for news in batch {
                    library.take_download_news((key, id), news);
                }
                cx.notify();
            });
            if taken.is_err() {
                return;
            }
        }
    })
    .detach();
}

/// Returns the card of `family`, the family at `index`: its toggle, its name
/// and what its models do, and its bytes on disk; with its parts under them
/// when `expanded`. A click on the toggle shows or hides
/// the parts, through `library_of`, the tab's state in `V`. The card that
/// opened or closed last turns its chevron and grows or shrinks over
/// FADE_IN.
fn render_family<V: 'static>(
    (index, family): (usize, &Family),
    (library, expanded): (&LibraryView, bool),
    library_of: fn(&mut V) -> &mut LibraryView,
    cx: &mut Context<V>,
) -> AnyElement {
    let turning = library.turned == Some(index);
    // The chevron's turn when the card is still: 1 points down, open.
    let still = if expanded { 1.0 } else { 0.0 };
    let chevron = div().flex_none().size(px(CHEVRON_SIZE));
    let chevron = if turning {
        chevron
            .with_animation(
                ElementId::Name(format!("library-chevron-{index}-{expanded}").into()),
                Animation::new(theme::FADE_IN).with_easing(ease_out_quint()),
                move |frame, share| {
                    let turn = (1.0 - still) + (2.0 * still - 1.0) * share;
                    frame.child(render_chevron(turn))
                },
            )
            .into_any_element()
    } else {
        chevron.child(render_chevron(still)).into_any_element()
    };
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
                library.turned = Some(index);
            }
            cx.notify();
        }));
    let bytes: u64 = (0..family.parts.len())
        .map(|part| library.find_disk(index, part).bytes)
        .sum();
    let summary = match bytes {
        0 => "not on disk".to_string(),
        bytes => format!("{} on disk", format_disk_bytes(bytes)),
    };
    let row = div()
        .h(px(FAMILY_ROW_HEIGHT))
        .pl_2p5()
        .pr(px(CARD_INSET))
        .flex()
        .items_center()
        .gap_2p5()
        .child(toggle)
        .child(
            div().flex_1().min_w_0().flex().flex_col().gap_0p5().child(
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
                .child(summary),
        );
    // A closing card keeps its parts while they shrink.
    let parts = (expanded || turning).then(|| {
        let last = family.parts.len().saturating_sub(1);
        let rows = family.parts.iter().enumerate().map(|(place, part)| {
            div()
                .when(place < last, |row| {
                    row.border_b(px(PARTS_LINE))
                        .border_color(rgba(theme::HAIRLINE))
                })
                .child(render_part(
                    (index, place, part),
                    (
                        library.find_disk(index, place),
                        library.find_download(index, place),
                    ),
                    library.folder.as_deref(),
                    render_part_action(
                        (index, place),
                        (
                            library.find_disk(index, place),
                            library.find_download(index, place),
                        ),
                        (library.folder.is_some(), library_of),
                        cx,
                    ),
                ))
        });
        let parts = div().pb(px(CARD_INSET)).child(
            div()
                .ml(px(PARTS_INDENT))
                .mr(px(CARD_INSET))
                .border(px(PARTS_LINE))
                .border_color(transparent_black())
                .flex()
                .flex_col()
                .child(render_smooth_ground(SmoothLook {
                    radius: px(PARTS_RADIUS),
                    fill: Some(rgb(theme::GROUND)),
                    border: Some((px(PARTS_LINE), rgba(theme::HAIRLINE))),
                }))
                .children(rows),
        );
        if !turning {
            return parts.into_any_element();
        }
        // The parts grow from nothing as the card opens, and shrink to
        // nothing as it closes, fading as they go; open, they take their
        // own height again.
        let height = find_parts_height(family.parts.len()) + CARD_INSET;
        div()
            .overflow_hidden()
            .child(parts)
            .with_animation(
                ElementId::Name(format!("library-parts-{index}-{expanded}").into()),
                Animation::new(theme::FADE_IN).with_easing(ease_out_quint()),
                move |frame, share| {
                    let shown = if expanded { share } else { 1.0 - share };
                    if shown >= 1.0 {
                        frame
                    } else {
                        frame.h(px(height * shown)).opacity(shown)
                    }
                },
            )
            .into_any_element()
    });
    div()
        .flex_none()
        .flex()
        .flex_col()
        .child(render_smooth_ground(SmoothLook {
            radius: theme::TILE_RADIUS,
            fill: Some(rgb(theme::PANEL)),
            border: None,
        }))
        .child(row)
        .children(parts)
        .into_any_element()
}

/// Returns the line over the cards: the models folder, and the bytes of the
/// parts that lie in it.
fn render_folder_line(library: &LibraryView) -> impl IntoElement {
    let folder = library
        .folder
        .as_deref()
        .map_or_else(|| "none: HOME is not set".to_string(), write_home_path);
    let bytes: u64 = library.disk.iter().flatten().map(|disk| disk.bytes).sum();
    div()
        .flex_none()
        .flex()
        .items_center()
        .gap_2p5()
        .child(section_label("Models folder"))
        .child(
            div()
                .font_family(theme::CODE_FONT)
                .text_size(theme::SMALL_TEXT_SIZE)
                .child(SharedString::from(folder)),
        )
        .child(
            div()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_SECONDARY))
                .child(format!("{} in models", format_disk_bytes(bytes))),
        )
}

/// Returns the Library tab: the models folder, and a card for each family of
/// the catalog; or why the catalog cannot be read. Clicks change `library`,
/// the tab's state, through `library_of`.
pub fn render_library<V: 'static>(
    library: &LibraryView,
    library_of: fn(&mut V) -> &mut LibraryView,
    cx: &mut Context<V>,
) -> AnyElement {
    let catalog = match &library.catalog {
        Ok(catalog) => catalog,
        Err(trouble) => return render_message(trouble.clone()),
    };
    let scroll = keep_scroll_handle("library", cx);
    let cards: Vec<AnyElement> = catalog
        .families
        .iter()
        .enumerate()
        .map(|(index, family)| {
            let expanded = library.expanded.get(index).copied().unwrap_or(false);
            render_family((index, family), (library, expanded), library_of, cx)
        })
        .collect();
    // The same margins as the other views.
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(render_folder_line(library))
        .child(
            div()
                .id("library")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .track_scroll(&scroll)
                .mr(-theme::MARGIN)
                .pr(theme::MARGIN)
                .flex()
                .flex_col()
                .gap_1p5()
                .children(cards)
                .child(render_scroll_bar("library", &scroll, theme::MARGIN)),
        )
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Render, TestAppContext};

    /// The width of the tests' part row: room for its size, its state and
    /// its two short links, but not for its long place.
    const ROW_WIDTH: f32 = 520.0;

    /// A window with the row of one part, ROW_WIDTH wide.
    struct OnePart {
        /// The part.
        part: Part,
        /// The models folder.
        models: PathBuf,
    }

    impl Render for OnePart {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let disk = PartDisk {
                state: PartState::OnDisk,
                bytes: self.part.bytes,
            };
            let action = render_part_state(disk).into_any_element();
            let row = render_part((0, 0, &self.part), (disk, None), Some(&self.models), action);
            div().size_full().child(div().w(px(ROW_WIDTH)).child(row))
        }
    }

    /// A part's line keeps its links whole and apart, and ends before the
    /// part's size: a place too long for the line shortens, rather than
    /// running into the links.
    #[gpui::test]
    fn a_part_line_shortens_its_place_before_its_links(cx: &mut TestAppContext) {
        let part = Part {
            id: "part".into(),
            name: "Part".into(),
            note: "what it is for".into(),
            folder: None,
            files: vec!["maker/one/a.json".into(), "maker/two/b.json".into()],
            download: Vec::new(),
            fills: Vec::new(),
            bytes: 1,
        };
        let models = PathBuf::from("/a/models/folder/whose/name/runs/on/and/on");
        let (_, cx) = cx.add_window_view(|_, _| OnePart { part, models });
        let found = |cx: &mut gpui::VisualTestContext, name: &'static str| {
            cx.debug_bounds(name)
                .unwrap_or_else(|| panic!("the row showed no {name}"))
        };
        let place = found(cx, "library-place-0-0");
        let first = found(cx, "library-link-0-0-0");
        let second = found(cx, "library-link-0-0-1");
        let size = found(cx, "library-size-0-0");
        assert!(
            place.right() <= first.left(),
            "the place runs into the first link"
        );
        assert!(
            first.right() <= second.left(),
            "the links run into each other"
        );
        assert!(second.right() <= size.left(), "the links run into the size");
    }

    /// The width of the tests' download lines.
    const LINE_WIDTH: f32 = 400.0;

    /// A window with two download lines, whose texts differ in length.
    struct TwoDownloads;

    impl Render for TwoDownloads {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let since = std::time::Instant::now();
            let fetching = |done| DownloadState::Fetching {
                total: 4_000_000_000,
                bytes: 4_000_000_000,
                done,
                since,
            };
            let line = |key, state: &DownloadState| {
                div()
                    .w(px(LINE_WIDTH))
                    .flex()
                    .child(render_download_line(key, state))
            };
            div()
                .size_full()
                .flex()
                .flex_col()
                .child(line((0, 0), &fetching(0)))
                .child(line((0, 1), &fetching(1_000_000_000)))
        }
    }

    /// A download's bar keeps its width as the text beside it grows or
    /// shrinks: the bytes, the speed and the time left move nothing.
    #[gpui::test]
    fn a_download_bar_keeps_its_width_as_its_text_changes(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| TwoDownloads);
        let first = cx
            .debug_bounds("library-bar-0-0")
            .expect("the first line showed no bar");
        let second = cx
            .debug_bounds("library-bar-0-1")
            .expect("the second line showed no bar");
        assert_eq!(first.size.width, second.size.width);
    }

    /// The tab takes a download's news only from the part's download that
    /// runs now, not from an earlier one of the same part; a finished
    /// download goes.
    #[test]
    fn a_part_takes_news_only_from_its_current_download() {
        let mut library = LibraryView::new(Some(PathBuf::from("/no-models-here")), None);
        let checking = PartDownload::with_state(DownloadState::Checking);
        library.downloads.insert((0, 0), (1, checking));
        let started = || {
            Some(DownloadNews::Started {
                total: 8,
                bytes: 8,
                files: 1,
            })
        };
        library.take_download_news(((0, 0), 0), started());
        assert_eq!(library.find_download(0, 0), Some(&DownloadState::Checking));
        library.take_download_news(((0, 0), 1), started());
        assert!(matches!(
            library.find_download(0, 0),
            Some(DownloadState::Fetching { bytes: 8, .. })
        ));
        let finished = Some(DownloadNews::Finished { differ: Vec::new() });
        library.take_download_news(((0, 0), 1), finished);
        assert_eq!(library.find_download(0, 0), None);
    }

    /// A part that fills a folder lies in that folder; a part of loose files
    /// lies in its repository's folder, or under the folder that holds all
    /// its repositories' folders.
    #[test]
    fn a_part_lies_in_its_folder_or_over_its_repositories() {
        let part = |folder: Option<&str>, files: &[&str]| Part {
            id: "part".into(),
            name: "Part".into(),
            note: String::new(),
            folder: folder.map(String::from),
            files: files.iter().map(|file| file.to_string()).collect(),
            download: Vec::new(),
            fills: Vec::new(),
            bytes: 1,
        };
        let models = Path::new("/m");
        let shards = part(
            Some("maker/set/weights"),
            &["maker/set/weights/a-1.safetensors"],
        );
        let one = part(None, &["maker/one/x/a.json"]);
        let loose = part(None, &["maker/one/x/a.json", "maker/two/b.json"]);
        let makers = part(None, &["first/one/a.json", "second/two/b.json"]);
        assert_eq!(
            find_part_place(&shards, models),
            models.join("maker/set/weights")
        );
        assert_eq!(find_part_place(&one, models), models.join("maker/one"));
        assert_eq!(find_part_place(&loose, models), models.join("maker"));
        assert_eq!(find_part_place(&makers, models), models);
    }

    /// The chevron points right with no turn, and down after a quarter turn:
    /// its three points turned about its box's middle.
    #[test]
    fn the_chevron_turns_from_right_to_down() {
        /// How far a turned point may lie from where it should, for the
        /// rounding of the sine and cosine.
        const SLACK: f32 = 1e-5;
        /// The chevron's three points when it points down.
        const DOWN: [(f32, f32); 3] = [(8.0, 3.5), (5.0, 6.5), (2.0, 3.5)];
        let near = |found: [(f32, f32); 3], wanted: [(f32, f32); 3]| {
            found.iter().zip(&wanted).all(|(found, wanted)| {
                (found.0 - wanted.0).abs() < SLACK && (found.1 - wanted.1).abs() < SLACK
            })
        };
        assert!(near(list_chevron_points(0.0), CHEVRON_POINTS));
        assert!(near(list_chevron_points(1.0), DOWN));
    }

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
                assert!(!list_repositories(part).is_empty(), "{}", part.name);
            }
        }
    }

    /// Each part downloads from the repositories of the files that the
    /// Library checks for it, and fetches each of those files: no exclude
    /// pattern leaves one out, and an include pattern, if any, takes it.
    #[test]
    fn a_part_downloads_the_files_that_the_library_checks() {
        let catalog = read_catalog().unwrap();
        for part in catalog.families.iter().flat_map(|family| &family.parts) {
            let mut fetched: Vec<String> = part
                .download
                .iter()
                .map(|fetch| fetch.repository.clone())
                .collect();
            fetched.sort();
            let mut checked = list_repositories(part);
            checked.sort();
            assert_eq!(fetched, checked, "{}", part.name);
            for file in &part.files {
                let fetch = part.download.iter().find(|fetch| {
                    file.strip_prefix(&fetch.repository)
                        .and_then(|rest| rest.strip_prefix('/'))
                        .is_some_and(|path| {
                            let taken = fetch.include.is_empty()
                                || fetch
                                    .include
                                    .iter()
                                    .any(|pattern| match_name(pattern, path));
                            taken && !fetch.exclude.iter().any(|pattern| pattern == path)
                        })
                });
                assert!(fetch.is_some(), "{}: nothing fetches {file}", part.name);
            }
        }
    }

    /// Each model of the catalog has a name, names parts of its own family,
    /// and has an entry with its checkpoint's folder.
    #[test]
    fn a_models_parts_are_those_of_its_family() {
        let catalog = read_catalog().unwrap();
        for family in &catalog.families {
            let ids: Vec<&str> = family.parts.iter().map(|part| part.id.as_str()).collect();
            for model in &family.models {
                assert!(
                    !model.name.is_empty(),
                    "{}: a model without a name",
                    family.name
                );
                for need in &model.needs {
                    assert!(
                        ids.contains(&need.as_str()),
                        "{}: needs {need}",
                        family.name
                    );
                }
                assert!(
                    model.entry.get("model").and_then(Value::as_str).is_some(),
                    "{}: an entry without its model",
                    family.name
                );
            }
            for (index, part) in family.parts.iter().enumerate() {
                let again = family.parts[index + 1..]
                    .iter()
                    .any(|other| other.id == part.id);
                assert!(!again, "{}: {} twice", family.name, part.id);
            }
        }
    }

    #[test]
    fn a_pattern_matches_names_and_ends_of_paths() {
        assert!(match_name(
            "*-00001-of-*.safetensors",
            "set-00001-of-00006.safetensors"
        ));
        assert!(!match_name(
            "*-00001-of-*.safetensors",
            "set-00002-of-00006.safetensors"
        ));
        assert!(match_name("config.json", "config.json"));
        assert!(!match_name("config.json", "config.jsonl"));
        let path = Path::new("/disk/models/maker/set/q/set-00001-of-00006.safetensors");
        assert_eq!(
            strip_pattern(path, "maker/set/q/*-00001-of-*.safetensors"),
            Some(PathBuf::from("/disk/models"))
        );
        assert_eq!(strip_pattern(path, "maker/other/q/*.safetensors"), None);
        // the models folder comes from an entry that keeps a part under it
        let catalog = read_catalog().unwrap();
        let part = &catalog.families[0].parts[0];
        let entry = format!("/disk/models/{}", part.folder.as_ref().unwrap());
        let settings = serde_json::json!({"models": [{"model": "/elsewhere/x"}, {"model": entry}]});
        assert_eq!(
            find_models_folder(None, settings.as_object(), &catalog),
            Some(PathBuf::from("/disk/models"))
        );
        let named = Some(PathBuf::from("/named"));
        assert_eq!(
            find_models_folder(named.clone(), settings.as_object(), &catalog),
            named
        );
        let arguments = ["eremite-app".to_string(), "--models".into(), "/m".into()];
        assert_eq!(find_models_argument(&arguments), Some(PathBuf::from("/m")));
    }

    /// A part lies on disk once its files are there and its index's shards
    /// too; a part with some of them lies there in part.
    #[test]
    fn a_part_lies_on_disk_with_its_files_and_shards() {
        let folder =
            std::env::temp_dir().join(format!("eremite-library-test-{}", std::process::id()));
        let checkpoint = folder.join("maker/model");
        std::fs::create_dir_all(&checkpoint).unwrap();
        let part = Part {
            id: "checkpoint".into(),
            name: "Checkpoint".into(),
            note: String::new(),
            folder: Some("maker/model".into()),
            files: vec![
                "maker/model/config.json".into(),
                "maker/model/model.safetensors.index.json".into(),
            ],
            download: Vec::new(),
            fills: Vec::new(),
            bytes: 1,
        };
        let missing = read_part_disk(&folder, &part);
        std::fs::write(checkpoint.join("config.json"), "{}").unwrap();
        let index = r#"{"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}"#;
        std::fs::write(checkpoint.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(checkpoint.join("one.safetensors"), "1234").unwrap();
        let partial = read_part_disk(&folder, &part);
        std::fs::write(checkpoint.join("two.safetensors"), "5678").unwrap();
        let whole = read_part_disk(&folder, &part);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(missing.state, PartState::Missing);
        assert_eq!(partial.state, PartState::Partial);
        assert_eq!(whole.state, PartState::OnDisk);
        let all = (2 + index.len() + 8) as u64;
        assert_eq!(whole.bytes, all);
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
