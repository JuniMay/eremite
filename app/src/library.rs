//! The Library tab: the families of models that scripts/download-models.sh
//! fetches, from the catalog in scripts/models.json, each with its parts:
//! the checkpoints and files that its models need, and what of each lies in
//! the models folder. The catalog, not the app's code, names the models.

use std::path::{Path, PathBuf};

use gpui::{
    Animation, AnimationExt, AnyElement, Bounds, ClickEvent, Context, ElementId, FontWeight, Hsla,
    IntoElement, ParentElement, PathBuilder, Pixels, SharedString, Styled, Window, canvas, div,
    ease_out_quint, point, prelude::*, px, rgb, rgba,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::motion::fade_in;
use crate::server_card::render_card_button;
use crate::settings::expand_home;
use crate::settings_window::{read_settings_file, write_settings_file};
use crate::text::{render_message, section_label};
use crate::theme;
use crate::tooltip::show_on_hover;

/// How the Library's clicks reach the view `V` that holds it: the function
/// that finds the tab's state in the view, and the one that starts the
/// server again.
pub type LibraryHooks<V> = (fn(&mut V) -> &mut LibraryView, fn(&mut V, &mut Context<V>));

/// The catalog, built into the app from the repository's scripts folder.
const CATALOG: &str = include_str!("../../scripts/models.json");
/// The models folder under the home folder when nothing else names one:
/// eremite's own.
const DEFAULT_MODELS_FOLDER: &str = ".local/share/eremite/models";
/// The keys of a model's entry in the settings file that name a part's
/// folder or file.
const PATH_KEYS: [&str; 6] = [
    "model",
    "experts",
    "text_encoder",
    "dit",
    "vae",
    "audio_vae",
];
/// The end of the name of a checkpoint's index, which names its shards.
const INDEX_SUFFIX: &str = ".safetensors.index.json";
/// The width of a part's state on disk.
const STATE_WIDTH: f32 = 110.0;
/// The width of a switch's track.
const SWITCH_WIDTH: f32 = 34.0;
/// The height of a switch's track.
const SWITCH_HEIGHT: f32 = 20.0;
/// The size of a switch's knob.
const KNOB_SIZE: f32 = 16.0;
/// The space between a switch's knob and its track's end.
const KNOB_INSET: f32 = 2.0;
/// The track of a switch that is off: black at a low alpha.
const SWITCH_OFF_TRACK: u32 = 0x00000026;
/// The width of the room of a Serve switch, with its label.
const SERVE_WIDTH: f32 = 96.0;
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
    /// The models that the server can serve from its parts.
    #[serde(default)]
    pub models: Vec<CatalogModel>,
}

/// A model that the server can serve from a family's parts: the entry that
/// serves it in the settings file.
#[derive(Clone, Debug, Deserialize)]
pub struct CatalogModel {
    /// The id of the part whose row holds its switch; none puts the switch on
    /// the family's row.
    #[serde(default)]
    pub part: Option<String>,
    /// The ids of the parts that must lie on disk to serve it.
    pub needs: Vec<String>,
    /// Its entry in the settings file's models list. A path, under one of
    /// PATH_KEYS, lies under the models folder; a * in it stands for any
    /// text.
    pub entry: Map<String, Value>,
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
fn find_files(root: &Path, pattern: &str) -> Vec<PathBuf> {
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
        .position(|argument| argument == "--models")?;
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

/// Returns `template`, a catalog model's entry, with its paths under
/// `models`, the models folder: a * in a path stands for the first name on
/// disk that matches it. Fails when no file matches such a path.
pub fn resolve_entry(
    models: &Path,
    template: &Map<String, Value>,
) -> Result<Map<String, Value>, String> {
    let mut entry = Map::new();
    for (key, value) in template {
        let resolved = match value.as_str() {
            Some(path) if PATH_KEYS.contains(&key.as_str()) => {
                let full = if path.contains('*') {
                    let found = find_files(models, path).into_iter().next();
                    found.ok_or_else(|| format!("no file in the models folder matches {path}"))?
                } else {
                    models.join(path)
                };
                Value::String(full.to_string_lossy().into_owned())
            }
            _ => value.clone(),
        };
        entry.insert(key.clone(), resolved);
    }
    Ok(entry)
}

/// Returns the checkpoint's folder of `model` under `models`, the models
/// folder: its entry's model.
fn find_model_folder(models: &Path, model: &CatalogModel) -> PathBuf {
    let folder = model.entry.get("model").and_then(Value::as_str);
    models.join(folder.unwrap_or_default())
}

/// Returns the place, in `settings`' models list, of the entry whose model is
/// `folder`.
fn find_entry(settings: &Map<String, Value>, folder: &Path) -> Option<usize> {
    let entries = settings.get("models")?.as_array()?;
    entries.iter().position(|entry| {
        let model = entry.get("model").and_then(Value::as_str);
        model.is_some_and(|model| expand_home(model) == folder)
    })
}

/// The Library tab's state: the catalog, which families show their parts,
/// the models folder, and what of each part lies in it.
pub struct LibraryView {
    /// The catalog, or why it cannot be read.
    catalog: Result<Catalog, String>,
    /// Whether each family, by its place in the catalog, shows its parts.
    expanded: Vec<bool>,
    /// The folder under which the parts' files lie, if one is known.
    folder: Option<PathBuf>,
    /// The server's settings file, whose models list Serve edits.
    settings: Option<PathBuf>,
    /// What of each part lies on disk, by its family and its place.
    disk: Vec<Vec<PartDisk>>,
    /// Whether the settings file serves each model, by its family and its
    /// place.
    served: Vec<Vec<bool>>,
    /// The model whose switch a first click armed, by its family and its
    /// place: its entry holds settings that the catalog's does not.
    armed: Option<(usize, usize)>,
    /// Why the last Serve could not change the settings file, if it could
    /// not.
    trouble: Option<String>,
    /// Whether Serve changed the settings file since the server's last
    /// restart from the Library.
    changed: bool,
    /// The model whose switch moved last, by its family and its place: its
    /// knob slides, while the others stand.
    switched: Option<(usize, usize)>,
}

impl LibraryView {
    /// Returns the tab's state with the app's catalog, the first family's
    /// parts shown, for the settings file at `settings`. The models folder is
    /// `named`, which --models names, else the one that the settings file
    /// keeps parts under, else eremite's own.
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
            folder,
            settings: settings.map(Path::to_path_buf),
            disk: Vec::new(),
            served: Vec::new(),
            armed: None,
            trouble: None,
            changed: false,
            switched: None,
        };
        library.read_disk();
        library
    }

    /// Reads again what of each part lies in the models folder, and which
    /// models the settings file serves. No switch slides after it.
    pub fn read_disk(&mut self) {
        self.switched = None;
        let (Ok(catalog), Some(folder)) = (&self.catalog, &self.folder) else {
            self.disk = Vec::new();
            self.served = Vec::new();
            return;
        };
        self.disk = catalog
            .families
            .iter()
            .map(|family| {
                family
                    .parts
                    .iter()
                    .map(|part| read_part_disk(folder, part))
                    .collect()
            })
            .collect();
        let settings = self
            .settings
            .as_deref()
            .and_then(|path| read_settings_file(path).ok())
            .unwrap_or_default();
        self.served = catalog
            .families
            .iter()
            .map(|family| {
                family
                    .models
                    .iter()
                    .map(|model| find_entry(&settings, &find_model_folder(folder, model)).is_some())
                    .collect()
            })
            .collect();
    }

    /// Serves the model at `model` of the family at `family`, or stops
    /// serving it, as its switch asks, and reads the disk again.
    fn switch_model(&mut self, (family, model): (usize, usize)) {
        match self.edit_models_list((family, model)) {
            Ok(()) => self.trouble = None,
            Err(why) => self.trouble = Some(why),
        }
        self.read_disk();
        self.switched = Some((family, model));
    }

    /// Returns whether every part that the model at `model` of the family at
    /// `family` needs lies on disk, as last read.
    fn holds_needs(&self, (family, model): (usize, usize)) -> bool {
        let Ok(catalog) = &self.catalog else {
            return false;
        };
        let family_parts = &catalog.families[family].parts;
        catalog.families[family].models[model]
            .needs
            .iter()
            .all(|need| {
                let part = family_parts.iter().position(|part| &part.id == need);
                part.is_some_and(|part| self.find_disk(family, part).state == PartState::OnDisk)
            })
    }

    /// Adds the catalog's entry of the model at `model` of the family at
    /// `family` to the settings file's models list, or removes the entry
    /// that serves it. An entry that holds settings that the catalog's does
    /// not goes only at a second click: the first one arms its switch.
    fn edit_models_list(&mut self, (family, model): (usize, usize)) -> Result<(), String> {
        let (Ok(catalog), Some(folder)) = (&self.catalog, &self.folder) else {
            return Err("the Library has no models folder".into());
        };
        let Some(path) = &self.settings else {
            return Err("the app reads no settings file".into());
        };
        let template = &catalog.families[family].models[model];
        let mut settings = read_settings_file(path)?;
        let resolved = resolve_entry(folder, &template.entry);
        match find_entry(&settings, &find_model_folder(folder, template)) {
            Some(index) => {
                let entry = &settings["models"][index];
                let own = resolved
                    .as_ref()
                    .ok()
                    .map(|resolved| Value::Object(resolved.clone()));
                if own.as_ref() != Some(entry) && self.armed != Some((family, model)) {
                    self.armed = Some((family, model));
                    return Ok(());
                }
                if let Some(Value::Array(models)) = settings.get_mut("models") {
                    models.remove(index);
                }
            }
            None => {
                let entry = Value::Object(resolved?);
                match settings.get_mut("models") {
                    Some(Value::Array(models)) => models.push(entry),
                    _ => {
                        settings.insert("models".into(), Value::Array(vec![entry]));
                    }
                }
            }
        }
        self.armed = None;
        write_settings_file(path, settings)?;
        self.changed = true;
        Ok(())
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

/// Returns the room of a Serve switch, empty: it keeps the rows' columns
/// in line.
fn render_serve_room() -> AnyElement {
    div().flex_none().w(px(SERVE_WIDTH)).into_any_element()
}

/// Returns the Serve switch of the model at `model` of the family at
/// `family`, with its label: on while the settings file serves the model, in
/// the accent; armed, in red, after a first click on a switch whose entry
/// holds settings of its own; dimmed while a part that the model needs is
/// not on disk. A click changes the settings file through `library_of`, the
/// tab's state in `V`.
fn render_serve<V: 'static>(
    (family, model): (usize, usize),
    library: &LibraryView,
    library_of: fn(&mut V) -> &mut LibraryView,
    cx: &mut Context<V>,
) -> AnyElement {
    let on = library
        .served
        .get(family)
        .and_then(|models| models.get(model))
        .copied()
        .unwrap_or(false);
    let armed = library.armed == Some((family, model));
    let usable = on || library.holds_needs((family, model));
    let track = match (armed, on) {
        (true, _) => rgb(theme::DANGER),
        (false, true) => rgb(theme::ACCENT),
        (false, false) => rgba(SWITCH_OFF_TRACK),
    };
    let ends = (KNOB_INSET, SWITCH_WIDTH - KNOB_INSET - KNOB_SIZE);
    let (start, end) = if on { ends } else { (ends.1, ends.0) };
    let key = format!("serve-{family}-{model}");
    let knob = div()
        .absolute()
        .top(px(KNOB_INSET))
        .size(px(KNOB_SIZE))
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .shadow_sm();
    let knob: AnyElement = if library.switched == Some((family, model)) {
        knob.with_animation(
            ElementId::Name(format!("{key}-knob-{on}").into()),
            Animation::new(theme::FADE_IN).with_easing(ease_out_quint()),
            move |knob, share| knob.left(px(start + (end - start) * share)),
        )
        .into_any_element()
    } else {
        knob.left(px(end)).into_any_element()
    };
    let tip = match (usable, armed, on) {
        (false, _, _) => "A part that it needs is not on disk",
        (true, true, _) => "Click again to remove its entry, with its own settings",
        (true, false, true) => "Stop serving it: its entry leaves the settings file",
        (true, false, false) => "Serve it: its entry joins the settings file",
    };
    let switch = div()
        .id(ElementId::Name(key.into()))
        .relative()
        .flex_none()
        .w(px(SWITCH_WIDTH))
        .h(px(SWITCH_HEIGHT))
        .rounded_full()
        .bg(track)
        .child(knob)
        .on_hover(show_on_hover(tip));
    let switch = if usable {
        switch.on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
            library_of(view).switch_model((family, model));
            cx.notify();
        }))
    } else {
        switch.opacity(theme::DISABLED_OPACITY)
    };
    let label = if armed { theme::DANGER } else { theme::INK };
    div()
        .flex_none()
        .w(px(SERVE_WIDTH))
        .flex()
        .items_center()
        .justify_end()
        .gap_2()
        .child(
            div()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(label))
                .child("Serve"),
        )
        .child(switch)
        .into_any_element()
}

/// Returns what of a part lies on disk, as `disk` says: a check and "on
/// disk", the bytes that lie there of a part that is not whole, or "not on
/// disk".
fn render_part_state(disk: PartDisk) -> impl IntoElement {
    let state = div()
        .flex_none()
        .w(px(STATE_WIDTH))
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

/// Returns the row of `part`: its name and what it is for, its size, what of
/// it lies on disk, as `disk` says, and `serve`, the Serve switch of a model
/// or its empty room.
fn render_part(part: &Part, disk: PartDisk, serve: AnyElement) -> impl IntoElement {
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
        .child(render_part_state(disk))
        .child(serve)
}

/// Returns the card of `family`, the family at `index`: its toggle, its name
/// and what its models do, its repositories, and its bytes on disk; with its
/// parts under them when `expanded`. A click on the toggle shows or hides
/// the parts, through `library_of`, the tab's state in `V`.
fn render_family<V: 'static>(
    (index, family): (usize, &Family),
    (library, expanded): (&LibraryView, bool),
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
                .child(summary),
        );
    // A model's switch sits on the row of the part that it names, else on
    // the family's row.
    let find_model = |part: Option<&str>| {
        family
            .models
            .iter()
            .position(|model| model.part.as_deref() == part)
    };
    let row = row.child(match find_model(None) {
        Some(model) => render_serve((index, model), library, library_of, cx),
        None => render_serve_room(),
    });
    let parts = expanded.then(|| {
        let last = family.parts.len().saturating_sub(1);
        let mut rows = Vec::new();
        for (place, part) in family.parts.iter().enumerate() {
            let serve = match find_model(Some(&part.id)) {
                Some(model) => render_serve((index, model), library, library_of, cx),
                None => render_serve_room(),
            };
            rows.push(
                div()
                    .when(place < last, |row| {
                        row.border_b_1().border_color(rgba(theme::HAIRLINE))
                    })
                    .child(render_part(part, library.find_disk(index, place), serve)),
            );
        }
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

/// Returns the line over the cards: the models folder, and the bytes of the
/// parts that lie in it.
fn render_folder_line<V: 'static>(
    library: &LibraryView,
    (library_of, restart): LibraryHooks<V>,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let folder = library
        .folder
        .as_deref()
        .map_or_else(|| "none: HOME is not set".to_string(), write_home_path);
    let bytes: u64 = library.disk.iter().flatten().map(|disk| disk.bytes).sum();
    // After Serve changed the settings file, the server takes the change at
    // its next start.
    let restart_button = library.changed.then(|| {
        render_card_button("library-restart", "Restart server", true).on_click(cx.listener(
            move |view, _: &ClickEvent, _, cx| {
                library_of(view).changed = false;
                restart(view, cx);
                cx.notify();
            },
        ))
    });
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
                .flex_1()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_SECONDARY))
                .child(format!("{} in models", format_disk_bytes(bytes))),
        )
        .children(restart_button)
}

/// Returns the Library tab: the models folder, why the last Serve failed, if
/// it did, and a card for each family of the catalog; or why the catalog
/// cannot be read. Clicks change `library`, the tab's state, through
/// `library_of`; Restart server calls `restart`.
pub fn render_library<V: 'static>(
    library: &LibraryView,
    (library_of, restart): LibraryHooks<V>,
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
        .child(render_folder_line(library, (library_of, restart), cx))
        .children(library.trouble.as_ref().map(|trouble| {
            div()
                .flex_none()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::DANGER))
                .child(SharedString::from(format!("Serve: {trouble}")))
        }))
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

    /// Each model of the catalog names parts of its own family, and an entry
    /// with its checkpoint's folder; a family's models sit on different rows.
    #[test]
    fn a_models_parts_are_those_of_its_family() {
        let catalog = read_catalog().unwrap();
        for family in &catalog.families {
            let ids: Vec<&str> = family.parts.iter().map(|part| part.id.as_str()).collect();
            let mut rows = Vec::new();
            for model in &family.models {
                for need in &model.needs {
                    assert!(
                        ids.contains(&need.as_str()),
                        "{}: needs {need}",
                        family.name
                    );
                }
                if let Some(part) = &model.part {
                    assert!(ids.contains(&part.as_str()), "{}: part {part}", family.name);
                }
                assert!(
                    model.entry.get("model").and_then(Value::as_str).is_some(),
                    "{}: an entry without its model",
                    family.name
                );
                assert!(
                    !rows.contains(&model.part),
                    "{}: two switches on one row",
                    family.name
                );
                rows.push(model.part.clone());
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
        assert!(match_name("*-00001-of-*.gguf", "set-00001-of-00006.gguf"));
        assert!(!match_name("*-00001-of-*.gguf", "set-00002-of-00006.gguf"));
        assert!(match_name("config.json", "config.json"));
        assert!(!match_name("config.json", "config.jsonl"));
        let path = Path::new("/disk/models/maker/set/q/set-00001-of-00006.gguf");
        assert_eq!(
            strip_pattern(path, "maker/set/q/*-00001-of-*.gguf"),
            Some(PathBuf::from("/disk/models"))
        );
        assert_eq!(strip_pattern(path, "maker/other/q/*.gguf"), None);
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

    /// Serve adds the catalog's entry, its paths under the models folder; an
    /// entry with settings of its own goes only at a second click.
    #[test]
    fn serve_adds_an_entry_and_removes_it_at_a_second_click_when_it_is_set() {
        let folder =
            std::env::temp_dir().join(format!("eremite-serve-test-{}", std::process::id()));
        let models = folder.join("models");
        let path = folder.join("server.json");
        let catalog = read_catalog().unwrap();
        // the catalog's family whose one model needs one part: a checkpoint
        let family = catalog
            .families
            .iter()
            .position(|family| family.parts.len() == 1 && family.models.len() == 1)
            .unwrap();
        let part = &catalog.families[family].parts[0];
        let _ = std::fs::remove_dir_all(&folder);
        for file in &part.files {
            let file = models.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            // an index names no shards here
            std::fs::write(&file, r#"{"weight_map": {}}"#).unwrap();
        }
        std::fs::write(&path, r#"{"port": 8010, "models": []}"#).unwrap();
        let mut library = LibraryView::new(Some(models.clone()), Some(&path));
        assert!(library.holds_needs((family, 0)));
        library.switch_model((family, 0));
        let served = read_settings_file(&path).unwrap();
        let model = models.join(part.folder.as_ref().unwrap());
        let entry = &served["models"][0];
        let on = library.served[family][0];
        // the entry gains a setting of its own, as the Models page sets it
        let mut set = served.clone();
        set["models"][0]["memory"] = Value::from(4);
        write_settings_file(&path, set).unwrap();
        library.read_disk();
        library.switch_model((family, 0));
        let armed = (library.armed, read_settings_file(&path).unwrap());
        library.switch_model((family, 0));
        let removed = read_settings_file(&path).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(entry["model"], model.to_string_lossy().as_ref());
        assert!(on);
        assert_eq!(armed.0, Some((family, 0)));
        assert_eq!(
            armed.1["models"][0]["memory"], 4,
            "the first click keeps it"
        );
        assert_eq!(removed["models"], serde_json::json!([]));
        assert!(!library.served[family][0]);
    }

    #[test]
    fn an_entry_takes_the_files_that_its_patterns_find() {
        let folder =
            std::env::temp_dir().join(format!("eremite-entry-test-{}", std::process::id()));
        let set = folder.join("maker/set");
        std::fs::create_dir_all(&set).unwrap();
        std::fs::write(set.join("set-00001-of-00002.gguf"), "").unwrap();
        let template = serde_json::json!({
            "model": "maker/model",
            "experts": "maker/set/*-00001-of-*.gguf",
            "variant": "fl2va/a"
        });
        let entry = resolve_entry(&folder, template.as_object().unwrap());
        let missing = serde_json::json!({"model": "m", "experts": "none/*.gguf"});
        let none = resolve_entry(&folder, missing.as_object().unwrap());
        std::fs::remove_dir_all(&folder).unwrap();
        let entry = entry.unwrap();
        let path = |rest: &str| folder.join(rest).to_string_lossy().into_owned();
        assert_eq!(entry["model"], path("maker/model"));
        assert_eq!(entry["experts"], path("maker/set/set-00001-of-00002.gguf"));
        // a key that names no path keeps its value
        assert_eq!(entry["variant"], "fl2va/a");
        assert!(none.is_err());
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
