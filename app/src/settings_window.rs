//! The Settings window: the server's settings from its settings file, each
//! saved to the file when its control is done. A toolbar at the window's top
//! chooses the page: Server holds where the server listens, its memory, its
//! saved states and its waits; Models holds each model's entry; Tools holds
//! the tools that the server gives, web search first; Clients sets up a new
//! Codex home. A setting left
//! empty leaves the server's own default. The server reads the file when it
//! starts, which Restart server at the window's foot asks of the main window.

mod clients_page;
mod models_page;
mod server_page;
mod tools_page;

use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpui::{
    AnyElement, App, AppContext, Bounds, ClickEvent, Context, Div, Entity, FocusHandle, Focusable,
    FontWeight, IntoElement, ParentElement, PathPromptOptions, Render, SharedString, Styled,
    Subscription, TitlebarOptions, WeakEntity, Window, WindowBounds, WindowHandle, WindowOptions,
    div, point, prelude::*, px, rgb, rgba, size, transparent_black,
};
use serde_json::{Map, Value};

use crate::dropdown::{DropdownAction, DropdownActions, render_dropdown};
use crate::feed::{Kind, ServedModel};
use crate::icon::render_icon;
use crate::library::read_catalog;
use crate::models::describe_model;
use crate::motion::{ChoiceLook, fade_in, lay_over, show_choice};
use crate::scroll_bar::{keep_scroll_handle, render_scroll_bar};
use crate::segmented::{SegmentPick, SegmentedLook, render_segmented};
use crate::server_card::render_card_button;
use crate::serving::{self, FillChoice, Servable};
use crate::settings::expand_home;
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::switch::{SwitchLook, render_switch};
use crate::text::render_message;
use crate::text_field::{PathPick, TextField, TextFieldEvent};
use crate::theme;
use crate::tooltip::{hide_tooltip, render_pointer_watch, render_tooltips, show_on_hover};
use crate::window::MainWindow;
use clients_page::CodexChoice;
use models_page::ModelEntry;

/// The window's first width.
const WINDOW_WIDTH: f32 = 760.0;
/// The window's first height: room for the Server page's groups.
const WINDOW_HEIGHT: f32 = 680.0;
/// The height of the title row at the window's top, which holds the window's
/// buttons and the page's name.
const TITLE_ROW_HEIGHT: f32 = 28.0;
/// The top of the window's buttons, which centers them in the title row.
const WINDOW_BUTTONS_TOP: f32 = 7.0;
/// The size of the page's name in the title row.
const TITLE_SIZE: f32 = 13.0;
/// The width of a page's button in the toolbar.
const PAGE_BUTTON_WIDTH: f32 = 72.0;
/// The height of a page's button.
const PAGE_BUTTON_HEIGHT: f32 = 44.0;
/// The radius of a page button's corners.
const PAGE_BUTTON_RADIUS: f32 = 8.0;
/// The gap between two page buttons.
const PAGE_BUTTON_GAP: f32 = 4.0;
/// The space under the page buttons, above the toolbar's foot.
const TOOLBAR_FOOT: f32 = 4.0;
/// The size of a page button's label.
const PAGE_LABEL_SIZE: f32 = 11.0;
/// The height of a page button's label line: about the label's size, so
/// that the icon and the label keep even margins in the button.
const PAGE_LABEL_LINE: f32 = 13.0;
/// The gap between a page button's icon and its label.
const PAGE_LABEL_GAP: f32 = 3.0;
/// The black, at a low alpha, laid over the toolbar's ground behind the page
/// that shows.
const CHOSEN_PAGE_SHADE: u32 = 0x0000000F;
/// The size of a page's icon, which its shapes' points measure.
const ICON_SIZE: f32 = 20.0;
/// The height of a setting's row: room for a field, with the ring around
/// it while it edits, and space above and below.
const ROW_HEIGHT: f32 = 40.0;
/// The radius of a group's corners.
const GROUP_RADIUS: f32 = 10.0;
/// The width of the Models page's list of models.
const MODEL_LIST_WIDTH: f32 = 196.0;
/// The height of a model's row in the list: room for its name over what it
/// does.
const MODEL_ROW_HEIGHT: f32 = 40.0;
/// The radius of a model row's corners.
const MODEL_ROW_RADIUS: f32 = 8.0;
/// What the last choice of a part's dropdown says: it opens the Mac's
/// chooser for a file of the user's own.
const CHOOSE_FILE: &str = "Choose a file…";
/// Corner radius of the inline "Reset" button left of a customized control.
const ROW_RESET_RADIUS: f32 = 4.0;

/// The most GiB that the server takes for a memory setting.
const MOST_MEMORY_GIB: f64 = 1024.0;
/// The fewest GiB that the server takes for the reserve.
const LEAST_RESERVE_GIB: f64 = 2.0;
/// The most GiB of the SSD that the server takes for saved states.
const MOST_STATE_DISK_GIB: f64 = 65536.0;
/// The most tokens that a context holds, and so a setting of tokens.
const MOST_TOKENS: f64 = 1048576.0;
/// The most requests or states that the server takes for a count of them.
const MOST_COUNT: f64 = 65536.0;
/// The most seconds that the server takes for a time.
const MOST_SECONDS: f64 = 1e6;
/// The most proposals of one pass: a verify pass takes its token and up to
/// 15 more rows. A model's draft head may take fewer.
const MOST_PROPOSALS: f64 = 15.0;
/// The fewest tokens that an approximate prefill replays.
const LEAST_CED_TOKENS: f64 = 128.0;

/// What a setting holds, which says how its text reads.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SettingKind {
    /// Text that is not empty, such as a model's name.
    Text,
    /// An IPv4 address, or localhost.
    Host,
    /// A path, in the monospaced font, and what the Mac's chooser picks for
    /// it.
    Path(PathPick),
    /// A port, from 1 to 65535. The server needs one.
    Port,
    /// A number from `least` to `most`; `whole` asks for a whole number.
    Number {
        /// The smallest number that the setting takes.
        least: f64,
        /// The largest.
        most: f64,
        /// Whether the number must be whole.
        whole: bool,
    },
    /// A whole number from `least` to `most`, or off.
    CountOrOff {
        /// The smallest number that the setting takes.
        least: f64,
        /// The largest.
        most: f64,
    },
    /// A number more than 0.
    Positive,
    /// A number of seconds: more than 0, and at most MOST_SECONDS.
    Seconds,
    /// A width and a height in pixels: WIDTHxHEIGHT.
    Size,
    /// A boolean on/off option edited with a switch toggle.
    Switch {
        /// Default boolean state when no file or server-wide override applies.
        default_on: bool,
    },
    /// One of `values`, each a JSON value, chosen from chips; selecting the
    /// default value removes the key from the file.
    Choice {
        /// The values, as JSON text.
        values: &'static [&'static str],
    },
    /// The id of a served decision model, chosen from a dropdown; none leaves
    /// the server's own choice.
    DecisionModel {
        /// What the choice of none says.
        none: &'static str,
    },
    /// Maximum draft-head proposals per pass, chosen from a dropdown capped at
    /// the model family's supported limit; choosing 0 removes the key.
    DraftLimit,
}

impl SettingKind {
    /// Returns the width of the control of a setting of the kind.
    fn find_control_width(self) -> f32 {
        /// The width of a field of text.
        const TEXT_WIDTH: f32 = 150.0;
        /// The width of a field of a path, and of a row of chips.
        const PATH_WIDTH: f32 = 240.0;
        /// The width of a field of a port.
        const PORT_WIDTH: f32 = 80.0;
        /// The width of a field of a number, with room for up to 7 digits,
        /// its unit, and the inline clear button.
        const NUMBER_WIDTH: f32 = 120.0;
        /// The width of a field of a size: room for two numbers.
        const SIZE_WIDTH: f32 = 112.0;
        /// The width of a toggle switch control slot.
        const SWITCH_WIDTH: f32 = 40.0;
        /// The width of the draft-limit dropdown, fitting labels such as
        /// "8 (max)" or an out-of-range value note beside the chevron.
        const DRAFT_WIDTH: f32 = 148.0;
        match self {
            SettingKind::Text | SettingKind::Host => TEXT_WIDTH,
            SettingKind::Path(_)
            | SettingKind::Choice { .. }
            | SettingKind::DecisionModel { .. } => PATH_WIDTH,
            SettingKind::DraftLimit => DRAFT_WIDTH,
            SettingKind::Port => PORT_WIDTH,
            SettingKind::Number { .. }
            | SettingKind::CountOrOff { .. }
            | SettingKind::Positive
            | SettingKind::Seconds => NUMBER_WIDTH,
            SettingKind::Size => SIZE_WIDTH,
            SettingKind::Switch { .. } => SWITCH_WIDTH,
        }
    }

    /// Returns whether a setting of the kind is chosen from chips rather than
    /// typed.
    fn takes_chips(self) -> bool {
        matches!(
            self,
            SettingKind::Choice { .. }
                | SettingKind::DecisionModel { .. }
                | SettingKind::DraftLimit
        )
    }
}

/// A setting on a page.
struct SettingSpec {
    /// The group that holds it.
    group: &'static str,
    /// Its key, in the settings file or in a model's entry.
    key: &'static str,
    /// What its row says.
    label: &'static str,
    /// The unit after its field, or empty.
    unit: &'static str,
    /// Default value shown while unset, or empty when required or resolved
    /// dynamically per model.
    default: &'static str,
    /// What it holds.
    kind: SettingKind,
}

impl SettingSpec {
    /// Returns whether this setting can be omitted to fall back to a default.
    /// Required server or checkpoint keys return false.
    fn takes_default(&self) -> bool {
        !matches!(
            self.key,
            "port" | "text_encoder" | "dit" | "vae" | "audio_vae"
        )
    }

    /// Returns whether page- or model-wide "Reset to defaults" resets this
    /// key. Preserves required server auth wiring and checkpoint-coupled keys.
    fn bulk_resettable(&self) -> bool {
        self.takes_default() && !matches!(self.key, "api_key_file" | "variant")
    }
}

/// Where a setting lies: in the settings file, or in a model's entry in the
/// models file.
#[derive(Clone, Debug, PartialEq)]
enum SettingPlace {
    /// At the settings file's root: a setting of the whole server.
    Root,
    /// In the entry at `index` of the models file's list, whose model is
    /// `folder`.
    Model {
        /// The entry's place in the list.
        index: usize,
        /// The entry's model, the checkpoint's folder, as it was read.
        folder: String,
    },
}

/// A page of the Settings window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SettingsPage {
    /// Where the server listens, its memory, its saved states and its waits.
    Server,
    /// Each model's entry: its name, its memory, its context and decoding,
    /// and its checkpoint's files.
    Models,
    /// The tools that the server gives a client's agent: web search first.
    Tools,
    /// The clients that use the server: a new Codex home.
    Clients,
}

/// The pages, in the toolbar's order.
const PAGES: [SettingsPage; 4] = [
    SettingsPage::Server,
    SettingsPage::Models,
    SettingsPage::Tools,
    SettingsPage::Clients,
];

impl SettingsPage {
    /// Returns the page's name, which its button and the title row show.
    fn name(self) -> &'static str {
        match self {
            SettingsPage::Server => "Server",
            SettingsPage::Models => "Models",
            SettingsPage::Tools => "Tools",
            SettingsPage::Clients => "Clients",
        }
    }

    /// Returns the settings that the page edits, in their groups' order.
    fn list_settings(self) -> &'static [SettingSpec] {
        match self {
            SettingsPage::Server => &server_page::SERVER_SETTINGS,
            SettingsPage::Models => &models_page::MODEL_SETTINGS,
            SettingsPage::Tools => &tools_page::TOOL_SETTINGS,
            SettingsPage::Clients => &[],
        }
    }

    /// Returns the path of the page's icon among the app's assets.
    fn find_icon(self) -> &'static str {
        match self {
            SettingsPage::Server => "icons/server.svg",
            SettingsPage::Models => "icons/box.svg",
            SettingsPage::Tools => "icons/wrench.svg",
            SettingsPage::Clients => "icons/square-terminal.svg",
        }
    }
}

/// Opens the Settings window on the settings file at `path`, centered on the
/// main screen, and returns it, or None when it cannot open.
pub fn open_settings_window(
    path: PathBuf,
    main: WeakEntity<MainWindow>,
    cx: &mut App,
) -> Option<WindowHandle<SettingsWindow>> {
    let bounds = Bounds::centered(None, size(px(WINDOW_WIDTH), px(WINDOW_HEIGHT)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: Some(TitlebarOptions {
            title: Some(PAGES[0].name().into()),
            appears_transparent: true,
            traffic_light_position: Some(point(theme::TRAFFIC_LIGHT_LEFT, px(WINDOW_BUTTONS_TOP))),
        }),
        ..WindowOptions::default()
    };
    cx.open_window(options, |window, cx| {
        cx.new(|cx| SettingsWindow::new(path, main, window, cx))
    })
    .ok()
}

/// The name of the models file, beside the settings file: the models that the
/// server serves, in a list under MODELS_KEY, as the server reads it.
pub const MODELS_FILE: &str = "models.json";
/// The key of the models' list, in the models file and in the settings that
/// read_settings_file returns.
const MODELS_KEY: &str = "models";

/// Returns the JSON object in the file at `path`.
fn read_object_file(path: &Path) -> Result<Map<String, Value>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    match serde_json::from_str(&text) {
        Ok(Value::Object(settings)) => Ok(settings),
        Ok(_) => Err(format!("{} holds no object of settings", path.display())),
        Err(error) => Err(format!("cannot read {}: {error}", path.display())),
    }
}

/// Returns the settings of the settings file at `path`, with the models of
/// the models file beside it under MODELS_KEY: one object, as the app reads
/// and saves them. A missing models file lists no models; a models file that
/// cannot be read is an error, so that no save takes its place. A list of
/// models in the settings file, and another key in the models file, are
/// refused, as the server refuses them.
pub fn read_settings_file(path: &Path) -> Result<Map<String, Value>, String> {
    let mut settings = read_object_file(path)?;
    if settings.contains_key(MODELS_KEY) {
        let name = path.display();
        return Err(format!("{name}: the models go in {MODELS_FILE} beside it"));
    }
    let models_path = path.with_file_name(MODELS_FILE);
    let mut models = match models_path.exists() {
        true => read_object_file(&models_path)?,
        false => Map::new(),
    };
    if let Some(key) = models.keys().find(|key| *key != MODELS_KEY) {
        let name = models_path.display();
        return Err(format!("{name}: no models setting {key}"));
    }
    let models = models
        .shift_remove(MODELS_KEY)
        .unwrap_or_else(|| Value::Array(Vec::new()));
    settings.insert(MODELS_KEY.into(), models);
    Ok(settings)
}

/// Returns the entry of the models list at `index` in `settings`, when it is
/// an object whose model is `folder`.
fn find_model_entry<'a>(
    settings: &'a mut Map<String, Value>,
    (index, folder): (usize, &str),
) -> Result<&'a mut Map<String, Value>, String> {
    let entry = settings
        .get_mut("models")
        .and_then(|models| models.get_mut(index))
        .and_then(Value::as_object_mut)
        .filter(|entry| entry.get("model").and_then(Value::as_str) == Some(folder));
    entry.ok_or_else(|| format!("the models file no longer lists {folder} there"))
}

/// Saves `value` as the setting `key` at `place`, in the settings file at
/// `path` or the models file beside it, or removes the key when `value` is
/// None. A model's entry must still name the same folder. Each file keeps
/// its other keys, in their order. A new file takes the place of the old
/// one at once, so that a reader never sees half of it.
fn save_setting(
    path: &Path,
    place: &SettingPlace,
    key: &str,
    value: Option<Value>,
) -> Result<(), String> {
    let mut settings = read_settings_file(path)?;
    let object = match place {
        SettingPlace::Root => &mut settings,
        SettingPlace::Model { index, folder } => find_model_entry(&mut settings, (*index, folder))?,
    };
    match value {
        Some(value) => {
            object.insert(key.to_string(), value);
        }
        None => {
            object.shift_remove(key);
        }
    }
    write_settings_file(path, settings)
}

/// Removes every key in `keys` at `place` in one atomic save of the settings
/// or models file at `path`.
fn reset_settings(path: &Path, place: &SettingPlace, keys: &[&str]) -> Result<(), String> {
    let mut settings = read_settings_file(path)?;
    let object = match place {
        SettingPlace::Root => &mut settings,
        SettingPlace::Model { index, folder } => find_model_entry(&mut settings, (*index, folder))?,
    };
    for key in keys {
        object.shift_remove(*key);
    }
    write_settings_file(path, settings)
}

/// Writes `object` as the JSON file at `path`, with its keys in their order,
/// unless the file already holds it. A new file takes the place of the old
/// one at once, so that a reader never sees half of it.
fn write_object_file(path: &Path, object: Map<String, Value>) -> Result<(), String> {
    let object = Value::Object(object);
    let held = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok());
    if held.as_ref() == Some(&object) {
        return Ok(());
    }
    let mut text = serde_json::to_string_pretty(&object)
        .map_err(|error| format!("cannot write the settings: {error}"))?;
    text.push('\n');
    let new = path.with_extension("json.new");
    std::fs::write(&new, text)
        .and_then(|()| std::fs::rename(&new, path))
        .map_err(|error| format!("cannot save {}: {error}", path.display()))
}

/// Writes `settings`, as read_settings_file returns them, back to their
/// files: the list under MODELS_KEY to the models file beside the settings
/// file at `path`, and the rest to the settings file, each with its keys in
/// their order. Only a file whose settings change is written: no models
/// file is made for an empty list, which a missing one already lists.
pub fn write_settings_file(path: &Path, mut settings: Map<String, Value>) -> Result<(), String> {
    let models = settings.shift_remove(MODELS_KEY);
    write_object_file(path, settings)?;
    let models_path = path.with_file_name(MODELS_FILE);
    let empty = Value::Array(Vec::new());
    match models {
        Some(models) if models_path.exists() || models != empty => {
            let mut file = Map::new();
            file.insert(MODELS_KEY.into(), models);
            write_object_file(&models_path, file)
        }
        _ => Ok(()),
    }
}

/// Returns the text that a field shows for `value`, a setting's value in the
/// file.
fn write_setting_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Returns `number` as the file holds it: a whole number without a fraction,
/// as people write it.
fn write_number(number: f64) -> Value {
    if number.fract() == 0.0 {
        Value::from(number as u64)
    } else {
        Value::from(number)
    }
}

/// Reads `text`, as typed in the field of a setting of `kind`: the value to
/// save, None to leave the server's default, or why it cannot be saved.
fn read_setting_text(kind: SettingKind, text: &str) -> Result<Option<Value>, String> {
    let text = text.trim();
    let read_number = |text: &str| -> Result<f64, String> {
        text.replace(',', "")
            .parse()
            .map_err(|_| "a number".to_string())
    };
    match kind {
        SettingKind::Port => match text.parse::<u16>() {
            Ok(port) if port > 0 => Ok(Some(Value::from(port))),
            _ => Err("a port from 1 to 65535".into()),
        },
        _ if text.is_empty() => Ok(None),
        SettingKind::Text
        | SettingKind::Path(_)
        | SettingKind::Switch { .. }
        | SettingKind::Choice { .. }
        | SettingKind::DecisionModel { .. }
        | SettingKind::DraftLimit => Ok(Some(Value::String(text.to_string()))),
        SettingKind::Host => {
            if text != "localhost" && text.parse::<Ipv4Addr>().is_err() {
                return Err("an IPv4 address, or localhost".into());
            }
            Ok(Some(Value::String(text.to_string())))
        }
        SettingKind::Number { least, most, whole } => {
            let number = read_number(text)?;
            if !(least..=most).contains(&number) || (whole && number.fract() != 0.0) {
                let what = if whole { "a whole number" } else { "a number" };
                return Err(format!("{what} from {least} to {most}"));
            }
            Ok(Some(write_number(number)))
        }
        SettingKind::CountOrOff { .. } if text.eq_ignore_ascii_case("off") => {
            Ok(Some(Value::from("off")))
        }
        SettingKind::CountOrOff { least, most } => {
            let number = read_number(text).map_err(|_| "a number, or off".to_string())?;
            if !(least..=most).contains(&number) || number.fract() != 0.0 {
                return Err(format!("off, or a whole number from {least} to {most}"));
            }
            Ok(Some(write_number(number)))
        }
        SettingKind::Positive => {
            let number = read_number(text)?;
            if !(number.is_finite() && number > 0.0) {
                return Err("a number more than 0".into());
            }
            Ok(Some(write_number(number)))
        }
        SettingKind::Seconds => {
            let seconds = read_number(text)?;
            if !(seconds > 0.0 && seconds <= MOST_SECONDS) {
                return Err(format!("seconds, more than 0 and up to {MOST_SECONDS}"));
            }
            Ok(Some(write_number(seconds)))
        }
        SettingKind::Size => {
            let message = "a width and a height in pixels, as 2048x2048";
            let (width, height) = text.split_once(['x', 'X']).ok_or(message)?;
            match (width.trim().parse::<u32>(), height.trim().parse::<u32>()) {
                (Ok(width), Ok(height)) if width > 0 && height > 0 => {
                    Ok(Some(Value::String(format!("{width}x{height}"))))
                }
                _ => Err(message.into()),
            }
        }
    }
}

/// Builds the dropdown choices for `draft` from `0 (off)` through `max`.
/// Picking `0 (off)` removes the key. An existing file value outside `0..=max`
/// stays appended so the user can see and replace it.
fn list_draft_choices(max: usize, chosen: &Option<Value>) -> Vec<(SharedString, Option<Value>)> {
    let mut choices = Vec::with_capacity(max + 2);
    choices.push((SharedString::from("0 (off)"), None));
    for count in 1..=max {
        let label = if count == max {
            format!("{count} (max)")
        } else {
            count.to_string()
        };
        choices.push((SharedString::from(label), Some(Value::from(count))));
    }
    if let Some(value) = chosen {
        match value.as_u64() {
            Some(count) if count <= max as u64 => {}
            Some(count) => choices.push((
                SharedString::from(format!("{count} (over max)")),
                Some(value.clone()),
            )),
            None => choices.push((
                SharedString::from(format!("{} (invalid)", write_setting_text(value))),
                Some(value.clone()),
            )),
        }
    }
    choices
}

/// Returns the choices of a setting that names a served decision model: none
/// first, then each decision model among `served`, then `chosen`, the file's
/// choice, when `served` does not hold it.
fn list_model_choices(served: &[ServedModel], chosen: &Option<String>) -> Vec<Option<String>> {
    let mut choices: Vec<Option<String>> = vec![None];
    choices.extend(
        served
            .iter()
            .filter(|model| model.kind == Kind::Decision)
            .map(|model| Some(model.id.clone())),
    );
    if !choices.contains(chosen) {
        choices.push(chosen.clone());
    }
    choices
}

/// Returns the concrete choices of a segmented setting of `values`, each a
/// JSON value as text, plus any unrecognized `chosen` value in the file, and
/// the index currently shown as active. Picking the entry matching `default`
/// saves `None` so the file returns to the server default.
fn list_value_choices(
    values: &[&str],
    default: &str,
    chosen: &Option<Value>,
) -> (Vec<(SharedString, Option<Value>)>, Option<usize>) {
    let mut choices: Vec<(SharedString, Option<Value>, Value)> = values
        .iter()
        .filter_map(|value| serde_json::from_str::<Value>(value).ok())
        .map(|value| {
            let label = describe_value(&value);
            let stored = if label.as_ref() == default {
                None
            } else {
                Some(value.clone())
            };
            (label, stored, value)
        })
        .collect();
    if let Some(value) = chosen
        && !choices.iter().any(|(_, _, raw)| raw == value)
    {
        choices.push((describe_value(value), Some(value.clone()), value.clone()));
    }
    let active = match chosen {
        Some(value) => choices.iter().position(|(_, _, raw)| raw == value),
        None => choices
            .iter()
            .position(|(label, _, _)| label.as_ref() == default),
    };
    let pairs = choices
        .into_iter()
        .map(|(label, stored, _)| (label, stored))
        .collect();
    (pairs, active)
}

/// Formats the hover tooltip for resetting one setting to `default` (with
/// optional `unit` when numeric).
fn format_reset_tip(default: &str, unit: &str) -> SharedString {
    if default.is_empty() {
        return SharedString::from("Reset to default");
    }
    let show_unit = !unit.is_empty()
        && !default.eq_ignore_ascii_case("off")
        && !default.eq_ignore_ascii_case("none")
        && !default.eq_ignore_ascii_case("checkpoint");
    if show_unit {
        SharedString::from(format!("Reset to default ({default} {unit})"))
    } else {
        SharedString::from(format!("Reset to default ({default})"))
    }
}

/// Returns what a chip of `value` says: on or off for true or false, and the
/// value's text else.
fn describe_value(value: &Value) -> SharedString {
    match value {
        Value::Bool(true) => "on".into(),
        Value::Bool(false) => "off".into(),
        other => write_setting_text(other).into(),
    }
}

/// Returns a setting's line in a group: `label` at its left, an optional
/// inline reset button, then `control` at the right of its room, `width` wide,
/// so that the controls of all lines end at one edge.
fn render_setting_line(
    label: impl Into<SharedString>,
    reset: Option<AnyElement>,
    (control, width): (AnyElement, f32),
) -> Div {
    div()
        .h(px(ROW_HEIGHT))
        .px_3()
        .flex()
        .items_center()
        .gap_2()
        .child(div().flex_1().min_w_0().truncate().child(label.into()))
        .children(reset)
        .child(
            div()
                .flex_none()
                .w(px(width))
                .flex()
                .justify_end()
                .child(control),
        )
}

/// Returns `lines` in a white group with rounded corners and a hairline
/// between two lines, under the group's name, `group`.
fn render_group_box(group: &'static str, lines: Vec<AnyElement>) -> impl IntoElement {
    let last = lines.len().saturating_sub(1);
    let lines = lines.into_iter().enumerate().map(|(place, line)| {
        div()
            .when(place < last, |line| {
                line.border_b_1().border_color(rgba(theme::HAIRLINE))
            })
            .child(line)
    });
    div()
        .flex()
        .flex_col()
        .gap_1p5()
        .child(
            div()
                .px_2p5()
                .text_size(theme::TEXT_SIZE)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(rgb(theme::INK_SECONDARY))
                .child(group),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .border_1()
                .border_color(transparent_black())
                .child(render_smooth_ground(SmoothLook {
                    radius: px(GROUP_RADIUS),
                    fill: Some(rgb(theme::GROUND)),
                    border: Some((px(1.0), rgba(theme::HAIRLINE))),
                }))
                .children(lines),
        )
}

/// What edits a row's setting.
enum Control {
    /// A field of text, showing its effective default while empty.
    Field(Entity<TextField>),
    /// A boolean switch toggle, with the explicit value stored in the file and
    /// the effective default state when unset.
    Switch {
        /// Explicit boolean in the file, or None when using the default.
        value: Option<bool>,
        /// Effective default boolean state when unset.
        default: bool,
    },
    /// A segmented control or model dropdown, with the file value and
    /// effective default text.
    Chips {
        /// The value stored in the file, if any.
        value: Option<Value>,
        /// Effective default choice label.
        default: String,
    },
    /// A dropdown of the files on disk that the catalog's parts give for
    /// the setting, with the file value and effective default label.
    Parts {
        /// The value that the settings file gives, if it gives one.
        value: Option<Value>,
        /// Effective default choice label, or empty when the path is required.
        default: String,
        /// The files on disk that can fill the setting.
        parts: Vec<FillChoice>,
    },
}

/// A setting's row on screen: its spec, its place in the file and what edits
/// it.
struct SettingRow {
    /// The setting.
    spec: &'static SettingSpec,
    /// Where it lies: in the settings file or in a model's entry.
    place: SettingPlace,
    /// What edits it.
    control: Control,
}

/// The Settings window's view.
pub struct SettingsWindow {
    /// The settings file, with the models file beside it.
    path: PathBuf,
    /// The page that shows.
    page: SettingsPage,
    /// The rows of the page; on the Models page, those of the chosen model.
    rows: Vec<SettingRow>,
    /// The entries of the models file's list, as last read.
    models: Vec<ModelEntry>,
    /// The entry that the Models page shows, by its place in the list.
    chosen_model: usize,
    /// The keys that the chosen model's status gave when its rows were
    /// built; None while the server did not serve it.
    served_keys: Option<Vec<String>>,
    /// Why the file could not be read or a setting saved, if it could not.
    trouble: Option<String>,
    /// The window's own focus, which a click outside the fields takes, so
    /// that a field's editing ends.
    focus: FocusHandle,
    /// The app's main window, which restarts the server and knows the models
    /// that it serves.
    main: WeakEntity<MainWindow>,
    /// The subscriptions to the editing of the page's fields.
    fields: Vec<Subscription>,
    /// The subscription to the main window's changes, which may change the
    /// served models.
    _main_changes: Option<Subscription>,
    /// The Clients page's choices for a new Codex home, once it showed.
    codex: Option<CodexChoice>,
    /// The catalog's models whose parts lie in the models folder, as last
    /// read.
    servable: Vec<Servable>,
    /// The checkpoint's folder of the model whose Serve switch a first click
    /// armed: its entry holds settings of its own.
    serve_armed: Option<PathBuf>,
    /// The name of the dropdown whose list is open, if one is.
    open_dropdown: Option<String>,
}

/// Returns the action that opens the dropdown named `key`, and closes any
/// other.
fn open_dropdown(key: String) -> DropdownAction<SettingsWindow> {
    Rc::new(move |view, cx| {
        view.open_dropdown = Some(key.clone());
        cx.notify();
    })
}

/// Returns the action that closes the open dropdown.
fn close_dropdowns() -> DropdownAction<SettingsWindow> {
    Rc::new(|view, cx| {
        view.open_dropdown = None;
        cx.notify();
    })
}

impl SettingsWindow {
    /// Returns the window's view of the settings file at `path`, in `window`,
    /// on its first page. Its Restart server asks `main`, the app's main
    /// window.
    pub fn new(
        path: PathBuf,
        main: WeakEntity<MainWindow>,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> Self {
        let main_changes = main.upgrade().map(|main| {
            cx.observe_in(&main, window, |view, _, window, cx| {
                view.follow_served_models(window, cx);
            })
        });
        let view = SettingsWindow {
            path,
            page: PAGES[0],
            rows: Vec::new(),
            models: Vec::new(),
            chosen_model: 0,
            served_keys: None,
            trouble: None,
            focus: cx.focus_handle(),
            main,
            fields: Vec::new(),
            _main_changes: main_changes,
            codex: None,
            servable: Vec::new(),
            serve_armed: None,
            open_dropdown: None,
        };
        // The rows read the main window, which may be opening this one and
        // cannot be read until it is done: build them once it is.
        cx.defer_in(window, |view, window, cx| view.build_rows(window, cx));
        view
    }

    /// Returns the status of the served model whose folder is `folder`, if
    /// the server serves it.
    fn find_served(&self, folder: &str, cx: &App) -> Option<ServedModel> {
        let main = self.main.upgrade()?;
        let served = main.read(cx).list_served_models();
        models_page::find_served_model(served, folder).cloned()
    }

    /// Returns the files on disk that can fill `key` in the entry of the
    /// catalog's model whose checkpoint's folder is `folder`: none when the
    /// catalog names no such model on disk.
    fn list_fill_choices(&self, folder: &str, key: &str, cx: &App) -> Vec<FillChoice> {
        let full = expand_home(folder);
        let Some(model) = self.servable.iter().find(|model| model.folder == full) else {
            return Vec::new();
        };
        let models = self
            .main
            .upgrade()
            .and_then(|main| main.read(cx).find_models_folder());
        match (read_catalog(), models) {
            (Ok(catalog), Some(models)) => {
                serving::list_fill_choices(&catalog, &models, (&model.name, key))
            }
            _ => Vec::new(),
        }
    }

    /// Returns the dropdown of the row at `index`, whose setting a part's file
    /// fills: the concrete default first (when the setting is optional), then
    /// `parts`, the files on disk that can fill it; then the file that the
    /// settings file gives, `value`, when it is none of them; and last a
    /// choice that opens the Mac's chooser for another file.
    fn render_part_dropdown(
        &self,
        index: usize,
        (value, default, parts): (&Option<Value>, &str, &[FillChoice]),
        cx: &mut Context<SettingsWindow>,
    ) -> AnyElement {
        let key = format!("settings-row-{index}");
        let open = self.open_dropdown.as_deref() == Some(key.as_str());
        let has_default = self
            .rows
            .get(index)
            .is_some_and(|row| row.spec.takes_default());
        let mut labels: Vec<SharedString> = Vec::new();
        let mut values: Vec<Option<Value>> = Vec::new();
        if has_default {
            let label = if default.is_empty() { "None" } else { default };
            labels.push(SharedString::from(label.to_string()));
            values.push(None);
        }
        let parts_offset = labels.len();
        for part in parts {
            labels.push(part.name.clone().into());
            values.push(Some(Value::String(part.path.display().to_string())));
        }
        let given = value.as_ref().and_then(Value::as_str).map(expand_home);
        let place = match &given {
            None => 0,
            Some(given) => match parts.iter().position(|part| &part.path == given) {
                Some(place) => place + parts_offset,
                None => {
                    // A file of the user's own shows by its name.
                    let name = given.file_name().unwrap_or(given.as_os_str());
                    labels.push(name.to_string_lossy().into_owned().into());
                    values.push(value.clone());
                    labels.len() - 1
                }
            },
        };
        let choose = labels.len();
        labels.push(CHOOSE_FILE.into());
        let pick_kind = match self.rows.get(index).map(|row| row.spec.kind) {
            Some(SettingKind::Path(pick)) => pick,
            _ => PathPick::File,
        };
        let actions = DropdownActions {
            open: open_dropdown(key.clone()),
            close: close_dropdowns(),
            pick: Rc::new(move |view: &mut SettingsWindow, place, cx| {
                view.open_dropdown = None;
                if place == choose {
                    view.choose_path(index, pick_kind, cx);
                } else if let Some(choice) = values.get(place) {
                    view.save_choice(index, choice.clone(), cx);
                }
            }),
        };
        let title = self.rows.get(index).map_or("", |row| row.spec.label);
        // A part's dropdown stands for a path, as wide as a path's field.
        let width = SettingKind::Path(pick_kind).find_control_width();
        render_dropdown((&key, title), (&labels, place), width, open, actions, cx)
    }

    /// Returns the catalog's models whose parts lie in the models folder that
    /// the main window found.
    fn list_servable(&self, cx: &App) -> Vec<Servable> {
        let folder = self
            .main
            .upgrade()
            .and_then(|main| main.read(cx).find_models_folder());
        match (read_catalog(), folder) {
            (Ok(catalog), Some(folder)) => serving::list_servable(&catalog, &folder),
            _ => Vec::new(),
        }
    }

    /// Returns the catalog's models on disk that the settings file does not
    /// serve: the Models page lists them after the file's entries.
    fn list_unserved(&self) -> Vec<&Servable> {
        self.servable
            .iter()
            .filter(|model| {
                let served = |entry: &ModelEntry| expand_home(&entry.folder) == model.folder;
                !self.models.iter().any(served)
            })
            .collect()
    }

    /// Returns the place, in the Models page's list, of the model whose
    /// checkpoint's folder is `folder`.
    fn find_model_place(&self, folder: &Path) -> Option<usize> {
        let entry = self
            .models
            .iter()
            .position(|entry| expand_home(&entry.folder) == folder);
        let unserved = || {
            let unserved = self.list_unserved();
            let at = unserved.iter().position(|model| model.folder == folder)?;
            Some(self.models.len() + at)
        };
        entry.or_else(unserved)
    }

    /// Serves the chosen model, or stops serving it, as its Serve switch
    /// asks: adds the catalog's entry of a model that the file does not
    /// serve, or removes the chosen entry. An entry that holds settings of its
    /// own goes only at a second click; the first arms the switch.
    fn switch_serve(&mut self, window: &mut Window, cx: &mut Context<SettingsWindow>) {
        hide_tooltip(cx);
        let changed = match self.models.get(self.chosen_model) {
            Some(entry) => {
                let folder = expand_home(&entry.folder);
                let settings = read_settings_file(&self.path).unwrap_or_default();
                let servable = self.servable.iter().find(|model| model.folder == folder);
                let own = serving::find_entry(&settings, &folder).is_none_or(|index| {
                    serving::holds_own_settings(&settings["models"][index], servable)
                });
                if own && self.serve_armed.as_ref() != Some(&folder) {
                    self.serve_armed = Some(folder);
                    cx.notify();
                    return;
                }
                serving::remove_entry(&self.path, &folder).map(|()| folder)
            }
            None => {
                let unserved = self.list_unserved();
                let Some(model) = unserved.get(self.chosen_model - self.models.len()) else {
                    return;
                };
                let folder = model.folder.clone();
                let entry = model.entry.clone();
                entry.and_then(|entry| serving::add_entry(&self.path, entry).map(|()| folder))
            }
        };
        self.serve_armed = None;
        match changed {
            Ok(folder) => {
                // The model keeps its place in the eyes: choose it again in
                // the list as it is now.
                let settings = read_settings_file(&self.path).unwrap_or_default();
                self.models = models_page::list_model_entries(&settings);
                if let Some(place) = self.find_model_place(&folder) {
                    self.chosen_model = place;
                }
                self.build_rows(window, cx);
            }
            Err(why) => self.trouble = Some(format!("Serve: {why}")),
        }
        cx.notify();
    }

    /// Builds the rows of the page that shows, from the settings file as it
    /// is now. On the Models page, they are the chosen model's: those of the
    /// keys that its entry takes.
    fn build_rows(&mut self, window: &mut Window, cx: &mut Context<SettingsWindow>) {
        let settings = match read_settings_file(&self.path) {
            Ok(settings) => {
                self.trouble = None;
                settings
            }
            Err(trouble) => {
                self.trouble = Some(trouble);
                Map::new()
            }
        };
        self.rows.clear();
        self.fields.clear();
        self.models = models_page::list_model_entries(&settings);
        self.servable = self.list_servable(cx);
        self.served_keys = None;
        if self.page == SettingsPage::Clients {
            let file = clients_page::find_clients_file(&self.path);
            let user_home = std::env::var_os("HOME").map(PathBuf::from);
            let codex = self
                .codex
                .get_or_insert_with(|| CodexChoice::new(file, user_home, window, cx));
            codex.read_server(&self.path);
            // The home's config.toml may have changed outside the app.
            codex.read_home();
        }
        let (place, values, shown, served_model) = match self.page {
            SettingsPage::Models => {
                let count = self.models.len() + self.list_unserved().len();
                let Some(last) = count.checked_sub(1) else {
                    return;
                };
                self.chosen_model = self.chosen_model.min(last);
                // A model that the file does not serve has no settings yet.
                let index = self.chosen_model;
                let Some(entry) = self.models.get(index) else {
                    return;
                };
                let folder = entry.folder.clone();
                let entry = settings
                    .get("models")
                    .and_then(|models| models.get(index))
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let served = self.find_served(&folder, cx);
                self.served_keys = served.as_ref().map(|served| served.settings.clone());
                let shown = models_page::list_shown_keys(&entry, served.as_ref());
                (
                    SettingPlace::Model { index, folder },
                    entry,
                    Some(shown),
                    served,
                )
            }
            SettingsPage::Server | SettingsPage::Tools | SettingsPage::Clients => {
                (SettingPlace::Root, settings.clone(), None, None)
            }
        };
        let specs = self.page.list_settings().iter().filter(|spec| {
            shown
                .as_ref()
                .is_none_or(|shown| shown.iter().any(|key| key == spec.key))
        });
        for spec in specs {
            let value = values.get(spec.key);
            let default_text = match &place {
                SettingPlace::Model { folder, .. } => models_page::resolve_model_default(
                    spec,
                    folder,
                    &values,
                    &settings,
                    served_model.as_ref(),
                ),
                SettingPlace::Root => spec.default.to_string(),
            };
            // A path that the catalog's parts fill is chosen from them.
            let parts = match (&place, spec.kind) {
                (SettingPlace::Model { folder, .. }, SettingKind::Path(_)) => {
                    self.list_fill_choices(folder, spec.key, cx)
                }
                _ => Vec::new(),
            };
            let control = if let SettingKind::Switch { default_on } = spec.kind {
                let default = match &place {
                    SettingPlace::Model { .. } => {
                        models_page::resolve_model_switch_default(spec.key, &settings)
                    }
                    SettingPlace::Root => default_on,
                };
                Control::Switch {
                    value: value.and_then(Value::as_bool),
                    default,
                }
            } else if spec.kind.takes_chips() {
                Control::Chips {
                    value: value.cloned(),
                    default: default_text,
                }
            } else if !parts.is_empty() {
                Control::Parts {
                    value: value.cloned(),
                    default: default_text,
                    parts,
                }
            } else {
                Control::Field(self.make_field(spec, value, &default_text, window, cx))
            };
            let place = place.clone();
            self.rows.push(SettingRow {
                spec,
                place,
                control,
            });
        }
    }

    /// Returns the field of the row at the end of the rows, which edits
    /// `spec`'s setting, now `value`, showing `default` when unset, and saves
    /// it when its editing ends.
    fn make_field(
        &mut self,
        spec: &'static SettingSpec,
        value: Option<&Value>,
        default: &str,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> Entity<TextField> {
        let text = value.map(write_setting_text).unwrap_or_default();
        let reset_tip = format_reset_tip(default, spec.unit);
        let field = cx.new(|cx| {
            let field = TextField::new(&text, default, window, cx).with_unit(spec.unit);
            // A set field can go back to the server's default.
            let field = if spec.takes_default() {
                field.clearable().with_clear_tip(reset_tip)
            } else {
                field
            };
            match spec.kind {
                SettingKind::Path(pick) => field.monospaced().choosing(pick),
                SettingKind::Port
                | SettingKind::Number { .. }
                | SettingKind::CountOrOff { .. }
                | SettingKind::Positive
                | SettingKind::Seconds
                | SettingKind::Size => field.right_aligned(),
                SettingKind::Text
                | SettingKind::Host
                | SettingKind::Switch { .. }
                | SettingKind::Choice { .. }
                | SettingKind::DecisionModel { .. }
                | SettingKind::DraftLimit => field,
            }
        });
        let index = self.rows.len();
        self.fields.push(
            cx.subscribe(&field, move |view, field, event, cx| match event {
                TextFieldEvent::Committed(text) => view.save_field(index, &field, text, cx),
                TextFieldEvent::Changed(_) => {}
            }),
        );
        field
    }

    /// Builds the chosen model's rows again when the server begins or stops
    /// serving it, or names other keys for it, while no field is being
    /// edited.
    fn follow_served_models(&mut self, window: &mut Window, cx: &mut Context<SettingsWindow>) {
        cx.notify();
        if self.page != SettingsPage::Models {
            return;
        }
        let Some(entry) = self.models.get(self.chosen_model) else {
            return;
        };
        let served = self.find_served(&entry.folder, cx);
        let keys = served.map(|served| served.settings);
        let editing = self.rows.iter().any(|row| match &row.control {
            Control::Field(field) => field.focus_handle(cx).is_focused(window),
            Control::Switch { .. } | Control::Chips { .. } | Control::Parts { .. } => false,
        });
        if keys != self.served_keys && !editing {
            self.build_rows(window, cx);
        }
    }

    /// Shows `page`, with its rows from the settings file as it is now and its
    /// name as the window's title.
    fn show_page(
        &mut self,
        page: SettingsPage,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) {
        if page == self.page {
            return;
        }
        hide_tooltip(cx);
        self.page = page;
        self.serve_armed = None;
        self.open_dropdown = None;
        window.set_window_title(page.name());
        self.build_rows(window, cx);
        cx.notify();
    }

    /// Shows the settings of the model at `index` in the models list.
    fn choose_model(
        &mut self,
        index: usize,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) {
        if index == self.chosen_model {
            return;
        }
        hide_tooltip(cx);
        self.chosen_model = index;
        self.serve_armed = None;
        self.build_rows(window, cx);
        cx.notify();
    }

    /// Saves `value`, or removes the key when it is None, as the setting of
    /// the row at `index`; on the Models page, reads the models' names again.
    fn save_row(&mut self, index: usize, value: Option<Value>) -> Result<(), String> {
        let row = &self.rows[index];
        save_setting(&self.path, &row.place, row.spec.key, value)?;
        if let SettingPlace::Model { .. } = row.place {
            let settings = read_settings_file(&self.path)?;
            self.models = models_page::list_model_entries(&settings);
        }
        Ok(())
    }

    /// Saves the text of the field of the row at `index`, `text`, when it
    /// reads right, and marks the field wrong when it does not.
    fn save_field(
        &mut self,
        index: usize,
        field: &Entity<TextField>,
        text: &str,
        cx: &mut Context<SettingsWindow>,
    ) {
        let Some(row) = self.rows.get(index) else {
            return;
        };
        let spec = row.spec;
        let saved =
            read_setting_text(spec.kind, text).and_then(|value| self.save_row(index, value));
        let wrong = match saved {
            Ok(()) => {
                self.trouble = None;
                false
            }
            Err(why) => {
                self.trouble = Some(format!("{}: {why}", spec.label));
                true
            }
        };
        field.update(cx, |field, cx| field.mark_wrong(wrong, cx));
        cx.notify();
    }

    /// Saves `choice`, chosen from the chips or dropdown of the row at
    /// `index`, as its setting; None leaves the server's default.
    fn save_choice(
        &mut self,
        index: usize,
        choice: Option<Value>,
        cx: &mut Context<SettingsWindow>,
    ) {
        let spec = self.rows[index].spec;
        match self.save_row(index, choice.clone()) {
            Ok(()) => {
                self.trouble = None;
                let control = &mut self.rows[index].control;
                match control {
                    Control::Parts { value, .. } => *value = choice,
                    Control::Chips { value, .. } => *value = choice,
                    Control::Switch { value, .. } => *value = choice.and_then(|v| v.as_bool()),
                    Control::Field(_) => {}
                }
            }
            Err(why) => self.trouble = Some(format!("{}: {why}", spec.label)),
        }
        cx.notify();
    }

    /// Toggles the boolean switch of the row at `index`: writes the new value
    /// when it differs from the default, or removes the key when toggling back
    /// to the default.
    fn toggle_switch(&mut self, index: usize, cx: &mut Context<SettingsWindow>) {
        let Some(Control::Switch { value, default }) = self.rows.get(index).map(|row| &row.control)
        else {
            return;
        };
        let effective = value.unwrap_or(*default);
        let next = !effective;
        let stored = (next != *default).then_some(Value::Bool(next));
        self.save_choice(index, stored, cx);
    }

    /// Resets the single setting at `index` back to its default by removing
    /// its key from the JSON file.
    fn reset_row(&mut self, index: usize, cx: &mut Context<SettingsWindow>) {
        hide_tooltip(cx);
        self.save_choice(index, None, cx);
    }

    /// Returns whether any bulk-resettable setting on the current page holds
    /// an explicit value in the JSON file.
    fn has_resettable_overrides(&self, cx: &App) -> bool {
        self.rows
            .iter()
            .filter(|row| row.spec.bulk_resettable())
            .any(|row| match &row.control {
                Control::Field(field) => field.read(cx).holds_text(),
                Control::Switch { value, .. } => value.is_some(),
                Control::Chips { value, .. } => value.is_some(),
                Control::Parts { value, .. } => value.is_some(),
            })
    }

    /// Resets every bulk-resettable setting on the current page (or chosen
    /// model entry) back to its default in one atomic file save.
    fn reset_page_to_defaults(&mut self, window: &mut Window, cx: &mut Context<SettingsWindow>) {
        let Some(place) = self.rows.first().map(|row| row.place.clone()) else {
            return;
        };
        let keys: Vec<&'static str> = self
            .rows
            .iter()
            .filter(|row| row.spec.bulk_resettable())
            .map(|row| row.spec.key)
            .collect();
        if keys.is_empty() {
            return;
        }
        hide_tooltip(cx);
        match reset_settings(&self.path, &place, &keys) {
            Ok(()) => {
                self.trouble = None;
                self.open_dropdown = None;
                self.build_rows(window, cx);
            }
            Err(why) => self.trouble = Some(format!("Reset to defaults: {why}")),
        }
        cx.notify();
    }

    /// Returns a subtle inline "Reset" button shown left of a customized
    /// segmented control or optional dropdown.
    fn render_row_reset(
        &self,
        index: usize,
        tip: SharedString,
        cx: &mut Context<SettingsWindow>,
    ) -> AnyElement {
        div()
            .id(("settings-reset-row", index))
            .flex_none()
            .px_1p5()
            .py_0p5()
            .rounded(px(ROW_RESET_RADIUS))
            .text_size(theme::SMALL_TEXT_SIZE)
            .text_color(rgb(theme::INK_TERTIARY))
            .hover(|button| button.bg(rgba(theme::WELL)).text_color(rgb(theme::INK)))
            .cursor_pointer()
            .on_hover(show_on_hover(tip))
            .child("Reset")
            .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                view.reset_row(index, cx);
            }))
            .into_any_element()
    }

    /// Returns the choices of the row at `index`, whose setting is of `kind`
    /// and whose value in the file is `chosen`: a dropdown of models, else a
    /// segmented control showing the concrete values.
    fn render_choices(
        &self,
        index: usize,
        (kind, chosen, default): (SettingKind, &Option<Value>, &str),
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> AnyElement {
        if let SettingKind::DecisionModel { none } = kind {
            let chosen_id = chosen.as_ref().and_then(Value::as_str).map(String::from);
            let served = match self.main.upgrade() {
                Some(main) => list_model_choices(main.read(cx).list_served_models(), &chosen_id),
                None => list_model_choices(&[], &chosen_id),
            };
            let choices = served
                .into_iter()
                .map(|choice| match choice {
                    Some(id) => (SharedString::from(id.clone()), Some(Value::String(id))),
                    None => (SharedString::from(none), None),
                })
                .collect();
            let width = kind.find_control_width();
            return self.render_model_dropdown(index, (choices, chosen), width, cx);
        }
        if let SettingKind::DraftLimit = kind {
            let max = match self.rows.get(index).map(|row| &row.place) {
                Some(SettingPlace::Model { folder, .. }) => models_page::resolve_model_max_drafts(
                    folder,
                    self.find_served(folder, cx).as_ref(),
                ),
                _ => MOST_PROPOSALS as usize,
            };
            let choices = list_draft_choices(max, chosen);
            let width = kind.find_control_width();
            return self.render_model_dropdown(index, (choices, chosen), width, cx);
        }
        let (choices, active) = match kind {
            SettingKind::Choice { values } => list_value_choices(values, default, chosen),
            _ => (Vec::new(), None),
        };
        let look = SegmentedLook { chosen: active };
        let labels: Vec<SharedString> = choices.iter().map(|(label, _)| label.clone()).collect();
        let values: Vec<Option<Value>> = choices.into_iter().map(|(_, choice)| choice).collect();
        let pick: SegmentPick<SettingsWindow> = Rc::new(move |view, place, _, cx| {
            if let Some(choice) = values.get(place) {
                view.save_choice(index, choice.clone(), cx);
            }
        });
        let key = format!("choice-{index}");
        div()
            .flex()
            .justify_end()
            .child(render_segmented(&key, &labels, look, pick, (window, cx)))
            .into_any_element()
    }

    /// Returns the dropdown of the row at `index`, `width` wide, which names
    /// a served model: `choices`, each with what it says and its value, the
    /// one that the file gives, `chosen`, showing.
    fn render_model_dropdown(
        &self,
        index: usize,
        (choices, chosen): (Vec<(SharedString, Option<Value>)>, &Option<Value>),
        width: f32,
        cx: &mut Context<SettingsWindow>,
    ) -> AnyElement {
        let key = format!("settings-row-{index}");
        let open = self.open_dropdown.as_deref() == Some(key.as_str());
        let place = choices
            .iter()
            .position(|(_, value)| value == chosen)
            .unwrap_or_default();
        let (labels, values): (Vec<SharedString>, Vec<Option<Value>>) = choices.into_iter().unzip();
        let actions = DropdownActions {
            open: open_dropdown(key.clone()),
            close: close_dropdowns(),
            pick: Rc::new(move |view: &mut SettingsWindow, place, cx| {
                view.open_dropdown = None;
                view.save_choice(index, values[place].clone(), cx);
            }),
        };
        let title = self.rows.get(index).map_or("", |row| row.spec.label);
        render_dropdown((&key, title), (&labels, place), width, open, actions, cx)
    }

    /// Returns the rows of `group`, in a white group of rows.
    fn render_group(
        &self,
        group: &'static str,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> impl IntoElement {
        let indexes: Vec<usize> = (0..self.rows.len())
            .filter(|&index| self.rows[index].spec.group == group)
            .collect();
        let mut lines: Vec<AnyElement> = Vec::new();
        for &index in &indexes {
            let row = &self.rows[index];
            let (control, reset) = match &row.control {
                Control::Field(field) => (field.clone().into_any_element(), None),
                Control::Switch { value, default } => {
                    let on = value.unwrap_or(*default);
                    let default_label = if *default { "on" } else { "off" };
                    let (switch_key, switch_tip) = match &row.place {
                        SettingPlace::Root => (
                            format!("settings-switch-root-{}", row.spec.key),
                            format!("Default: {default_label}"),
                        ),
                        SettingPlace::Model { folder, .. } => {
                            let tip = if row.spec.key == "snapshot_prefill" {
                                format!("Default: {default_label} (from Server)")
                            } else {
                                format!("Default: {default_label}")
                            };
                            (
                                format!("settings-switch-model-{folder}-{}", row.spec.key),
                                tip,
                            )
                        }
                    };
                    let switch =
                        render_switch(&switch_key, SwitchLook { on, armed: false }, window, cx)
                            .cursor_pointer()
                            .on_hover(show_on_hover(switch_tip))
                            .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                                view.toggle_switch(index, cx);
                            }))
                            .into_any_element();
                    (switch, None)
                }
                Control::Chips { value, default } => {
                    let control = self.render_choices(
                        index,
                        (row.spec.kind, value, default.as_str()),
                        window,
                        cx,
                    );
                    let reset = (row.spec.takes_default() && value.is_some()).then(|| {
                        self.render_row_reset(index, format_reset_tip(default, row.spec.unit), cx)
                    });
                    (control, reset)
                }
                Control::Parts {
                    value,
                    default,
                    parts,
                } => {
                    let control =
                        self.render_part_dropdown(index, (value, default.as_str(), parts), cx);
                    let reset = (row.spec.takes_default() && value.is_some()).then(|| {
                        self.render_row_reset(index, format_reset_tip(default, row.spec.unit), cx)
                    });
                    (control, reset)
                }
            };
            let width = row.spec.kind.find_control_width();
            lines.push(
                render_setting_line(row.spec.label, reset, (control, width)).into_any_element(),
            );
        }
        render_group_box(group, lines)
    }

    /// Asks for what the part dropdown of the row at `index` takes, `pick`,
    /// in the Mac's own chooser, and saves the path that it gives as the
    /// dropdown's choice.
    fn choose_path(&mut self, index: usize, pick: PathPick, cx: &mut Context<SettingsWindow>) {
        let options = PathPromptOptions {
            files: pick == PathPick::File,
            directories: pick == PathPick::Folder,
            multiple: false,
            prompt: Some("Choose".into()),
        };
        let chosen = cx.prompt_for_paths(options);
        cx.spawn(async move |view, cx| {
            let Ok(Ok(Some(paths))) = chosen.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let text = path.display().to_string();
            let _ = view.update(cx, |view, cx| {
                view.save_choice(index, Some(Value::String(text)), cx);
            });
        })
        .detach();
    }

    /// Returns the groups of the page's rows, in their order, with the
    /// trouble, if any, above them.
    fn render_groups(
        &self,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> Vec<AnyElement> {
        let mut groups: Vec<&'static str> = Vec::new();
        for row in &self.rows {
            if !groups.contains(&row.spec.group) {
                groups.push(row.spec.group);
            }
        }
        let trouble = self.trouble.as_ref().map(|trouble| {
            div()
                .px_2p5()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::DANGER))
                .child(SharedString::from(trouble.clone()))
                .into_any_element()
        });
        let mut shown: Vec<AnyElement> = trouble.into_iter().collect();
        for group in groups {
            shown.push(self.render_group(group, window, cx).into_any_element());
        }
        shown
    }

    /// Returns the Models page's list: the models file's models, each with
    /// its dot in its color, its name and what it does; then the catalog's
    /// models on disk that the file does not serve, each with a ring and "not
    /// served". The chosen one is in the accent.
    fn render_model_list(&self, cx: &mut Context<SettingsWindow>) -> impl IntoElement {
        let served: Vec<ServedModel> = self
            .main
            .upgrade()
            .map(|main| main.read(cx).list_served_models().to_vec())
            .unwrap_or_default();
        let answered = !served.is_empty();
        let ground = theme::PANEL;
        let picked_ground = lay_over(theme::ACCENT_TINT, ground);
        let looks = (
            ChoiceLook {
                ground,
                outline: ground,
                ink: theme::INK,
            },
            ChoiceLook {
                ground: picked_ground,
                outline: picked_ground,
                ink: theme::ACCENT,
            },
        );
        // Each model's name, what it does, and its dot's color; none for a
        // ring.
        let mut items: Vec<(SharedString, &'static str, Option<u32>)> = Vec::new();
        for (index, entry) in self.models.iter().enumerate() {
            let model = models_page::find_served_model(&served, &entry.folder);
            let note = match model {
                Some(model) => describe_model(&model.status),
                None if answered => "served at the next start",
                None => "",
            };
            let color = theme::model_color(index);
            items.push((entry.name(model).into(), note, Some(color)));
        }
        for model in self.list_unserved() {
            items.push((model.name.clone().into(), "not served", None));
        }
        let scroll = keep_scroll_handle("settings-models", cx);
        let rows = items
            .into_iter()
            .enumerate()
            .map(|(index, (name, note, color))| {
                let dot = div().flex_none().size(theme::DOT_SIZE).rounded_full();
                let dot = match color {
                    Some(color) => dot.bg(rgb(color)),
                    None => dot.border_1().border_color(rgb(theme::INK_TERTIARY)),
                };
                let row = div()
                    .id(("settings-model", index))
                    .h(px(MODEL_ROW_HEIGHT))
                    .px_2p5()
                    .flex()
                    .items_center()
                    .gap_2()
                    .rounded(px(MODEL_ROW_RADIUS))
                    .child(dot)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .child(div().truncate().font_weight(FontWeight::MEDIUM).child(name))
                            .when(!note.is_empty(), |text| {
                                text.child(
                                    div()
                                        .text_size(theme::SMALL_TEXT_SIZE)
                                        .text_color(rgb(theme::INK_TERTIARY))
                                        .child(note),
                                )
                            }),
                    )
                    .on_click(cx.listener(move |view, _: &ClickEvent, window, cx| {
                        view.choose_model(index, window, cx);
                    }));
                show_choice(
                    row,
                    ("chosen-settings-model", index),
                    index == self.chosen_model,
                    looks,
                )
            });
        div()
            .id("settings-models")
            .flex_none()
            .w(px(MODEL_LIST_WIDTH))
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .pr(theme::GAP)
            .flex()
            .flex_col()
            .gap_0p5()
            .children(rows)
            .child(render_scroll_bar("settings-models", &scroll, theme::GAP))
    }

    /// Returns the chosen model's heading: its name over its checkpoint's
    /// folder, and its Serve switch, on while the models file serves it.
    fn render_model_heading(
        &self,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> Option<impl IntoElement> {
        let (name, folder, on) = match self.models.get(self.chosen_model) {
            Some(entry) => {
                let served = self.find_served(&entry.folder, cx);
                (entry.name(served.as_ref()), entry.folder.clone(), true)
            }
            None => {
                let unserved = self.list_unserved();
                let model = unserved.get(self.chosen_model - self.models.len())?;
                (
                    model.name.clone(),
                    model.folder.display().to_string(),
                    false,
                )
            }
        };
        let full = expand_home(&folder);
        let armed = self.serve_armed.as_ref() == Some(&full);
        let tip = match (armed, on) {
            (true, _) => "Click again to remove its entry, with its own settings",
            (false, true) => "Stop serving it: its entry leaves the models file",
            (false, false) => "Serve it: its entry joins the models file",
        };
        let switch = render_switch("settings-serve", SwitchLook { on, armed }, window, cx)
            .on_hover(show_on_hover(tip))
            .on_click(cx.listener(|view, _: &ClickEvent, window, cx| {
                view.switch_serve(window, cx);
            }));
        let label = if armed { theme::DANGER } else { theme::INK };
        Some(
            div()
                .px_2p5()
                .flex()
                .items_center()
                .gap_3()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap_0p5()
                        .child(
                            div()
                                .text_size(theme::NAME_SIZE)
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(SharedString::from(name)),
                        )
                        .child(
                            div()
                                .truncate()
                                .font_family(theme::CODE_FONT)
                                .text_size(theme::SMALL_TEXT_SIZE)
                                .text_color(rgb(theme::INK_TERTIARY))
                                .child(SharedString::from(folder)),
                        ),
                )
                .child(
                    div()
                        .flex_none()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            div()
                                .text_size(theme::SMALL_TEXT_SIZE)
                                .text_color(rgb(label))
                                .child("Serve"),
                        )
                        .child(switch),
                ),
        )
    }

    /// Returns the toolbar: the title row with the page's name, and a button
    /// for each page, the one that shows in the accent.
    fn render_toolbar(&self, cx: &mut Context<SettingsWindow>) -> impl IntoElement {
        let ground = theme::GROUND;
        let shaded = lay_over(CHOSEN_PAGE_SHADE, ground);
        let looks = (
            ChoiceLook {
                ground,
                outline: ground,
                ink: theme::INK_SECONDARY,
            },
            ChoiceLook {
                ground: shaded,
                outline: shaded,
                ink: theme::ACCENT,
            },
        );
        let buttons = PAGES.iter().enumerate().map(|(index, &page)| {
            // The icon takes the button's ink, which fades when it is chosen.
            let icon = render_icon(page.find_icon(), ICON_SIZE);
            let button = div()
                .id(("settings-page", index))
                .w(px(PAGE_BUTTON_WIDTH))
                .h(px(PAGE_BUTTON_HEIGHT))
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(PAGE_LABEL_GAP))
                .rounded(px(PAGE_BUTTON_RADIUS))
                .text_size(px(PAGE_LABEL_SIZE))
                .line_height(px(PAGE_LABEL_LINE))
                .font_weight(FontWeight::MEDIUM)
                .child(icon)
                .child(page.name())
                .on_click(cx.listener(move |view, _: &ClickEvent, window, cx| {
                    view.show_page(page, window, cx);
                }));
            show_choice(
                button,
                ("chosen-settings-page", index),
                page == self.page,
                looks,
            )
        });
        div()
            .flex_none()
            .flex()
            .flex_col()
            .pb(px(TOOLBAR_FOOT))
            .bg(rgb(ground))
            .border_b_1()
            .border_color(rgba(theme::HAIRLINE))
            .child(
                div()
                    .h(px(TITLE_ROW_HEIGHT))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_size(px(TITLE_SIZE))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(self.page.name()),
            )
            .child(
                div()
                    .flex()
                    .justify_center()
                    .gap(px(PAGE_BUTTON_GAP))
                    .children(buttons),
            )
    }
}

impl Render for SettingsWindow {
    fn render(
        &mut self,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> impl IntoElement {
        let shown = PAGES
            .iter()
            .position(|&page| page == self.page)
            .unwrap_or_default();
        // Each page keeps its own scroll, under its own scroll bar.
        let key = SharedString::from(format!("settings-view-{shown}"));
        let scroll = keep_scroll_handle(key.clone(), cx);
        let column = div()
            .id(("settings-view", shown))
            .flex_1()
            .min_h_0()
            .min_w_0()
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .flex()
            .flex_col()
            .gap(theme::GAP)
            .p(theme::MARGIN);
        // The bar goes last, so that it draws over the page.
        let bar = render_scroll_bar(key, &scroll, theme::MARGIN);
        let page: AnyElement = match self.page {
            SettingsPage::Models if self.models.is_empty() && self.servable.is_empty() => fade_in(
                column.child(render_message("No models".into())).child(bar),
                ("settings-page-fade", shown),
            ),
            SettingsPage::Models => {
                let column = column
                    .children(self.render_model_heading(window, cx))
                    .children(self.render_groups(window, cx))
                    .child(bar);
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    // The list keeps its scroll bar in its own right
                    // padding, so the box adds none there. The box takes the
                    // list's width: Taffy would measure a list with a negative
                    // margin as no width.
                    .child(
                        div()
                            .flex_none()
                            .flex()
                            .pl(theme::MARGIN)
                            .py(theme::MARGIN)
                            .border_r_1()
                            .border_color(rgba(theme::HAIRLINE))
                            .child(self.render_model_list(cx)),
                    )
                    .child(fade_in(column, ("settings-model-fade", self.chosen_model)))
                    .into_any_element()
            }
            SettingsPage::Server | SettingsPage::Tools => fade_in(
                column.children(self.render_groups(window, cx)).child(bar),
                ("settings-page-fade", shown),
            ),
            SettingsPage::Clients => fade_in(
                column
                    .children(self.render_groups(window, cx))
                    .children(self.render_clients_page(window, cx))
                    .child(bar),
                ("settings-page-fade", shown),
            ),
        };
        let main = self.main.clone();
        let restart = render_card_button("restart", "Restart server", true).on_click(
            move |_: &ClickEvent, _, cx| {
                let _ = main.update(cx, |main, cx| main.restart_server(cx));
            },
        );
        let reset_defaults = self
            .rows
            .iter()
            .any(|row| row.spec.bulk_resettable())
            .then(|| {
                let active = self.has_resettable_overrides(cx);
                let tip = if !active {
                    "All settings here already use their defaults"
                } else {
                    match self.page {
                        SettingsPage::Server => {
                            "Reset Server settings to their defaults (keeps port and API key file)"
                        }
                        SettingsPage::Models => {
                            "Reset this model's settings to their defaults (keeps checkpoint files)"
                        }
                        SettingsPage::Tools => "Reset Tools settings to their defaults",
                        SettingsPage::Clients => "",
                    }
                };
                let mut button = render_card_button("reset-defaults", "Reset to defaults", false);
                if !tip.is_empty() {
                    button = button.on_hover(show_on_hover(tip));
                }
                if active {
                    button.cursor_pointer().on_click(cx.listener(
                        |view, _: &ClickEvent, window, cx| {
                            view.reset_page_to_defaults(window, cx);
                        },
                    ))
                } else {
                    button.opacity(theme::DISABLED_OPACITY)
                }
            });
        div()
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(theme::PANEL))
            .text_color(rgb(theme::INK))
            .text_size(theme::TEXT_SIZE)
            .child(self.render_toolbar(cx))
            .child(page)
            .child(
                div()
                    .h(theme::FOOTER_HEIGHT)
                    .flex_none()
                    .px(theme::MARGIN)
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_t_1()
                    .border_color(rgba(theme::HAIRLINE))
                    .bg(rgb(theme::GROUND))
                    .child(div().flex().items_center().children(reset_defaults))
                    .child(restart),
            )
            .child(render_pointer_watch())
            .children(render_tooltips(window, cx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_settings_text_reads_by_its_kind() {
        let gib = SettingKind::Number {
            least: LEAST_RESERVE_GIB,
            most: MOST_MEMORY_GIB,
            whole: false,
        };
        let tokens = SettingKind::Number {
            least: 1.0,
            most: MOST_TOKENS,
            whole: true,
        };
        assert_eq!(read_setting_text(gib, " 10 "), Ok(Some(Value::from(10))));
        assert_eq!(read_setting_text(gib, "10.5"), Ok(Some(Value::from(10.5))));
        assert_eq!(read_setting_text(gib, ""), Ok(None));
        assert!(read_setting_text(gib, "1").is_err(), "under the least");
        assert_eq!(
            read_setting_text(tokens, "8,192"),
            Ok(Some(Value::from(8192)))
        );
        assert!(read_setting_text(tokens, "1.5").is_err(), "not whole");
        assert_eq!(
            read_setting_text(SettingKind::Seconds, "0.5"),
            Ok(Some(Value::from(0.5)))
        );
        assert!(read_setting_text(SettingKind::Seconds, "0").is_err());
        assert_eq!(
            read_setting_text(SettingKind::Port, "8010"),
            Ok(Some(Value::from(8010)))
        );
        assert!(read_setting_text(SettingKind::Port, "").is_err());
        assert!(read_setting_text(SettingKind::Port, "70000").is_err());
        assert_eq!(
            read_setting_text(SettingKind::Host, "localhost"),
            Ok(Some(Value::from("localhost")))
        );
        assert!(read_setting_text(SettingKind::Host, "my-mac").is_err());
        assert_eq!(
            read_setting_text(SettingKind::Path(PathPick::Folder), "  "),
            Ok(None)
        );
        assert_eq!(write_setting_text(&Value::from("~/states")), "~/states");
        assert_eq!(write_setting_text(&Value::from(32)), "32");
    }

    #[test]
    fn a_models_text_reads_as_its_entry_takes_it() {
        let lookup = SettingKind::CountOrOff {
            least: 1.0,
            most: MOST_PROPOSALS,
        };
        assert_eq!(
            read_setting_text(lookup, "Off"),
            Ok(Some(Value::from("off")))
        );
        assert_eq!(read_setting_text(lookup, "4"), Ok(Some(Value::from(4))));
        assert!(read_setting_text(lookup, "16").is_err(), "past the most");
        assert!(read_setting_text(lookup, "2.5").is_err(), "not whole");
        assert_eq!(
            read_setting_text(SettingKind::Size, "1024 X 768"),
            Ok(Some(Value::from("1024x768")))
        );
        assert!(read_setting_text(SettingKind::Size, "1024").is_err());
        assert!(read_setting_text(SettingKind::Size, "0x768").is_err());
        assert_eq!(
            read_setting_text(SettingKind::Positive, "0.75"),
            Ok(Some(Value::from(0.75)))
        );
        assert!(read_setting_text(SettingKind::Positive, "0").is_err());
        assert_eq!(
            read_setting_text(SettingKind::Text, " a name "),
            Ok(Some(Value::from("a name")))
        );
        // A choice control lists only concrete values, highlights the default
        // when unset, and saves None when the default choice is picked.
        let (choices, active) = list_value_choices(&["\"fl2va\"", "\"ref2va\""], "fl2va", &None);
        let labels: Vec<&str> = choices.iter().map(|(label, _)| label.as_ref()).collect();
        assert_eq!(labels, ["fl2va", "ref2va"]);
        assert_eq!(active, Some(0));
        assert_eq!(choices[0].1, None);
        assert_eq!(choices[1].1, Some(Value::from("ref2va")));
        let other = Some(Value::from("other"));
        let (extra, extra_active) = list_value_choices(&["\"one\""], "one", &other);
        assert_eq!(extra.len(), 2);
        assert_eq!(extra_active, Some(1));
    }

    #[test]
    fn every_optional_setting_has_a_concrete_default() {
        for spec in server_page::SERVER_SETTINGS
            .iter()
            .chain(tools_page::TOOL_SETTINGS.iter())
        {
            if spec.takes_default() {
                assert!(
                    !spec.default.is_empty(),
                    "{} has no concrete default",
                    spec.key
                );
                assert_ne!(
                    spec.default, "default",
                    "{} must not use an opaque default label",
                    spec.key
                );
            }
        }
        for spec in &models_page::MODEL_SETTINGS {
            if spec.takes_default() && spec.key != "id" {
                assert!(
                    !spec.default.is_empty(),
                    "model setting {} has no concrete default",
                    spec.key
                );
                assert_ne!(
                    spec.default, "default",
                    "model setting {} must not use an opaque default label",
                    spec.key
                );
            }
        }
        assert_eq!(
            format_reset_tip("8192", "tok").as_ref(),
            "Reset to default (8192 tok)"
        );
        assert_eq!(
            format_reset_tip("off", "tok").as_ref(),
            "Reset to default (off)"
        );
        assert_eq!(
            format_reset_tip("Checkpoint", "").as_ref(),
            "Reset to default (Checkpoint)"
        );
        assert_eq!(format_reset_tip("", "").as_ref(), "Reset to default");
    }

    #[test]
    fn resetting_settings_clears_overrides_and_keeps_required_keys() {
        let folder = std::env::temp_dir().join(format!(
            "eremite-reset-settings-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(
            &path,
            r#"{"port": 8008, "api_key_file": "~/.eremite/key", "reserve": 16, "snapshot_prefill": true}"#,
        )
        .unwrap();
        std::fs::write(
            folder.join(MODELS_FILE),
            r#"{"models": [{"model": "/m/video", "dit": "/m/dit.st", "variant": "ref2va", "steps": 30, "fp8_kv": true}]}"#,
        )
        .unwrap();
        let server_keys: Vec<&str> = server_page::SERVER_SETTINGS
            .iter()
            .filter(|spec| spec.bulk_resettable())
            .map(|spec| spec.key)
            .collect();
        reset_settings(&path, &SettingPlace::Root, &server_keys).unwrap();
        let model_keys: Vec<&str> = models_page::MODEL_SETTINGS
            .iter()
            .filter(|spec| spec.bulk_resettable())
            .map(|spec| spec.key)
            .collect();
        reset_settings(
            &path,
            &SettingPlace::Model {
                index: 0,
                folder: "/m/video".into(),
            },
            &model_keys,
        )
        .unwrap();
        let saved = read_settings_file(&path).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(saved["port"], 8008);
        assert_eq!(saved["api_key_file"], "~/.eremite/key");
        assert!(saved.get("reserve").is_none());
        assert!(saved.get("snapshot_prefill").is_none());
        let entry = saved["models"][0].as_object().unwrap();
        assert_eq!(entry["model"], "/m/video");
        assert_eq!(entry["dit"], "/m/dit.st");
        assert_eq!(entry["variant"], "ref2va");
        assert!(entry.get("steps").is_none());
        assert!(entry.get("fp8_kv").is_none());
    }

    /// Toggling a switch writes an explicit boolean when differing from the
    /// default, removes the key when returning to the default, and respects
    /// inherited server defaults on the Models page.
    #[gpui::test]
    fn toggles_and_resets_use_concrete_defaults(cx: &mut gpui::TestAppContext) {
        let folder =
            std::env::temp_dir().join(format!("eremite-switch-reset-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, r#"{"port": 8008, "reserve": 16}"#).unwrap();
        std::fs::write(
            folder.join(MODELS_FILE),
            r#"{"models": [{"model": "/m/deepseek-v4.1-flash", "snapshot_prefill": false}]}"#,
        )
        .unwrap();
        let (view, cx) = cx.add_window_view(|window, cx| {
            let main = gpui::WeakEntity::new_invalid();
            SettingsWindow::new(path.clone(), main, window, cx)
        });
        cx.run_until_parked();
        // Server page shows concrete default placeholders and detects reserve override.
        let (reserve_placeholder, has_overrides, switch_index) = view.read_with(cx, |view, cx| {
            let reserve = view
                .rows
                .iter()
                .find(|row| row.spec.key == "reserve")
                .expect("reserve row");
            let placeholder = match &reserve.control {
                Control::Field(field) => field.read(cx).placeholder().to_string(),
                _ => panic!("reserve should be a field"),
            };
            let switch_index = view
                .rows
                .iter()
                .position(|row| row.spec.key == "snapshot_prefill")
                .expect("snapshot_prefill row");
            (placeholder, view.has_resettable_overrides(cx), switch_index)
        });
        assert_eq!(reserve_placeholder, "10");
        assert!(has_overrides);
        // Toggling snapshot_prefill ON writes true; toggling again removes it.
        view.update(cx, |view, cx| view.toggle_switch(switch_index, cx));
        assert_eq!(
            read_settings_file(&path).unwrap().get("snapshot_prefill"),
            Some(&Value::Bool(true))
        );
        // Switching to Models page inherits snapshot_prefill=true from server.json.
        view.update_in(cx, |view, window, cx| {
            view.show_page(SettingsPage::Models, window, cx)
        });
        cx.run_until_parked();
        let (model_switch_index, inherited_default, explicit_value) =
            view.read_with(cx, |view, _| {
                let index = view
                    .rows
                    .iter()
                    .position(|row| row.spec.key == "snapshot_prefill")
                    .expect("model snapshot_prefill row");
                match &view.rows[index].control {
                    Control::Switch { value, default } => (index, *default, *value),
                    _ => panic!("snapshot_prefill should be a switch"),
                }
            });
        assert!(inherited_default);
        assert_eq!(explicit_value, Some(false));
        // Toggling the model's switch back to the inherited default removes its override.
        view.update(cx, |view, cx| view.toggle_switch(model_switch_index, cx));
        let saved = read_settings_file(&path).unwrap();
        assert!(saved["models"][0].get("snapshot_prefill").is_none());
        // Bulk resetting the Server page clears reserve and snapshot_prefill while keeping port.
        view.update_in(cx, |view, window, cx| {
            view.show_page(SettingsPage::Server, window, cx);
            view.reset_page_to_defaults(window, cx);
        });
        cx.run_until_parked();
        let cleared = read_settings_file(&path).unwrap();
        let has_overrides_after = view.read_with(cx, |view, cx| view.has_resettable_overrides(cx));
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(cleared["port"], 8008);
        assert!(cleared.get("reserve").is_none());
        assert!(cleared.get("snapshot_prefill").is_none());
        assert!(!has_overrides_after);
    }

    #[test]
    fn a_ranking_chip_stands_for_each_served_decision_model() {
        let model = |id: &str, kind| ServedModel {
            id: id.into(),
            kind,
            ..ServedModel::default()
        };
        let served = [
            model("chat", Kind::Chat),
            model("ranker", Kind::Decision),
            model("image", Kind::Image),
        ];
        let none_and_ranker = [None, Some("ranker".to_string())];
        assert_eq!(list_model_choices(&served, &None), none_and_ranker);
        let ranker = Some("ranker".to_string());
        assert_eq!(list_model_choices(&served, &ranker), none_and_ranker);
        // a choice that the server does not serve now still shows, last
        let gone = Some("gone".to_string());
        assert_eq!(
            list_model_choices(&served, &gone),
            [None, ranker, gone.clone()]
        );
        assert_eq!(list_model_choices(&[], &gone), [None, gone]);
    }

    #[test]
    fn saving_a_setting_keeps_the_others_in_their_order() {
        let folder =
            std::env::temp_dir().join(format!("eremite-settings-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, r#"{"port": 8010, "reserve": 10, "tui": true}"#).unwrap();
        let models = folder.join(MODELS_FILE);
        std::fs::write(&models, r#"{"models": [{"model": "a"}]}"#).unwrap();
        let root = SettingPlace::Root;
        save_setting(&path, &root, "reserve", Some(Value::from(12))).unwrap();
        save_setting(&path, &root, "tui", None).unwrap();
        save_setting(&path, &root, "state_disk", Some(Value::from(64))).unwrap();
        let settings: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let models_text = std::fs::read_to_string(&models).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        let keys: Vec<&str> = settings
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["port", "reserve", "state_disk"]);
        assert_eq!(settings["reserve"], Value::from(12));
        // The models file, which no save changed, keeps its own text.
        assert_eq!(models_text, r#"{"models": [{"model": "a"}]}"#);
    }

    /// The app reads the models from the models file beside the settings file;
    /// a missing models file lists none, and a list of models in the settings
    /// file, another key in the models file, or a models file that cannot be
    /// read, is refused, so that no save takes its place.
    #[test]
    fn the_models_live_in_their_own_file_beside_the_settings() {
        let folder =
            std::env::temp_dir().join(format!("eremite-models-file-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        let models = folder.join(MODELS_FILE);
        std::fs::write(&path, r#"{"port": 8010}"#).unwrap();
        let missing = read_settings_file(&path).map(|settings| settings[MODELS_KEY].clone());
        std::fs::write(&models, "not json").unwrap();
        let unreadable = save_setting(&path, &SettingPlace::Root, "reserve", Some(Value::from(12)));
        let kept = std::fs::read_to_string(&models).unwrap();
        std::fs::write(&models, r#"{"models": [], "port": 8011}"#).unwrap();
        let other_key = read_settings_file(&path);
        std::fs::write(&path, r#"{"port": 8010, "models": []}"#).unwrap();
        let in_settings = read_settings_file(&path);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(missing, Ok(serde_json::json!([])));
        assert!(unreadable.is_err());
        assert_eq!(kept, "not json");
        assert!(other_key.is_err());
        assert!(in_settings.is_err());
    }

    #[test]
    fn a_models_setting_saves_into_its_entry_while_it_names_the_same_folder() {
        let folder =
            std::env::temp_dir().join(format!("eremite-model-entry-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, r#"{"port": 8010}"#).unwrap();
        std::fs::write(
            folder.join(MODELS_FILE),
            r#"{"models": [{"model": "/m/a", "ctx": 4096}, {"model": "/m/b"}]}"#,
        )
        .unwrap();
        let second = |folder: &str| SettingPlace::Model {
            index: 1,
            folder: folder.into(),
        };
        save_setting(&path, &second("/m/b"), "id", Some(Value::from("b"))).unwrap();
        let first = SettingPlace::Model {
            index: 0,
            folder: "/m/a".into(),
        };
        save_setting(&path, &first, "ctx", None).unwrap();
        // an entry that names another folder there now takes nothing
        let moved = save_setting(&path, &second("/m/c"), "id", Some(Value::from("c")));
        let saved = read_settings_file(&path).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(moved.is_err());
        assert_eq!(saved["models"][1]["id"], "b");
        assert_eq!(saved["models"][0], serde_json::json!({"model": "/m/a"}));
        assert_eq!(saved["port"], 8010);
    }

    /// A page that fits the window does not scroll, so it shows no scroll
    /// bar: the Models page without models holds only its message.
    #[gpui::test]
    fn a_page_that_fits_does_not_scroll(cx: &mut gpui::TestAppContext) {
        let folder =
            std::env::temp_dir().join(format!("eremite-page-fits-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, "{}").unwrap();
        let (_, cx) = cx.add_window_view(|window, cx| {
            let main = gpui::WeakEntity::new_invalid();
            let mut view = SettingsWindow::new(path.clone(), main, window, cx);
            view.page = SettingsPage::Models;
            view
        });
        let shown = PAGES
            .iter()
            .position(|&page| page == SettingsPage::Models)
            .expect("the Models page");
        let key = format!("settings-view-{shown}");
        let scroll = cx.update(|_, cx| keep_scroll_handle(key, cx));
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(scroll.bounds().size.height > px(0.0), "the page showed");
        assert_eq!(scroll.max_offset().height, px(0.0));
    }

    /// The main window opens the Settings window on its first page, with
    /// that page's rows.
    #[gpui::test]
    fn the_main_window_opens_settings_with_its_rows(cx: &mut gpui::TestAppContext) {
        let folder =
            std::env::temp_dir().join(format!("eremite-open-settings-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, "{}").unwrap();
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, (Some(path.clone()), None, None), window, cx)
        });
        main.update(cx, |main, cx| main.open_settings(cx));
        cx.run_until_parked();
        let windows = cx.update(|_, cx| cx.windows());
        let settings = windows
            .into_iter()
            .find_map(|window| window.downcast::<SettingsWindow>());
        let rows = settings.map(|settings| settings.read_with(cx, |view, _| view.rows.len()));
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(
            matches!(rows, Some(Ok(count)) if count > 0),
            "the Settings window did not open with rows"
        );
    }

    /// The Models page's list keeps its width at the page's left, and the
    /// chosen model's settings start right of it.
    #[gpui::test]
    fn the_model_list_stands_left_of_the_settings(cx: &mut gpui::TestAppContext) {
        let folder =
            std::env::temp_dir().join(format!("eremite-model-list-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, "{}").unwrap();
        let models = r#"{"models": [{"model": "/m/a"}, {"model": "/m/b"}]}"#;
        std::fs::write(folder.join(MODELS_FILE), models).unwrap();
        let (view, cx) = cx.add_window_view(|window, cx| {
            let main = gpui::WeakEntity::new_invalid();
            let mut view = SettingsWindow::new(path.clone(), main, window, cx);
            view.page = SettingsPage::Models;
            view
        });
        // The rows come once the window is open: draw the page with them.
        cx.run_until_parked();
        view.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        let shown = PAGES
            .iter()
            .position(|&page| page == SettingsPage::Models)
            .expect("the Models page");
        let key = format!("settings-view-{shown}");
        let list = cx.update(|_, cx| keep_scroll_handle("settings-models", cx).bounds());
        let column = cx.update(|_, cx| keep_scroll_handle(key, cx).bounds());
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(list.size.width, px(MODEL_LIST_WIDTH));
        assert!(
            list.right() <= column.left(),
            "the list ends at {:?}, the settings start at {:?}",
            list.right(),
            column.left()
        );
    }

    /// Draft choices run from 0 (off) to the model's max and keep an existing
    /// out-of-range or invalid file value visible until changed.
    #[test]
    fn draft_choices_cap_at_model_max_and_preserve_unknown_values() {
        let normal = list_draft_choices(5, &None);
        assert_eq!(normal.len(), 6);
        assert_eq!(normal[0], (SharedString::from("0 (off)"), None));
        assert_eq!(normal[1], (SharedString::from("1"), Some(Value::from(1))));
        assert_eq!(
            normal[5],
            (SharedString::from("5 (max)"), Some(Value::from(5)))
        );

        let zero = list_draft_choices(5, &Some(Value::from(0)));
        assert_eq!(zero.len(), 6);

        let high = Some(Value::from(12));
        let with_high = list_draft_choices(5, &high);
        assert_eq!(with_high.len(), 7);
        assert_eq!(with_high[6], (SharedString::from("12 (over max)"), high));

        let bad = Some(Value::String("fast".into()));
        let with_bad = list_draft_choices(5, &bad);
        assert_eq!(with_bad.len(), 7);
        assert_eq!(with_bad[6], (SharedString::from("fast (invalid)"), bad));
    }
}
