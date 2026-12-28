//! Typed settings and atomic storage for the server and its models.
use crate::feed::{Kind, ServedModel};
use gpui::SharedString;
use serde_json::{Map, Value};
use std::net::Ipv4Addr;
use std::path::Path;
pub mod models_page;
pub mod server_page;
pub mod tools_page;
/// Native picker mode for paths in settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathPick {
    /// Path typed into an editor without a picker.
    Typed,
    /// One regular file.
    File,
    /// One directory.
    Folder,
}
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
pub enum SettingKind {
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

/// A setting on a page.
pub struct SettingSpec {
    /// The group that holds it.
    pub group: &'static str,
    /// Its key, in the settings file or in a model's entry.
    pub key: &'static str,
    /// What its row says.
    pub label: &'static str,
    /// The unit after its field, or empty.
    pub unit: &'static str,
    /// Default value shown while unset, or empty when required or resolved
    /// dynamically per model.
    pub default: &'static str,
    /// What it holds.
    pub kind: SettingKind,
}

impl SettingKind {
    /// Character cells for a fixed-width editor. Unbounded positive values start
    /// with the count field's whole part. Longer fractional input can scroll.
    pub fn number_cells(self, draft_limit: usize) -> Option<usize> {
        let (most, whole) = match self {
            Self::CountOrOff { most, .. } => (most, true),
            Self::Number { most, whole, .. } => (most, whole),
            Self::Seconds => (MOST_SECONDS, false),
            Self::Port => (u16::MAX as f64, true),
            Self::DraftLimit => (draft_limit as f64, true),
            Self::Positive => (MOST_COUNT, false),
            Self::Host => return Some("255.255.255.255".len()),
            Self::Size => return Some(2 * (u32::MAX.ilog10() as usize + 1) + "x".len()),
            _ => return None,
        };
        let digits = (most.max(1.) as u64).ilog10() as usize + 1;
        Some(digits + if whole { 0 } else { ".00".len() })
    }
}

impl SettingSpec {
    /// Returns whether this setting can be omitted to fall back to a default.
    /// Required server or checkpoint keys return false.
    pub fn takes_default(&self) -> bool {
        !matches!(
            self.key,
            "port" | "text_encoder" | "dit" | "vae" | "audio_vae"
        )
    }

    /// Returns whether page- or model-wide "Reset to defaults" resets this
    /// key. Preserves required server auth wiring and checkpoint-coupled keys.
    pub fn bulk_resettable(&self) -> bool {
        self.takes_default() && !matches!(self.key, "api_key_file" | "variant")
    }
}

/// Where a setting lies: in the settings file, or in a model's entry in the
/// models file.
#[derive(Clone, Debug, PartialEq)]
pub enum SettingPlace {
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
/// The name of the models file, beside the settings file: the models that the
/// server serves, in a list under MODELS_KEY, as the server reads it.
pub const MODELS_FILE: &str = "models.json";
/// The key of the models' list, in the models file and in the settings that
/// read_settings_file returns.
const MODELS_KEY: &str = "models";

/// Returns the JSON object in the file at `path`.
pub fn read_object_file(path: &Path) -> Result<Map<String, Value>, String> {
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
pub fn find_model_entry<'a>(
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
pub fn save_setting(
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
pub fn reset_settings(path: &Path, place: &SettingPlace, keys: &[&str]) -> Result<(), String> {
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
pub fn write_object_file(path: &Path, object: Map<String, Value>) -> Result<(), String> {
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
pub fn write_setting_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Returns `number` as the file holds it: a whole number without a fraction,
/// as people write it.
pub fn write_number(number: f64) -> Value {
    if number.fract() == 0.0 {
        Value::from(number as u64)
    } else {
        Value::from(number)
    }
}

/// Reads `text`, as typed in the field of a setting of `kind`: the value to
/// save, None to leave the server's default, or why it cannot be saved.
pub fn read_setting_text(kind: SettingKind, text: &str) -> Result<Option<Value>, String> {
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
pub fn list_draft_choices(
    max: usize,
    chosen: &Option<Value>,
) -> Vec<(SharedString, Option<Value>)> {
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
pub fn list_model_choices(served: &[ServedModel], chosen: &Option<String>) -> Vec<Option<String>> {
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
pub fn list_value_choices(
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
pub fn format_reset_tip(default: &str, unit: &str) -> SharedString {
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
pub fn describe_value(value: &Value) -> SharedString {
    match value {
        Value::Bool(true) => "on".into(),
        Value::Bool(false) => "off".into(),
        other => write_setting_text(other).into(),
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
        std::fs::write(&path, r#"{"port": 8010, "reserve": 10, "progress_log": 1}"#).unwrap();
        let models = folder.join(MODELS_FILE);
        std::fs::write(&models, r#"{"models": [{"model": "a"}]}"#).unwrap();
        let root = SettingPlace::Root;
        save_setting(&path, &root, "reserve", Some(Value::from(12))).unwrap();
        save_setting(&path, &root, "progress_log", None).unwrap();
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
