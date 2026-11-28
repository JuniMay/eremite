//! The Settings window's Clients page: the Codex home whose config.toml
//! sends Codex's model, image and search calls to this server, as
//! docs/codex.md's Setup gives it. The page finds and shows a home whose
//! config.toml has eremite's provider, and writes only eremite's lines into
//! it; it makes a new home only in a missing or empty folder.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpui::{
    AnyElement, ClickEvent, ClipboardItem, Context, Entity, FontWeight, IntoElement, ParentElement,
    PathPromptOptions, SharedString, Styled, Subscription, Window, div, prelude::*, px, rgb, rgba,
};

use serde::{Deserialize, Serialize};
use toml_edit::{DocumentMut, InlineTable, Item, Table, TableLike, Value};

use super::{
    SettingsWindow, close_dropdowns, open_dropdown, read_settings_file, render_group_box,
    render_setting_line,
};
use crate::dropdown::{DropdownActions, render_dropdown};
use crate::feed::{Kind, ServedModel};
use crate::icon::render_icon_button;
use crate::server_card::render_card_button;
use crate::settings::read_server_settings;
use crate::switch::{SwitchLook, render_switch};
use crate::text_field::{TextField, TextFieldEvent};
use crate::theme;
use crate::tooltip::show_on_hover;

/// The folder of a new Codex home, a home of its own beside Codex's own,
/// while no other is typed and no hidden folder in the home folder holds a
/// Codex home with eremite's provider.
const DEFAULT_CODEX_HOME: &str = "~/.codex-eremite";
/// The name of a Codex home's settings file.
const CODEX_CONFIG_FILE: &str = "config.toml";
/// The name of eremite's model provider, as docs/codex.md's Setup names it:
/// model_provider's value, and the provider's table under model_providers.
const PROVIDER: &str = "eremite";
/// The API that Codex calls on the server: OpenAI's Responses API.
const WIRE_API: &str = "responses";
/// The header that a provider sends for Codex to offer its image tool, and
/// its value, which the server ignores.
const IMAGE_HEADER: (&str, &str) = ("x-openai-actor-authorization", "eremite");
/// Codex's web search mode that searches the live web, through the server.
const SEARCH_ON: &str = "live";
/// Codex's web search mode that does not search.
const SEARCH_OFF: &str = "disabled";
/// The name of the clients' settings file, beside the server's settings
/// file.
const CLIENTS_FILE: &str = "clients.json";
/// The name of the shell function that starts Codex with the new home.
const LAUNCH_FUNCTION: &str = "codex-eremite";
/// The line that begins eremite's block in a shell profile.
const PROFILE_BEGIN: &str =
    "# Begin eremite: Codex with eremite's Codex home, as eremite's app writes it.";
/// The line that ends eremite's block in a shell profile.
const PROFILE_END: &str = "# End eremite";
/// The height of the command's box: a little more than a field's, for its
/// copy button.
const COMMAND_HEIGHT: f32 = 26.0;
/// The border of the command's box: a text field's.
const COMMAND_BORDER: u32 = 0x00000029;
/// The environment variable from which Codex reads the server's API key.
const KEY_VARIABLE: &str = "EREMITE_API_KEY";
/// The width of the field of the new home's folder.
const HOME_FIELD_WIDTH: f32 = 240.0;
/// The width of a choice's dropdown or switch.
const CHOICE_WIDTH: f32 = 240.0;
/// The name of the dropdown of the default model.
const MODEL_DROPDOWN: &str = "codex-model";
/// The name of the dropdown of the image tool.
const IMAGE_DROPDOWN: &str = "codex-image";
/// The image tool's choice that turns it off.
const IMAGE_OFF: &str = "off";
/// The image tool's choice that turns it on while the server serves no
/// image model, whose name it takes while it serves one.
const IMAGE_ON: &str = "on";
/// The height of the row that offers the setup: room for its name over a
/// line about it.
const SETUP_ROW_HEIGHT: f32 = 56.0;
/// The radius of the corners of a box of code.
const CODE_RADIUS: f32 = 7.0;

/// What a new Codex home's config.toml says.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct CodexConfig {
    /// The server's base URL, such as http://127.0.0.1:8000.
    pub base_url: String,
    /// The chat model that Codex uses first, by its id.
    pub model: String,
    /// Whether Codex's image tool calls the server.
    pub image_tool: bool,
    /// Whether Codex's web tool searches through the server.
    pub web_search: bool,
}

/// Returns `text` as a TOML string, between quotes.
fn quote_toml(text: &str) -> String {
    let mut quoted = String::from("\"");
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            other => quoted.push(other),
        }
    }
    quoted.push('"');
    quoted
}

/// Returns the config.toml of a new Codex home, as docs/codex.md's Setup
/// gives it: the lines of the image tool only while it is on, and those of
/// the web tool's search only while it searches.
pub(super) fn write_codex_config(config: &CodexConfig) -> String {
    let base = config.base_url.trim_end_matches('/');
    let web_search = if config.web_search {
        SEARCH_ON
    } else {
        SEARCH_OFF
    };
    let mut lines = vec![
        format!("model_provider = {}", quote_toml(PROVIDER)),
        format!("model = {}", quote_toml(&config.model)),
        format!("web_search = {}", quote_toml(web_search)),
        String::new(),
        format!("[model_providers.{PROVIDER}]"),
        format!("name = {}", quote_toml(PROVIDER)),
        format!("base_url = {}", quote_toml(&format!("{base}/v1"))),
        format!("env_key = {}", quote_toml(KEY_VARIABLE)),
        format!("wire_api = {}", quote_toml(WIRE_API)),
        format!(
            "model_catalog_url = {}",
            quote_toml(&format!("{base}/v1/codex/models"))
        ),
    ];
    if config.web_search {
        lines.push("supports_standalone_web_search = true".to_string());
    }
    if config.image_tool {
        let (name, value) = IMAGE_HEADER;
        lines.push(format!(
            "http_headers = {{ {} = {} }}",
            quote_toml(name),
            quote_toml(value)
        ));
    }
    if config.image_tool || config.web_search {
        lines.push(String::new());
        lines.push("[features]".to_string());
    }
    if config.image_tool {
        lines.push("image_generation = true".to_string());
    }
    if config.web_search {
        lines.push("standalone_web_search = true".to_string());
    }
    lines.join("\n") + "\n"
}

/// What a Codex home's config.toml says of the page's choices.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct CodexFile {
    /// The chat model that Codex uses first, by its id.
    pub model: Option<String>,
    /// Whether Codex offers its image tool: eremite's provider sends the
    /// tool's header, and the image_generation feature is not off.
    pub image_tool: bool,
    /// Whether Codex's web search is on: a web_search mode other than off.
    pub web_search: bool,
}

/// Which of eremite's lines a write into a config.toml sets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum CodexLines {
    /// All of them, as docs/codex.md's Setup gives them: Set up's write.
    All,
    /// The default model's line.
    Model,
    /// The image tool's lines.
    ImageTool,
    /// The web search's lines.
    WebSearch,
}

/// Returns the TOML document in the config.toml `text`, or why it is none.
fn parse_codex_config(text: &str) -> Result<DocumentMut, String> {
    text.parse::<DocumentMut>()
        .map_err(|error| format!("{CODEX_CONFIG_FILE}: {error}"))
}

/// Returns whether `provider`, a provider's table, sends the header that
/// makes Codex offer its image tool, with a value, as Codex looks for it:
/// whatever the case of the header's name.
fn sends_image_header(provider: &Item) -> bool {
    let Some(headers) = provider.get("http_headers").and_then(Item::as_table_like) else {
        return false;
    };
    headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case(IMAGE_HEADER.0)
            && value.as_str().is_some_and(|value| !value.trim().is_empty())
    })
}

/// Returns what the config.toml `document` says of the page's choices, or
/// None when it has no table for eremite's provider.
fn read_codex_document(document: &DocumentMut) -> Option<CodexFile> {
    let provider = document.get("model_providers")?.get(PROVIDER)?;
    if !provider.is_table_like() {
        return None;
    }
    let features = document.get("features");
    let image_feature = features
        .and_then(|features| features.get("image_generation"))
        .and_then(Item::as_bool);
    let mode = document.get("web_search").and_then(Item::as_str);
    Some(CodexFile {
        model: document
            .get("model")
            .and_then(Item::as_str)
            .map(str::to_string),
        image_tool: sends_image_header(provider) && image_feature != Some(false),
        web_search: mode.is_some_and(|mode| mode != SEARCH_OFF),
    })
}

/// Returns whether `old` and `new` hold the same text or the same flag.
fn is_same_value(old: &Value, new: &Value) -> bool {
    match (old, new) {
        (Value::String(old), Value::String(new)) => old.value() == new.value(),
        (Value::Boolean(old), Value::Boolean(new)) => old.value() == new.value(),
        _ => false,
    }
}

/// Sets `key` in `table` to `value`, unless it holds that value already. A
/// value that takes the place of another keeps its spacing and comment; a
/// new key goes at the table's end.
fn set_value(table: &mut dyn TableLike, key: &str, value: Value) {
    match table.get_mut(key) {
        Some(Item::Value(old)) if is_same_value(old, &value) => {}
        Some(Item::Value(old)) => {
            let decor = old.decor().clone();
            *old = value;
            *old.decor_mut() = decor;
        }
        _ => {
            table.insert(key, Item::Value(value));
        }
    }
}

/// Sets `key` in `table` to `text` while the table holds no `key`.
fn set_missing(table: &mut dyn TableLike, key: &str, text: &str) {
    if !table.contains_key(key) {
        table.insert(key, Item::Value(Value::from(text)));
    }
}

/// Returns the table of eremite's provider in `document`, made when it is
/// missing; None when model_providers is no table.
fn find_provider_mut(document: &mut DocumentMut) -> Option<&mut dyn TableLike> {
    // A table that holds only tables shows no header of its own.
    let mut providers = Table::new();
    providers.set_implicit(true);
    let providers = document
        .entry("model_providers")
        .or_insert(Item::Table(providers));
    providers
        .as_table_like_mut()?
        .entry(PROVIDER)
        .or_insert(Item::Table(Table::new()))
        .as_table_like_mut()
}

/// Returns the table of Codex's features in `document`, made when it is
/// missing; None when features is no table.
fn find_features_mut(document: &mut DocumentMut) -> Option<&mut dyn TableLike> {
    document
        .entry("features")
        .or_insert(Item::Table(Table::new()))
        .as_table_like_mut()
}

/// Returns the config.toml `text` with eremite's `lines` as `config` asks.
/// A line that says so already stays as it is, and so do the file's other
/// lines, its comments and its spacing. A choice that is on already, or off,
/// keeps its lines. The provider's name, key variable and API stay as the
/// file gives them; Set up adds them while it gives none.
pub(super) fn write_codex_lines(
    text: &str,
    config: &CodexConfig,
    lines: CodexLines,
) -> Result<String, String> {
    let mut document = parse_codex_config(text)?;
    let now = read_codex_document(&document);
    let no_table = || format!("{CODEX_CONFIG_FILE}: model_providers or features is no table");
    let all = lines == CodexLines::All;
    if all {
        let base = config.base_url.trim_end_matches('/');
        set_value(
            document.as_table_mut(),
            "model_provider",
            Value::from(PROVIDER),
        );
        let provider = find_provider_mut(&mut document).ok_or_else(no_table)?;
        set_missing(provider, "name", PROVIDER);
        set_value(provider, "base_url", Value::from(format!("{base}/v1")));
        set_missing(provider, "env_key", KEY_VARIABLE);
        set_missing(provider, "wire_api", WIRE_API);
        let catalog = format!("{base}/v1/codex/models");
        set_value(provider, "model_catalog_url", Value::from(catalog));
    }
    if all || lines == CodexLines::Model {
        let model = Value::from(config.model.as_str());
        set_value(document.as_table_mut(), "model", model);
    }
    let image_now = now.as_ref().is_some_and(|now| now.image_tool);
    if (all || lines == CodexLines::ImageTool) && config.image_tool != image_now {
        if config.image_tool {
            let provider = find_provider_mut(&mut document).ok_or_else(no_table)?;
            let (name, value) = IMAGE_HEADER;
            match provider
                .get_mut("http_headers")
                .and_then(Item::as_table_like_mut)
            {
                Some(headers) => set_value(headers, name, Value::from(value)),
                None => {
                    let mut headers = InlineTable::new();
                    headers.insert(name, Value::from(value));
                    let headers = Value::InlineTable(headers);
                    provider.insert("http_headers", Item::Value(headers));
                }
            }
        }
        // The feature is on unless the file turns it off.
        let feature = document
            .get("features")
            .and_then(|features| features.get("image_generation"));
        if !config.image_tool || feature.is_some() {
            let features = find_features_mut(&mut document).ok_or_else(no_table)?;
            set_value(features, "image_generation", Value::from(config.image_tool));
        }
    }
    let search_now = now.as_ref().is_some_and(|now| now.web_search);
    let search_lines = all || lines == CodexLines::WebSearch;
    if search_lines && config.web_search != search_now {
        let mode = if config.web_search {
            SEARCH_ON
        } else {
            SEARCH_OFF
        };
        set_value(document.as_table_mut(), "web_search", Value::from(mode));
    }
    // Codex offers its web tool only with both, which an older home may lack.
    if search_lines && config.web_search {
        let provider = find_provider_mut(&mut document).ok_or_else(no_table)?;
        set_value(
            provider,
            "supports_standalone_web_search",
            Value::from(true),
        );
        let features = find_features_mut(&mut document).ok_or_else(no_table)?;
        set_value(features, "standalone_web_search", Value::from(true));
    }
    Ok(document.to_string())
}

/// Returns why the page writes nothing into the folder `home`, whose
/// config.toml has no eremite provider.
fn explain_foreign_config(home: impl std::fmt::Display) -> String {
    format!("{home} holds a {CODEX_CONFIG_FILE} without eremite's provider: choose another folder")
}

/// Writes eremite's `lines`, as `config` asks, into the config.toml of the
/// Codex home at `home`: into a config.toml that has eremite's provider,
/// keeping its other lines, or, for all of them, as a new file into a
/// missing or empty folder, which it makes. It refuses a config.toml without
/// eremite's provider and a folder that holds other files: either may be a
/// Codex home of its own. A file that would not change is not written. A new
/// file takes the place of the old one at once, with its permissions, and
/// through a link to it.
pub(super) fn write_codex_home(
    home: &Path,
    config: &CodexConfig,
    lines: CodexLines,
) -> Result<(), String> {
    let path = home.join(CODEX_CONFIG_FILE);
    let (text, target) = match std::fs::read_to_string(&path) {
        Ok(old) => {
            if read_codex_document(&parse_codex_config(&old)?).is_none() {
                return Err(explain_foreign_config(home.display()));
            }
            let new = write_codex_lines(&old, config, lines)?;
            if new == old {
                return Ok(());
            }
            (new, std::fs::canonicalize(&path).unwrap_or(path))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && lines == CodexLines::All => {
            let holds_files = std::fs::read_dir(home)
                .map(|mut entries| entries.next().is_some())
                .unwrap_or(false);
            if holds_files {
                return Err(format!(
                    "{} holds other files: choose a new folder",
                    home.display()
                ));
            }
            std::fs::create_dir_all(home)
                .map_err(|error| format!("cannot make {}: {error}", home.display()))?;
            (write_codex_config(config), path)
        }
        Err(error) => return Err(format!("cannot read {}: {error}", path.display())),
    };
    let new = target.with_extension("toml.new");
    let permissions = std::fs::metadata(&target).map(|old| old.permissions());
    std::fs::write(&new, text)
        .and_then(|()| match permissions {
            Ok(permissions) => std::fs::set_permissions(&new, permissions),
            Err(_) => Ok(()),
        })
        .and_then(|()| std::fs::rename(&new, &target))
        .map_err(|error| format!("cannot write {}: {error}", target.display()))
}

/// Returns the Codex home in `user_home` whose config.toml has eremite's
/// provider, the one that changed last. It looks only in the hidden folders,
/// where Codex keeps its homes: reading the others could make macOS ask for
/// access to Desktop, Documents or Downloads.
pub(super) fn find_codex_home(user_home: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(user_home).ok()?;
    entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with('.'))
        .filter_map(|entry| {
            let config = entry.path().join(CODEX_CONFIG_FILE);
            let changed = std::fs::metadata(&config).and_then(|file| file.modified());
            let text = std::fs::read_to_string(&config).ok()?;
            read_codex_document(&parse_codex_config(&text).ok()?)?;
            Some((changed.ok()?, entry.path()))
        })
        .max_by_key(|(changed, _)| *changed)
        .map(|(_, home)| home)
}

/// Returns `path` as the field of the home's folder writes it: after ~/
/// while it lies in `user_home`.
pub(super) fn format_home_text(path: &Path, user_home: &Path) -> String {
    match path.strip_prefix(user_home) {
        Ok(rest) => format!("~/{}", rest.display()),
        Err(_) => path.display().to_string(),
    }
}

/// Returns the models that the default model's dropdown offers: the chat
/// models that `served` gives, after `chosen` while the server does not
/// serve it.
pub(super) fn list_model_choices(chosen: Option<&str>, served: &[ServedModel]) -> Vec<String> {
    let chats = list_chat_models(served);
    match chosen {
        Some(chosen) if !chats.iter().any(|id| id == chosen) => {
            std::iter::once(chosen.to_string()).chain(chats).collect()
        }
        _ => chats,
    }
}

/// Returns `path` as a shell reads it: as it is when it holds only plain
/// characters, else in single quotes, with a leading ~/ outside them so that
/// the shell still expands it.
fn quote_shell(path: &str) -> String {
    let plain = |character: char| character.is_ascii_alphanumeric() || "._-/+".contains(character);
    let (home, rest) = match path.strip_prefix("~/") {
        Some(rest) => ("~/", rest),
        None => ("", path),
    };
    if rest.chars().all(plain) {
        return format!("{home}{rest}");
    }
    format!("{home}'{}'", rest.replace('\'', "'\\''"))
}

/// Returns the command that starts Codex with the new home at `home`. With
/// `key_file`, the server's API key file, the command reads the key from it,
/// so that the command holds no key.
pub(super) fn write_launch_line(home: &str, key_file: Option<&str>) -> String {
    let home = quote_shell(home);
    match key_file {
        Some(file) => format!(
            "{KEY_VARIABLE}=\"$(cat {})\" CODEX_HOME={home} codex",
            quote_shell(file)
        ),
        None => format!("CODEX_HOME={home} codex"),
    }
}

/// Returns the ids of the chat models among `served`: the models that Codex
/// can use.
pub(super) fn list_chat_models(served: &[ServedModel]) -> Vec<String> {
    served
        .iter()
        .filter(|model| model.kind == Kind::Chat)
        .map(|model| model.id.clone())
        .collect()
}

/// Returns the image model that Codex's image tool reaches: the one image
/// model among `served`, as the server routes the tool's requests only when
/// it serves one.
pub(super) fn find_image_model(served: &[ServedModel]) -> Option<String> {
    let mut images = served.iter().filter(|model| model.kind == Kind::Image);
    match (images.next(), images.next()) {
        (Some(image), None) => Some(image.id.clone()),
        _ => None,
    }
}

/// What the clients' settings file keeps of Codex: the home's folder. The
/// home's config.toml keeps the other choices.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct CodexSettings {
    /// The home's folder, as its field writes it.
    pub home: Option<String>,
}

/// The clients' settings: those of each client that uses the server. They
/// are the app's, not the server's.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct ClientSettings {
    /// Codex's.
    pub codex: CodexSettings,
}

/// Returns the clients' settings file beside the server's settings file at
/// `settings`.
pub(super) fn find_clients_file(settings: &Path) -> PathBuf {
    settings.with_file_name(CLIENTS_FILE)
}

/// Returns the clients' settings in the file at `path`: the defaults while
/// it is missing.
pub(super) fn read_client_settings(path: &Path) -> Result<ClientSettings, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|error| format!("cannot read {}: {error}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(ClientSettings::default()),
        Err(error) => Err(format!("cannot read {}: {error}", path.display())),
    }
}

/// Writes `settings` as the clients' settings file at `path`. A new file
/// takes the place of the old one at once.
pub(super) fn write_client_settings(path: &Path, settings: &ClientSettings) -> Result<(), String> {
    let mut text = serde_json::to_string_pretty(settings)
        .map_err(|error| format!("cannot write the clients' settings: {error}"))?;
    text.push('\n');
    let new = path.with_extension("json.new");
    std::fs::write(&new, text)
        .and_then(|()| std::fs::rename(&new, path))
        .map_err(|error| format!("cannot save {}: {error}", path.display()))
}

/// Returns the profile that the shell `shell`, as $SHELL names it, reads at
/// its start under `home`: .zshrc for zsh, and .bash_profile for bash, which
/// a Mac's terminals start as a login shell; none for another shell.
pub(super) fn find_shell_profile(shell: &str, home: &Path) -> Option<PathBuf> {
    match Path::new(shell).file_name()?.to_str()? {
        "zsh" => Some(home.join(".zshrc")),
        "bash" => Some(home.join(".bash_profile")),
        _ => None,
    }
}

/// Returns the shell function that runs `line`, the command that starts
/// Codex with the new home, with the function's own arguments for Codex.
pub(super) fn write_launch_function(line: &str) -> String {
    format!("{LAUNCH_FUNCTION}() {{ {line} \"$@\"; }}")
}

/// Returns `profile`, a shell profile's text, with eremite's block holding
/// `function`: in place of the block that it holds, or at its end. The rest
/// of the profile stays as it is.
pub(super) fn write_profile_block(profile: &str, function: &str) -> String {
    let block = format!("{PROFILE_BEGIN}\n{function}\n{PROFILE_END}\n");
    let begin = profile.find(PROFILE_BEGIN);
    let end = begin.and_then(|begin| {
        let end = profile[begin..].find(PROFILE_END)? + begin + PROFILE_END.len();
        // The block's end takes its line's end.
        Some(
            profile[end..]
                .find('\n')
                .map_or(profile.len(), |at| end + at + 1),
        )
    });
    match (begin, end) {
        (Some(begin), Some(end)) => format!("{}{block}{}", &profile[..begin], &profile[end..]),
        _ if profile.is_empty() || profile.ends_with('\n') => format!("{profile}\n{block}"),
        _ => format!("{profile}\n\n{block}"),
    }
}

/// Writes eremite's block, which holds `function`, into the shell profile at
/// `path`, which it makes when it is missing. A new file takes the place of
/// the old one at once.
pub(super) fn add_to_profile(path: &Path, function: &str) -> Result<(), String> {
    let profile = match std::fs::read_to_string(path) {
        Ok(profile) => profile,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(format!("cannot read {}: {error}", path.display())),
    };
    let new = path.with_extension("eremite-new");
    std::fs::write(&new, write_profile_block(&profile, function))
        .and_then(|()| std::fs::rename(&new, path))
        .map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// The Clients page's choices for the Codex home.
pub(super) struct CodexChoice {
    /// The clients' settings file, which keeps the home's folder.
    file: PathBuf,
    /// The home folder: where the page looks for a Codex home, and the folder
    /// that a leading ~/ names.
    user_home: Option<PathBuf>,
    /// The field of the home's folder.
    home: Entity<TextField>,
    /// The folder that the field holds.
    home_text: String,
    /// The chat model that Codex uses first, by its id; None takes the
    /// first one served.
    model: Option<String>,
    /// Whether the image tool is on; None turns it on when the server serves
    /// one image model.
    image_tool: Option<bool>,
    /// Whether Codex's web tool searches through this server.
    web_search: bool,
    /// Whether the web search's switch moved since the page showed: its
    /// knob slides.
    search_moved: bool,
    /// The home's config.toml as the page read it last, while it has
    /// eremite's provider: a choice then writes its lines into it at once.
    file_text: Option<String>,
    /// The server's base URL, from the settings file.
    base_url: Option<String>,
    /// The server's API key file, as the settings file names it.
    key_file: Option<String>,
    /// What the page did last, in words, or why it could not.
    outcome: Option<Result<String, String>>,
    /// The subscription to the field's editing.
    _home_changes: Subscription,
}

impl CodexChoice {
    /// Returns the choices for the Codex home in `window`: the home's folder
    /// that the clients' settings file at `file` keeps, else the hidden
    /// folder in `user_home` that holds a Codex home with eremite's
    /// provider, else the default; and the choices that the home's
    /// config.toml gives, else the web search on.
    pub(super) fn new(
        file: PathBuf,
        user_home: Option<PathBuf>,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> CodexChoice {
        let (kept, outcome) = match read_client_settings(&file) {
            Ok(kept) => (kept.codex, None),
            Err(why) => (CodexSettings::default(), Some(Err(why))),
        };
        let found = || {
            let user_home = user_home.as_deref()?;
            let home = find_codex_home(user_home)?;
            Some(format_home_text(&home, user_home))
        };
        let home_text = kept
            .home
            .or_else(found)
            .unwrap_or_else(|| DEFAULT_CODEX_HOME.to_string());

        let home = cx.new(|cx| TextField::new(&home_text, "", window, cx).monospaced());
        let home_changes = cx.subscribe(&home, |view, _, event, cx| {
            let Some(codex) = &mut view.codex else {
                return;
            };
            match event {
                TextFieldEvent::Changed(text) => {
                    codex.home_text = text.clone();
                    codex.outcome = None;
                }
                TextFieldEvent::Committed(_) => {
                    codex.save();
                    codex.read_home();
                }
            }
            cx.notify();
        });
        let mut choice = CodexChoice {
            file,
            user_home,
            home,
            home_text,
            model: None,
            image_tool: None,
            web_search: true,
            search_moved: false,
            file_text: None,
            base_url: None,
            key_file: None,
            outcome,
            _home_changes: home_changes,
        };
        choice.read_home();
        choice
    }

    /// Keeps the home's folder in the clients' settings file; says why when
    /// it cannot.
    fn save(&mut self) {
        let settings = ClientSettings {
            codex: CodexSettings {
                home: Some(self.home_text.trim().to_string()),
            },
        };
        if let Err(why) = write_client_settings(&self.file, &settings) {
            self.outcome = Some(Err(why));
        }
    }

    /// Returns the home's folder that the field holds, with a leading ~/ in
    /// the home folder.
    fn find_home_path(&self) -> PathBuf {
        let text = self.home_text.trim();
        match (text.strip_prefix("~/"), &self.user_home) {
            (Some(rest), Some(user_home)) => user_home.join(rest),
            _ => PathBuf::from(text),
        }
    }

    /// Reads the home's config.toml again: while it has eremite's provider,
    /// the choices become what it says. Says why the page writes nothing
    /// into it while it has none, or is no TOML.
    pub(super) fn read_home(&mut self) {
        self.file_text = None;
        let path = self.find_home_path().join(CODEX_CONFIG_FILE);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        match parse_codex_config(&text).map(|document| read_codex_document(&document)) {
            Ok(Some(file)) => {
                self.model = file.model;
                self.image_tool = Some(file.image_tool);
                self.web_search = file.web_search;
                self.file_text = Some(text);
            }
            Ok(None) => {
                let home = self.home_text.trim();
                self.outcome = Some(Err(explain_foreign_config(home)));
            }
            Err(why) => self.outcome = Some(Err(why)),
        }
    }

    /// Writes the lines of one choice, `lines`, into the home's config.toml
    /// at once, while it has eremite's provider, with the models that
    /// `served` gives; says why when it cannot.
    fn write_choice(&mut self, lines: CodexLines, served: &[ServedModel]) {
        let Some(config) = self.plan(served) else {
            return;
        };
        if self.file_text.is_none() {
            return;
        }
        match write_codex_home(&self.find_home_path(), &config, lines) {
            Ok(()) => self.read_home(),
            Err(why) => self.outcome = Some(Err(why)),
        }
    }

    /// Returns the config.toml that Set up leaves, as `plan` asks: the home's
    /// file with eremite's lines, or a new file.
    fn plan_codex_file(&self, plan: &CodexConfig) -> Option<String> {
        match &self.file_text {
            Some(text) => write_codex_lines(text, plan, CodexLines::All).ok(),
            None => Some(write_codex_config(plan)),
        }
    }

    /// Reads the server's base URL and API key file from the settings file
    /// at `path`.
    pub(super) fn read_server(&mut self, path: &Path) {
        // The page shows anew: no switch slides yet.
        self.search_moved = false;
        self.base_url = read_server_settings(path)
            .ok()
            .map(|settings| settings.base_url);
        self.key_file = read_settings_file(path).ok().and_then(|settings| {
            let file = settings.get("api_key_file")?.as_str()?;
            Some(file.to_string())
        });
    }

    /// Returns the model that Codex uses first: the one chosen, else the
    /// first chat model that `served` gives.
    fn find_model(&self, served: &[ServedModel]) -> Option<String> {
        let first = || list_chat_models(served).first().cloned();
        self.model.clone().or_else(first)
    }

    /// Returns whether the image tool is on: as chosen, else while `served`
    /// gives one image model.
    fn find_image_tool(&self, served: &[ServedModel]) -> bool {
        let served_one = || find_image_model(served).is_some();
        self.image_tool.unwrap_or_else(served_one)
    }

    /// Returns the config that the choices ask for, with the models that
    /// `served` gives; None while no model is chosen and the server serves
    /// no chat model, or the settings file gives no address.
    fn plan(&self, served: &[ServedModel]) -> Option<CodexConfig> {
        Some(CodexConfig {
            base_url: self.base_url.clone()?,
            model: self.find_model(served)?,
            image_tool: self.find_image_tool(served),
            web_search: self.web_search,
        })
    }
}

/// Returns `text` in the monospaced font, on a light shade.
fn render_code(text: String) -> impl IntoElement {
    div()
        .p_2p5()
        .rounded(px(CODE_RADIUS))
        .bg(rgba(theme::TRACK))
        .font_family(theme::CODE_FONT)
        .text_size(theme::SMALL_TEXT_SIZE)
        .child(SharedString::from(text))
}

impl SettingsWindow {
    /// Writes eremite's lines into the Codex home's config.toml, as the
    /// Clients page's choices ask, and keeps what it did.
    fn set_up_codex(&mut self, cx: &mut Context<SettingsWindow>) {
        let served = self.list_served(cx);
        let Some(codex) = &mut self.codex else {
            return;
        };
        let Some(config) = codex.plan(&served) else {
            return;
        };
        let home = codex.home_text.trim().to_string();
        let outcome = if home.is_empty() {
            Err("Set up: the home needs a folder".to_string())
        } else {
            let written = format!("Wrote {}/{CODEX_CONFIG_FILE}", home.trim_end_matches('/'));
            write_codex_home(&codex.find_home_path(), &config, CodexLines::All)
                .map(|()| written)
                .map_err(|why| format!("Set up: {why}"))
        };
        codex.outcome = Some(outcome);
        codex.save();
        codex.read_home();
        cx.notify();
    }

    /// Asks for the new Codex home's folder in the Mac's own chooser, and
    /// keeps the folder that it gives.
    fn choose_codex_home(&mut self, cx: &mut Context<SettingsWindow>) {
        let options = PathPromptOptions {
            files: false,
            directories: true,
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
            let _ = view.update(cx, |view, cx| {
                let Some(codex) = &mut view.codex else {
                    return;
                };
                let text = path.display().to_string();
                codex.home.update(cx, |field, cx| field.set_text(&text, cx));
                codex.home_text = text;
                codex.save();
                codex.read_home();
                cx.notify();
            });
        })
        .detach();
    }

    /// Writes the shell function that starts Codex with the new home into
    /// the shell profile at `profile`, and says what it did.
    fn add_codex_to_profile(&mut self, profile: &Path, cx: &mut Context<SettingsWindow>) {
        let Some(codex) = &mut self.codex else {
            return;
        };
        let line = write_launch_line(codex.home_text.trim(), codex.key_file.as_deref());
        let name = profile
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        codex.outcome = Some(
            add_to_profile(profile, &write_launch_function(&line))
                .map(|()| format!("Added {LAUNCH_FUNCTION} to ~/{name}: a new shell has it"))
                .map_err(|why| format!("Shell profile: {why}")),
        );
        cx.notify();
    }

    /// Returns the models that the server serves, as the main window's
    /// latest status gives them.
    pub(super) fn list_served(&self, cx: &Context<SettingsWindow>) -> Vec<ServedModel> {
        self.main
            .upgrade()
            .map(|main| main.read(cx).list_served_models().to_vec())
            .unwrap_or_default()
    }

    /// Returns the Clients page: the setup of the Codex home, with its
    /// folder; what the home gets, from its config.toml and the served
    /// models; the command that starts Codex with it; and the config.toml
    /// that Set up leaves.
    pub(super) fn render_clients_page(&self, cx: &mut Context<SettingsWindow>) -> Vec<AnyElement> {
        let Some(codex) = &self.codex else {
            return Vec::new();
        };
        let served = self.list_served(cx);
        let plan = codex.plan(&served);
        let planned = plan.as_ref().and_then(|plan| codex.plan_codex_file(plan));
        // Set up acts while it has lines to write.
        let acts = planned
            .as_ref()
            .is_some_and(|planned| Some(planned) != codex.file_text.as_ref());
        let setup = render_card_button("codex-setup", "Set up", true)
            .when(!acts, |button| button.opacity(theme::DISABLED_OPACITY))
            .when(acts, |button| {
                button.on_click(cx.listener(|view, _: &ClickEvent, _, cx| view.set_up_codex(cx)))
            });
        let offer = div()
            .h(px(SETUP_ROW_HEIGHT))
            .px_3()
            .flex()
            .items_center()
            .gap_4()
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Use eremite in Codex"),
                    )
                    .child(
                        div()
                            .text_size(theme::SMALL_TEXT_SIZE)
                            .text_color(rgb(theme::INK_SECONDARY))
                            .child("A Codex home whose calls go to this server. Set up writes only eremite's lines."),
                    ),
            )
            .child(div().flex_none().child(setup));
        let choose = render_icon_button("codex-home-choose", "icons/folder-open.svg")
            .on_hover(show_on_hover("Choose a folder"))
            .on_click(cx.listener(|view, _: &ClickEvent, _, cx| view.choose_codex_home(cx)));
        let home_control = div()
            .flex()
            .items_center()
            .gap_1()
            .child(div().flex_1().min_w_0().child(codex.home.clone()))
            .child(choose)
            .into_any_element();
        let home = render_setting_line("Codex home", (home_control, HOME_FIELD_WIDTH), (None, ""));
        let codex_group = render_group_box(
            "Codex",
            vec![offer.into_any_element(), home.into_any_element()],
        );
        let chosen_model = codex.find_model(&served);
        let choices = list_model_choices(chosen_model.as_deref(), &served);
        let model_control: AnyElement = if choices.is_empty() {
            div()
                .flex()
                .justify_end()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .child("none served")
                .into_any_element()
        } else {
            let labels: Vec<SharedString> =
                choices.iter().cloned().map(SharedString::from).collect();
            let place = choices
                .iter()
                .position(|id| Some(id) == chosen_model.as_ref())
                .unwrap_or_default();
            let ids = choices.clone();
            let actions = DropdownActions {
                open: open_dropdown(MODEL_DROPDOWN.into()),
                close: close_dropdowns(),
                pick: Rc::new(move |view: &mut SettingsWindow, place, cx| {
                    view.open_dropdown = None;
                    let served = view.list_served(cx);
                    if let Some(codex) = &mut view.codex {
                        codex.model = ids.get(place).cloned();
                        codex.outcome = None;
                        codex.write_choice(CodexLines::Model, &served);
                    }
                    cx.notify();
                }),
            };
            let open = self.open_dropdown.as_deref() == Some(MODEL_DROPDOWN);
            render_dropdown(
                MODEL_DROPDOWN,
                (&labels, place),
                CHOICE_WIDTH,
                open,
                actions,
                cx,
            )
        };
        let models =
            render_setting_line("Default model", (model_control, CHOICE_WIDTH), (None, ""));
        // The image tool is off, or on: with the one image model served, by
        // its name.
        let image_tool = codex.find_image_tool(&served);
        let on = find_image_model(&served).unwrap_or_else(|| IMAGE_ON.to_string());
        let labels = [SharedString::from(IMAGE_OFF), SharedString::from(on)];
        let actions = DropdownActions {
            open: open_dropdown(IMAGE_DROPDOWN.into()),
            close: close_dropdowns(),
            pick: Rc::new(|view: &mut SettingsWindow, place, cx| {
                view.open_dropdown = None;
                let served = view.list_served(cx);
                if let Some(codex) = &mut view.codex {
                    codex.image_tool = Some(place > 0);
                    codex.outcome = None;
                    codex.write_choice(CodexLines::ImageTool, &served);
                }
                cx.notify();
            }),
        };
        let open = self.open_dropdown.as_deref() == Some(IMAGE_DROPDOWN);
        let image_control = render_dropdown(
            IMAGE_DROPDOWN,
            (&labels, usize::from(image_tool)),
            CHOICE_WIDTH,
            open,
            actions,
            cx,
        );
        let images = render_setting_line("Image tool", (image_control, CHOICE_WIDTH), (None, ""));
        let look = SwitchLook {
            on: codex.web_search,
            armed: false,
            slides: codex.search_moved,
        };
        let switch = render_switch("codex-web-search", look).on_click(cx.listener(
            |view, _: &ClickEvent, _, cx| {
                let served = view.list_served(cx);
                if let Some(codex) = &mut view.codex {
                    codex.web_search = !codex.web_search;
                    codex.search_moved = true;
                    codex.outcome = None;
                    codex.write_choice(CodexLines::WebSearch, &served);
                }
                cx.notify();
            },
        ));
        let search = render_setting_line(
            "Web search",
            (
                div().flex().justify_end().child(switch).into_any_element(),
                CHOICE_WIDTH,
            ),
            (None, ""),
        );
        let gets = render_group_box(
            "What the home gets",
            vec![
                models.into_any_element(),
                images.into_any_element(),
                search.into_any_element(),
            ],
        );
        let line = write_launch_line(codex.home_text.trim(), codex.key_file.as_deref());
        let copied = line.clone();
        let copy = render_icon_button("codex-copy", "icons/copy.svg")
            .on_hover(show_on_hover("Copy"))
            .on_click(move |_: &ClickEvent, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()));
            });
        // The command reads as a field does, with its copy button inside.
        let command = div()
            .flex_1()
            .min_w_0()
            .h(px(COMMAND_HEIGHT))
            .pl_2p5()
            .pr_0p5()
            .flex()
            .items_center()
            .gap_1()
            .rounded(px(CODE_RADIUS))
            .bg(rgb(theme::GROUND))
            .border_1()
            .border_color(rgba(COMMAND_BORDER))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .font_family(theme::CODE_FONT)
                    .text_size(theme::SMALL_TEXT_SIZE)
                    .child(SharedString::from(line)),
            )
            .child(copy);
        let shell = std::env::var("SHELL").unwrap_or_default();
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let profile = home.and_then(|home| find_shell_profile(&shell, &home));
        let add = profile.map(|profile| {
            let name = profile
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            render_card_button("codex-profile", "Add to shell profile", false)
                .on_hover(show_on_hover(format!(
                    "Add the function {LAUNCH_FUNCTION} to ~/{name}"
                )))
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                    view.add_codex_to_profile(&profile, cx);
                }))
        });
        let launch = div()
            .flex()
            .flex_col()
            .gap_1p5()
            .child(
                div()
                    .px_2p5()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(theme::INK_SECONDARY))
                    .child("Start Codex with"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(command)
                    .children(add.map(|add| div().flex_none().child(add))),
            );
        let outcome = codex.outcome.as_ref().map(|outcome| {
            let (text, ink) = match outcome {
                Ok(done) => (done.clone(), theme::INK_SECONDARY),
                Err(why) => (why.clone(), theme::DANGER),
            };
            div()
                .px_2p5()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(ink))
                .child(SharedString::from(text))
                .into_any_element()
        });
        let file = planned.map(|planned| {
            div()
                .flex()
                .flex_col()
                .gap_1p5()
                .child(
                    div()
                        .px_2p5()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(theme::INK_SECONDARY))
                        .child(CODEX_CONFIG_FILE),
                )
                .child(render_code(planned))
                .into_any_element()
        });
        outcome
            .into_iter()
            .chain([
                codex_group.into_any_element(),
                gets.into_any_element(),
                launch.into_any_element(),
            ])
            .chain(file)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The config.toml of a Codex home that already sends its calls to
    /// eremite, as one may write it by hand: with settings, comments and
    /// tables of its own.
    const OWN_HOME_CONFIG: &str = r#"# Codex with a local eremite server.
model = "chat-b"
model_provider = "eremite"
# The model thinks at high effort.
model_reasoning_effort = "high"
web_search = "live"
approval_policy = "on-request"

[model_providers.eremite]
name = "eremite"
base_url = "http://127.0.0.1:8123/v1"
wire_api = "responses"
env_key = "EREMITE_API_KEY"
model_catalog_url = "http://127.0.0.1:8123/v1/codex/models"
supports_standalone_web_search = true
http_headers = { "x-openai-actor-authorization" = "eremite" }
stream_idle_timeout_ms = 1800000

[features]
apps = false
image_generation = true
standalone_web_search = true

[projects."/somewhere/project"]
trust_level = "trusted"
"#;

    /// The page shows the Codex home whose config.toml has eremite's
    /// provider, with that file's model, image tool and web search, while the
    /// server serves nothing; and the file again as it changes outside the
    /// app, when the page's rows are built again.
    #[gpui::test]
    fn the_page_shows_the_codex_home_that_uses_eremite(cx: &mut gpui::TestAppContext) {
        let folder =
            std::env::temp_dir().join(format!("eremite-codex-shown-test-{}", std::process::id()));
        let user_home = folder.join("home");
        let codex_home = user_home.join(".codex-mine");
        std::fs::create_dir_all(&codex_home).unwrap();
        std::fs::write(codex_home.join("config.toml"), OWN_HOME_CONFIG).unwrap();
        // a hidden folder whose config.toml is another program's
        std::fs::create_dir_all(user_home.join(".cargo")).unwrap();
        std::fs::write(user_home.join(".cargo/config.toml"), "[build]\njobs = 4\n").unwrap();
        let settings = folder.join("settings");
        std::fs::create_dir_all(&settings).unwrap();
        let path = settings.join("server.json");
        std::fs::write(&path, r#"{"port": 8123}"#).unwrap();
        let (view, cx) = cx.add_window_view(|window, cx| {
            let main = gpui::WeakEntity::new_invalid();
            let mut view = SettingsWindow::new(path.clone(), main, window, cx);
            view.page = super::super::SettingsPage::Clients;
            let file = find_clients_file(&path);
            view.codex = Some(CodexChoice::new(file, Some(user_home.clone()), window, cx));
            view
        });
        cx.run_until_parked();
        let read_shown = |view: &SettingsWindow| {
            let codex = view.codex.as_ref().expect("the Clients page's choices");
            let choices = (codex.model.clone(), codex.image_tool, codex.web_search);
            (codex.home_text.clone(), choices)
        };
        let shown = view.update(cx, |view, _| read_shown(view));
        let edited = OWN_HOME_CONFIG.replace("model = \"chat-b\"", "model = \"chat-c\"");
        std::fs::write(codex_home.join("config.toml"), edited).unwrap();
        view.update_in(cx, |view, window, cx| view.build_rows(window, cx));
        let shown_again = view.update(cx, |view, _| read_shown(view));
        // a home whose config.toml has no eremite provider says so at once
        std::fs::create_dir_all(user_home.join(".codex")).unwrap();
        std::fs::write(user_home.join(".codex/config.toml"), "model = \"mine\"\n").unwrap();
        let foreign = view.update(cx, |view, _| {
            let codex = view.codex.as_mut().expect("the Clients page's choices");
            codex.home_text = "~/.codex".into();
            codex.read_home();
            (codex.outcome.clone(), codex.file_text.is_some())
        });
        std::fs::remove_dir_all(&folder).unwrap();
        let said = foreign.0.and_then(Result::err).unwrap_or_default();
        assert!(said.contains("without eremite's provider"), "{said}");
        assert!(!foreign.1);
        let home = "~/.codex-mine".to_string();
        assert_eq!(
            shown,
            (home.clone(), (Some("chat-b".into()), Some(true), true))
        );
        assert_eq!(
            shown_again,
            (home, (Some("chat-c".into()), Some(true), true))
        );
    }

    /// The file follows docs/codex.md's Setup, and leaves out the image and
    /// search lines that are off. It reads back as its choices, and writing
    /// eremite's lines into it again changes nothing.
    #[test]
    fn a_codex_home_gets_the_setup_of_the_docs() {
        let mut config = CodexConfig {
            base_url: "http://127.0.0.1:8000".into(),
            model: "a \"model\"".into(),
            image_tool: true,
            web_search: true,
        };
        for (image_tool, web_search) in [(true, true), (true, false), (false, true), (false, false)]
        {
            let config = CodexConfig {
                image_tool,
                web_search,
                ..config.clone()
            };
            let text = write_codex_config(&config);
            let read = read_codex_document(&parse_codex_config(&text).unwrap());
            let model = Some(config.model.clone());
            let choices = CodexFile {
                model,
                image_tool,
                web_search,
            };
            assert_eq!(read, Some(choices));
            let again = write_codex_lines(&text, &config, CodexLines::All);
            assert_eq!(again, Ok(text));
        }
        let text = write_codex_config(&config);
        for line in [
            "model_provider = \"eremite\"",
            "model = \"a \\\"model\\\"\"",
            "web_search = \"live\"",
            "base_url = \"http://127.0.0.1:8000/v1\"",
            "env_key = \"EREMITE_API_KEY\"",
            "wire_api = \"responses\"",
            "model_catalog_url = \"http://127.0.0.1:8000/v1/codex/models\"",
            "supports_standalone_web_search = true",
            "http_headers = { \"x-openai-actor-authorization\" = \"eremite\" }",
            "[features]",
            "image_generation = true",
            "standalone_web_search = true",
        ] {
            assert!(text.lines().any(|found| found == line), "{line}");
        }
        config.image_tool = false;
        config.web_search = false;
        let text = write_codex_config(&config);
        assert!(text.contains("web_search = \"disabled\""));
        for left_out in ["supports_standalone", "http_headers", "[features]"] {
            assert!(!text.contains(left_out), "{left_out}");
        }
    }

    /// Returns the lines of `new` that differ from those of `old`, while both
    /// have as many lines.
    fn list_changed_lines(new: &str, old: &str) -> Option<Vec<String>> {
        let changed = new.lines().zip(old.lines()).filter(|(new, old)| new != old);
        let changed = changed.map(|(new, _)| new.to_string()).collect();
        (new.lines().count() == old.lines().count()).then_some(changed)
    }

    /// eremite's lines go into a config.toml that has eremite's provider,
    /// and its other lines stay: a file that says them all stays byte for
    /// byte, a choice changes its own line, and Set up changes the address.
    #[test]
    fn eremites_lines_go_into_a_home_of_its_own() {
        let config = CodexConfig {
            base_url: "http://127.0.0.1:8123".into(),
            model: "chat-b".into(),
            image_tool: true,
            web_search: true,
        };
        let changes = |config: &CodexConfig, lines| {
            let text = write_codex_lines(OWN_HOME_CONFIG, config, lines).unwrap();
            list_changed_lines(&text, OWN_HOME_CONFIG)
        };
        let model = CodexConfig {
            model: "chat-c".into(),
            ..config.clone()
        };
        let no_images = CodexConfig {
            image_tool: false,
            ..config.clone()
        };
        let no_search = CodexConfig {
            web_search: false,
            ..config.clone()
        };
        let moved = CodexConfig {
            base_url: "http://127.0.0.1:8124/".into(),
            ..config.clone()
        };
        let one = |line: &str| Some(vec![line.to_string()]);
        assert_eq!(changes(&config, CodexLines::All), Some(Vec::new()));
        assert_eq!(
            changes(&model, CodexLines::Model),
            one("model = \"chat-c\"")
        );
        let off = one("image_generation = false");
        assert_eq!(changes(&no_images, CodexLines::ImageTool), off);
        let disabled = one("web_search = \"disabled\"");
        assert_eq!(changes(&no_search, CodexLines::WebSearch), disabled);
        let address = vec![
            "base_url = \"http://127.0.0.1:8124/v1\"".to_string(),
            "model_catalog_url = \"http://127.0.0.1:8124/v1/codex/models\"".to_string(),
        ];
        assert_eq!(changes(&moved, CodexLines::All), Some(address));
        // a choice leaves the address as it is
        assert_eq!(changes(&moved, CodexLines::Model), Some(Vec::new()));
        // the image tool's header comes back with the tool
        let headless = OWN_HOME_CONFIG.replace(
            "http_headers = { \"x-openai-actor-authorization\" = \"eremite\" }\n",
            "",
        );
        let read = |text: &str| read_codex_document(&parse_codex_config(text).unwrap());
        assert_eq!(read(&headless).map(|file| file.image_tool), Some(false));
        let with_tool = write_codex_lines(&headless, &config, CodexLines::ImageTool).unwrap();
        assert_eq!(read(&with_tool).map(|file| file.image_tool), Some(true));
        // a home that the Setup made before the web tool's feature gains it
        let template = write_codex_config(&config);
        let older = template.replace("\nstandalone_web_search = true\n", "\n");
        let completed = write_codex_lines(&older, &config, CodexLines::All);
        assert_eq!(completed, Ok(template));
    }

    /// A write keeps a config.toml's permissions and its link; a new home
    /// takes the Setup's file; a config.toml without eremite's provider and
    /// a folder of other files are refused and stay as they are.
    #[test]
    fn a_setup_writes_only_eremites_lines() {
        use std::os::unix::fs::PermissionsExt;
        let folder =
            std::env::temp_dir().join(format!("eremite-codex-test-{}", std::process::id()));
        let config = CodexConfig {
            base_url: "http://127.0.0.1:8123".into(),
            model: "chat-c".into(),
            image_tool: true,
            web_search: true,
        };
        // a home of its own whose config.toml links to a private file
        let own = folder.join("own");
        std::fs::create_dir_all(&own).unwrap();
        let kept_file = folder.join("kept.toml");
        std::fs::write(&kept_file, OWN_HOME_CONFIG).unwrap();
        let private = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(&kept_file, private).unwrap();
        std::os::unix::fs::symlink(&kept_file, own.join("config.toml")).unwrap();
        let chosen = write_codex_home(&own, &config, CodexLines::Model);
        let linked = std::fs::symlink_metadata(own.join("config.toml")).unwrap();
        let after = std::fs::read_to_string(&kept_file).unwrap();
        let mode = std::fs::metadata(&kept_file).unwrap().permissions().mode();
        // a new home takes the Setup's file, and keeps it as it is after
        let new = folder.join("new");
        let made = write_codex_home(&new, &config, CodexLines::All);
        let again = write_codex_home(&new, &config, CodexLines::All);
        let new_text = std::fs::read_to_string(new.join("config.toml")).unwrap();
        // a choice goes only into a config.toml that is there
        let none = folder.join("none");
        let unmade = write_codex_home(&none, &config, CodexLines::Model);
        let other = folder.join("other");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("config.toml"), "model = \"mine\"\n").unwrap();
        let refused = write_codex_home(&other, &config, CodexLines::All);
        let kept = std::fs::read_to_string(other.join("config.toml")).unwrap();
        // a home of its own that has no config.toml yet takes none either
        let files = folder.join("files");
        std::fs::create_dir_all(&files).unwrap();
        std::fs::write(files.join("auth.json"), "{}").unwrap();
        let refused_files = write_codex_home(&files, &config, CodexLines::All);
        let files_config = files.join("config.toml").exists();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(chosen, Ok(()));
        assert!(linked.file_type().is_symlink());
        let changed = list_changed_lines(&after, OWN_HOME_CONFIG);
        assert_eq!(changed, Some(vec!["model = \"chat-c\"".to_string()]));
        assert_eq!(mode & 0o777, 0o600);
        assert!(made.is_ok() && again.is_ok());
        assert_eq!(new_text, write_codex_config(&config));
        assert!(unmade.is_err() && !none.exists());
        assert!(refused.is_err());
        assert_eq!(kept, "model = \"mine\"\n");
        assert!(refused_files.is_err());
        assert!(!files_config);
    }

    /// The clients' settings lie beside the server's settings file, read as
    /// defaults while missing, and keep the home's folder.
    #[test]
    fn the_clients_settings_keep_the_codex_home() {
        let folder =
            std::env::temp_dir().join(format!("eremite-clients-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = find_clients_file(&folder.join("server.json"));
        let missing = read_client_settings(&file);
        let settings = ClientSettings {
            codex: CodexSettings {
                home: Some("~/.codex-local".into()),
            },
        };
        write_client_settings(&file, &settings).unwrap();
        let kept = read_client_settings(&file);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(file.file_name().unwrap(), "clients.json");
        assert_eq!(missing, Ok(ClientSettings::default()));
        assert_eq!(kept, Ok(settings));
    }

    /// A profile gains eremite's block once: at its end, then in its place,
    /// and its other lines stay as they are.
    #[test]
    fn a_shell_profile_holds_one_block_of_eremite() {
        let home = Path::new("/Users/someone");
        assert_eq!(
            find_shell_profile("/bin/zsh", home),
            Some(home.join(".zshrc"))
        );
        assert_eq!(
            find_shell_profile("/opt/bin/bash", home),
            Some(home.join(".bash_profile"))
        );
        assert_eq!(find_shell_profile("/bin/fish", home), None);
        let function = write_launch_function("CODEX_HOME=~/.codex-eremite codex");
        assert_eq!(
            function,
            "codex-eremite() { CODEX_HOME=~/.codex-eremite codex \"$@\"; }"
        );
        let first = write_profile_block("export A=1", &function);
        assert!(first.starts_with("export A=1\n\n# Begin eremite"));
        assert!(first.ends_with("# End eremite\n"));
        let again = write_profile_block(&format!("{first}export B=2\n"), "codex-eremite() { :; }");
        assert_eq!(again.matches("# Begin eremite").count(), 1);
        assert!(again.contains("codex-eremite() { :; }\n# End eremite\nexport B=2\n"));
        assert!(!again.contains("CODEX_HOME"));
        assert_eq!(
            write_profile_block("", "f() { :; }"),
            format!("\n{PROFILE_BEGIN}\nf() {{ :; }}\n{PROFILE_END}\n")
        );
        // a profile on disk takes the block, and keeps its lines
        let folder =
            std::env::temp_dir().join(format!("eremite-profile-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let profile = folder.join(".zshrc");
        std::fs::write(&profile, "alias ll='ls -l'\n").unwrap();
        add_to_profile(&profile, &function).unwrap();
        add_to_profile(&profile, &function).unwrap();
        let written = std::fs::read_to_string(&profile).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(written.starts_with("alias ll='ls -l'\n"));
        assert_eq!(written.matches(&function).count(), 1);
    }

    #[test]
    fn the_launch_line_reads_the_key_from_its_file() {
        assert_eq!(
            write_launch_line("~/.codex-eremite", None),
            "CODEX_HOME=~/.codex-eremite codex"
        );
        assert_eq!(
            write_launch_line("~/My Home", Some("~/.config/eremite/api-key")),
            "EREMITE_API_KEY=\"$(cat ~/.config/eremite/api-key)\" CODEX_HOME=~/'My Home' codex"
        );
        let model = |id: &str, kind| ServedModel {
            id: id.into(),
            kind,
            ..ServedModel::default()
        };
        let served = [
            model("chat", Kind::Chat),
            model("image", Kind::Image),
            model("ranker", Kind::Decision),
        ];
        assert_eq!(list_chat_models(&served), ["chat"]);
        assert_eq!(find_image_model(&served).as_deref(), Some("image"));
        // with two image models, the server routes the tool to neither
        let two = [model("one", Kind::Image), model("two", Kind::Image)];
        assert_eq!(find_image_model(&two), None);
    }
}
