//! The Settings window's Clients page: a new Codex home whose config.toml
//! sends Codex's model, image and search calls to this server, as
//! docs/codex.md's Setup gives it. The page writes only into the new home,
//! and never over a config.toml that it did not write.

use std::path::Path;

use gpui::{
    AnyElement, ClickEvent, ClipboardItem, Context, ElementId, Entity, FontWeight, IntoElement,
    ParentElement, SharedString, Styled, Subscription, Window, div, prelude::*, px, rgb, rgba,
};

use super::{
    CHIP_HEIGHT, IconShape, SettingsWindow, read_settings_file, render_group_box,
    render_setting_line,
};
use crate::feed::{Kind, ServedModel};
use crate::motion::show_choice;
use crate::server_card::render_card_button;
use crate::settings::{expand_home, read_server_settings};
use crate::text_field::{TextField, TextFieldEvent};
use crate::theme;
use crate::window::list_toggle_looks;

/// The page's icon: a terminal with a prompt.
pub(super) static CLIENTS_ICON: [IconShape; 3] = [
    IconShape::Box(2.5, 3.5, 15.0, 13.0, 2.5),
    IconShape::Line(&[(6.0, 8.0), (8.5, 10.0), (6.0, 12.0)]),
    IconShape::Line(&[(10.0, 12.5), (14.0, 12.5)]),
];

/// The folder of the new Codex home until another is typed: a home of its
/// own beside Codex's own.
const DEFAULT_CODEX_HOME: &str = "~/.codex-eremite";
/// The first line of a config.toml that the page writes, by which it knows
/// the file as its own and may write it again.
const WRITTEN_MARK: &str = "# Written by eremite's desktop app, which writes it again at Set up.";
/// The environment variable from which Codex reads the server's API key.
const KEY_VARIABLE: &str = "EREMITE_API_KEY";
/// The width of the field of the new home's folder.
const HOME_FIELD_WIDTH: f32 = 240.0;
/// The width of a row of chips.
const CHIPS_WIDTH: f32 = 240.0;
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
        "live"
    } else {
        "disabled"
    };
    let mut lines = vec![
        WRITTEN_MARK.to_string(),
        "model_provider = \"eremite\"".to_string(),
        format!("model = {}", quote_toml(&config.model)),
        format!("web_search = {}", quote_toml(web_search)),
        String::new(),
        "[model_providers.eremite]".to_string(),
        "name = \"eremite\"".to_string(),
        format!("base_url = {}", quote_toml(&format!("{base}/v1"))),
        format!("env_key = {}", quote_toml(KEY_VARIABLE)),
        "wire_api = \"responses\"".to_string(),
        format!(
            "model_catalog_url = {}",
            quote_toml(&format!("{base}/v1/codex/models"))
        ),
    ];
    if config.web_search {
        lines.push("supports_standalone_web_search = true".to_string());
    }
    if config.image_tool {
        lines.push("http_headers = { \"x-openai-actor-authorization\" = \"eremite\" }".to_string());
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

/// Writes `text`, a config.toml, into the Codex home at `home`, which it
/// makes when it is missing. Writes only into a missing or empty folder, or
/// over a config.toml that the page wrote: a folder that holds other files
/// may be a Codex home of its own. A new file takes the place of the old one
/// at once.
pub(super) fn set_up_codex_home(home: &Path, text: &str) -> Result<(), String> {
    let path = home.join("config.toml");
    match std::fs::read_to_string(&path) {
        Ok(old) if old.lines().next() == Some(WRITTEN_MARK) => {}
        Ok(_) => {
            return Err(format!(
                "{} holds a config.toml of its own: choose a new folder",
                home.display()
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let holds_files = std::fs::read_dir(home)
                .map(|mut entries| entries.next().is_some())
                .unwrap_or(false);
            if holds_files {
                return Err(format!(
                    "{} holds other files: choose a new folder",
                    home.display()
                ));
            }
        }
        Err(error) => return Err(format!("cannot read {}: {error}", path.display())),
    }
    std::fs::create_dir_all(home)
        .map_err(|error| format!("cannot make {}: {error}", home.display()))?;
    let new = path.with_extension("toml.new");
    std::fs::write(&new, text)
        .and_then(|()| std::fs::rename(&new, &path))
        .map_err(|error| format!("cannot write {}: {error}", path.display()))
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

/// The Clients page's choices for the new Codex home.
pub(super) struct CodexChoice {
    /// The field of the new home's folder.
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
    /// The server's base URL, from the settings file.
    base_url: Option<String>,
    /// The server's API key file, as the settings file names it.
    key_file: Option<String>,
    /// What the last Set up did: the file that it wrote, or why it could
    /// not.
    outcome: Option<Result<String, String>>,
    /// The subscription to the field's editing.
    _home_changes: Subscription,
}

impl CodexChoice {
    /// Returns the choices with the home's folder at its default and the web
    /// search on, in `window`.
    pub(super) fn new(window: &mut Window, cx: &mut Context<SettingsWindow>) -> CodexChoice {
        let home = cx.new(|cx| TextField::new(DEFAULT_CODEX_HOME, "", window, cx).monospaced());
        let home_changes = cx.subscribe(&home, |view, _, event, cx| {
            if let (TextFieldEvent::Changed(text), Some(codex)) = (event, &mut view.codex) {
                codex.home_text = text.clone();
                codex.outcome = None;
                cx.notify();
            }
        });
        CodexChoice {
            home,
            home_text: DEFAULT_CODEX_HOME.to_string(),
            model: None,
            image_tool: None,
            web_search: true,
            base_url: None,
            key_file: None,
            outcome: None,
            _home_changes: home_changes,
        }
    }

    /// Reads the server's base URL and API key file from the settings file
    /// at `path`.
    pub(super) fn read_server(&mut self, path: &Path) {
        self.base_url = read_server_settings(path)
            .ok()
            .map(|settings| settings.base_url);
        self.key_file = read_settings_file(path).ok().and_then(|settings| {
            let file = settings.get("api_key_file")?.as_str()?;
            Some(file.to_string())
        });
    }

    /// Returns the config that the choices ask for, with the models that
    /// `served` gives; None while the server serves no chat model or the
    /// settings file gives no address.
    fn plan(&self, served: &[ServedModel]) -> Option<CodexConfig> {
        let chats = list_chat_models(served);
        let model = self
            .model
            .clone()
            .filter(|model| chats.contains(model))
            .or_else(|| chats.first().cloned())?;
        let image = find_image_model(served).is_some();
        Some(CodexConfig {
            base_url: self.base_url.clone()?,
            model,
            image_tool: image && self.image_tool.unwrap_or(true),
            web_search: self.web_search,
        })
    }
}

/// Returns a chip named `key` that says `label`, in the accent when
/// `picked`, which calls `pick` when clicked.
fn render_chip(
    key: String,
    (label, picked): (SharedString, bool),
    pick: impl Fn(&mut SettingsWindow, &mut Context<SettingsWindow>) + 'static,
    cx: &mut Context<SettingsWindow>,
) -> AnyElement {
    let chosen = ElementId::Name(format!("chosen-{key}").into());
    let chip = div()
        .id(ElementId::Name(key.into()))
        .flex_none()
        .h(px(CHIP_HEIGHT))
        .px_2p5()
        .flex()
        .items_center()
        .rounded_full()
        .border_1()
        .text_size(theme::SMALL_TEXT_SIZE)
        .font_weight(FontWeight::MEDIUM)
        .child(label)
        .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
            pick(view, cx);
            cx.notify();
        }));
    show_choice(chip, chosen, picked, list_toggle_looks())
}

/// Returns `chips` in a row as wide as a path's field, at its right end.
fn render_chip_row(chips: Vec<AnyElement>) -> AnyElement {
    div()
        .flex()
        .justify_end()
        .gap_1p5()
        .children(chips)
        .into_any_element()
}

/// Returns `text` in the monospaced font, in a white box.
fn render_code(text: String) -> impl IntoElement {
    div()
        .p_2p5()
        .rounded(px(CODE_RADIUS))
        .bg(rgb(theme::GROUND))
        .border_1()
        .border_color(rgba(theme::HAIRLINE))
        .font_family(theme::CODE_FONT)
        .text_size(theme::SMALL_TEXT_SIZE)
        .child(SharedString::from(text))
}

impl SettingsWindow {
    /// Writes the new Codex home's config.toml, as the Clients page's choices
    /// ask, and keeps what it did.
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
            Err("the new home needs a folder".to_string())
        } else {
            let text = write_codex_config(&config);
            set_up_codex_home(&expand_home(&home), &text)
                .map(|()| format!("{}/config.toml", home.trim_end_matches('/')))
        };
        codex.outcome = Some(outcome);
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

    /// Returns the Clients page: the setup of a new Codex home, with its
    /// folder; what the home gets, from the served models; the command that
    /// starts Codex with it; and the config.toml that it writes.
    pub(super) fn render_clients_page(&self, cx: &mut Context<SettingsWindow>) -> Vec<AnyElement> {
        let Some(codex) = &self.codex else {
            return Vec::new();
        };
        let served = self.list_served(cx);
        let plan = codex.plan(&served);
        let setup = render_card_button("codex-setup", "Set up", true)
            .when(plan.is_none(), |button| {
                button.opacity(theme::DISABLED_OPACITY)
            })
            .when(plan.is_some(), |button| {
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
                            .child("A new Codex home, whose calls go to this server. Codex's own home stays as it is."),
                    ),
            )
            .child(div().flex_none().child(setup));
        let home = render_setting_line(
            "New Codex home",
            (codex.home.clone().into_any_element(), HOME_FIELD_WIDTH),
            "",
        );
        let codex_group = render_group_box(
            "Codex",
            vec![offer.into_any_element(), home.into_any_element()],
        );
        let chats = list_chat_models(&served);
        let chosen_model = plan.as_ref().map(|plan| plan.model.clone());
        let model_chips: Vec<AnyElement> = chats
            .iter()
            .enumerate()
            .map(|(index, id)| {
                let picked = chosen_model.as_ref() == Some(id);
                let pick = id.clone();
                render_chip(
                    format!("codex-model-{index}"),
                    (SharedString::from(id.clone()), picked),
                    move |view, _| {
                        if let Some(codex) = &mut view.codex {
                            codex.model = Some(pick.clone());
                            codex.outcome = None;
                        }
                    },
                    cx,
                )
            })
            .collect();
        let models = render_setting_line(
            "Default model",
            (render_chip_row(model_chips), CHIPS_WIDTH),
            "",
        );
        let image_tool = plan.as_ref().is_some_and(|plan| plan.image_tool);
        let mut image_chips = Vec::new();
        if let Some(image) = find_image_model(&served) {
            image_chips.push(render_chip(
                "codex-image-on".to_string(),
                (SharedString::from(image), image_tool),
                |view, _| {
                    if let Some(codex) = &mut view.codex {
                        codex.image_tool = Some(true);
                        codex.outcome = None;
                    }
                },
                cx,
            ));
        }
        image_chips.push(render_chip(
            "codex-image-off".to_string(),
            ("off".into(), !image_tool),
            |view, _| {
                if let Some(codex) = &mut view.codex {
                    codex.image_tool = Some(false);
                    codex.outcome = None;
                }
            },
            cx,
        ));
        let images = render_setting_line(
            "Image tool",
            (render_chip_row(image_chips), CHIPS_WIDTH),
            "",
        );
        let search_chips = [("on", true), ("off", false)]
            .into_iter()
            .map(|(label, on)| {
                render_chip(
                    format!("codex-search-{label}"),
                    (label.into(), codex.web_search == on),
                    move |view, _| {
                        if let Some(codex) = &mut view.codex {
                            codex.web_search = on;
                            codex.outcome = None;
                        }
                    },
                    cx,
                )
            })
            .collect();
        let search = render_setting_line(
            "Web search",
            (render_chip_row(search_chips), CHIPS_WIDTH),
            "",
        );
        let gets = render_group_box(
            "What the new home gets",
            vec![
                models.into_any_element(),
                images.into_any_element(),
                search.into_any_element(),
            ],
        );
        let line = write_launch_line(codex.home_text.trim(), codex.key_file.as_deref());
        let copied = line.clone();
        let copy = render_card_button("codex-copy", "Copy", false).on_click(
            move |_: &ClickEvent, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()));
            },
        );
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
                    .child(div().flex_1().min_w_0().child(render_code(line)))
                    .child(div().flex_none().child(copy)),
            );
        let outcome = codex.outcome.as_ref().map(|outcome| {
            let (text, ink) = match outcome {
                Ok(file) => (format!("Wrote {file}"), theme::INK_SECONDARY),
                Err(why) => (format!("Set up: {why}"), theme::DANGER),
            };
            div()
                .px_2p5()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(ink))
                .child(SharedString::from(text))
                .into_any_element()
        });
        let file = plan.map(|plan| {
            div()
                .flex()
                .flex_col()
                .gap_1p5()
                .child(
                    div()
                        .px_2p5()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(theme::INK_SECONDARY))
                        .child("config.toml"),
                )
                .child(render_code(write_codex_config(&plan)))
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

    /// The file follows docs/codex.md's Setup, and leaves out the image and
    /// search lines that are off.
    #[test]
    fn a_codex_home_gets_the_setup_of_the_docs() {
        let mut config = CodexConfig {
            base_url: "http://127.0.0.1:8000".into(),
            model: "a \"model\"".into(),
            image_tool: true,
            web_search: true,
        };
        let text = write_codex_config(&config);
        assert!(text.starts_with(WRITTEN_MARK));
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

    #[test]
    fn a_setup_writes_only_its_own_config() {
        let folder =
            std::env::temp_dir().join(format!("eremite-codex-test-{}", std::process::id()));
        let home = folder.join("home");
        let written = set_up_codex_home(&home, &format!("{WRITTEN_MARK}\nmodel = \"a\"\n"));
        // the page writes its own file again
        let again = set_up_codex_home(&home, &format!("{WRITTEN_MARK}\nmodel = \"b\"\n"));
        let text = std::fs::read_to_string(home.join("config.toml")).unwrap();
        let other = folder.join("other");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("config.toml"), "model = \"mine\"\n").unwrap();
        let refused = set_up_codex_home(&other, &format!("{WRITTEN_MARK}\n"));
        let kept = std::fs::read_to_string(other.join("config.toml")).unwrap();
        // a home of its own that has no config.toml yet takes none either
        let own = folder.join("own");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::write(own.join("auth.json"), "{}").unwrap();
        let refused_own = set_up_codex_home(&own, &format!("{WRITTEN_MARK}\n"));
        let own_config = own.join("config.toml").exists();
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(written.is_ok() && again.is_ok());
        assert!(text.contains("model = \"b\""));
        assert!(refused.is_err());
        assert_eq!(kept, "model = \"mine\"\n");
        assert!(refused_own.is_err());
        assert!(!own_config);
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
