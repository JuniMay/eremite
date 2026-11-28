//! The Settings window: the server's settings from its settings file, each
//! saved to the file when its field is done. Its Server page holds where the
//! server listens, its memory, its saved states and its waits. A setting left
//! empty leaves the server's own default. The server reads the file when it
//! starts, which Restart server at the window's foot asks of the main window.

use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};

use gpui::{
    AnyElement, App, AppContext, Bounds, ClickEvent, Context, Entity, FocusHandle, FontWeight,
    IntoElement, ParentElement, Render, SharedString, Styled, Subscription, TitlebarOptions,
    WeakEntity, Window, WindowBounds, WindowHandle, WindowOptions, div, prelude::*, px, rgb, rgba,
    size,
};
use serde_json::{Map, Value};

use crate::server_card::render_card_button;
use crate::text::render_message;
use crate::text_field::{TextField, TextFieldEvent};
use crate::theme;
use crate::window::MainWindow;

/// The window's first width.
const WINDOW_WIDTH: f32 = 640.0;
/// The window's first height: room for the Server page's groups.
const WINDOW_HEIGHT: f32 = 620.0;
/// The height of a setting's row.
const ROW_HEIGHT: f32 = 32.0;
/// The radius of a group's corners.
const GROUP_RADIUS: f32 = 10.0;
/// The width of the label of a field's unit.
const UNIT_WIDTH: f32 = 30.0;
/// What an empty field shows: the server's own default holds.
const DEFAULT_PLACEHOLDER: &str = "default";

/// What a setting holds, which says how its text reads.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SettingKind {
    /// An IPv4 address, or localhost.
    Host,
    /// A path, in the monospaced font.
    Path,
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
    /// A number of seconds: more than 0, and at most MOST_SECONDS.
    Seconds,
}

impl SettingKind {
    /// Returns the width of the field of a setting of the kind.
    fn find_field_width(self) -> f32 {
        /// The width of a field of text.
        const TEXT_WIDTH: f32 = 150.0;
        /// The width of a field of a path.
        const PATH_WIDTH: f32 = 240.0;
        /// The width of a field of a port.
        const PORT_WIDTH: f32 = 80.0;
        /// The width of a field of a number.
        const NUMBER_WIDTH: f32 = 72.0;
        match self {
            SettingKind::Host => TEXT_WIDTH,
            SettingKind::Path => PATH_WIDTH,
            SettingKind::Port => PORT_WIDTH,
            SettingKind::Number { .. } | SettingKind::Seconds => NUMBER_WIDTH,
        }
    }
}

/// A setting on the Server page.
struct SettingSpec {
    /// The group that holds it.
    group: &'static str,
    /// Its key in the settings file.
    key: &'static str,
    /// What its row says.
    label: &'static str,
    /// The unit after its field, or empty.
    unit: &'static str,
    /// What it holds.
    kind: SettingKind,
}

/// The most GiB that the server takes for a memory setting.
const MOST_MEMORY_GIB: f64 = 1024.0;
/// The fewest GiB that the server takes for the reserve.
const LEAST_RESERVE_GIB: f64 = 2.0;
/// The most GiB of the SSD that the server takes for saved states.
const MOST_STATE_DISK_GIB: f64 = 65536.0;
/// The most tokens that a context holds, and so a setting of tokens.
const MOST_TOKENS: f64 = 1048576.0;
/// The most requests that the server takes for a count of them.
const MOST_COUNT: f64 = 65536.0;
/// The most seconds that the server takes for a time.
const MOST_SECONDS: f64 = 1e6;

/// The settings of the Server page, in their groups' order.
static SERVER_SETTINGS: [SettingSpec; 12] = [
    SettingSpec {
        group: "Serving",
        key: "host",
        label: "Address",
        unit: "",
        kind: SettingKind::Host,
    },
    SettingSpec {
        group: "Serving",
        key: "port",
        label: "Port",
        unit: "",
        kind: SettingKind::Port,
    },
    SettingSpec {
        group: "Serving",
        key: "api_key_file",
        label: "API key file",
        unit: "",
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "Memory",
        key: "memory",
        label: "Memory for all models",
        unit: "GiB",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_MEMORY_GIB,
            whole: false,
        },
    },
    SettingSpec {
        group: "Memory",
        key: "reserve",
        label: "Reserve for other programs",
        unit: "GiB",
        kind: SettingKind::Number {
            least: LEAST_RESERVE_GIB,
            most: MOST_MEMORY_GIB,
            whole: false,
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "state_disk",
        label: "SSD space for states",
        unit: "GiB",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_STATE_DISK_GIB,
            whole: false,
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "state_dir",
        label: "Folder",
        unit: "",
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "Saved states",
        key: "state_disk_tokens",
        label: "Save a state from",
        unit: "tok",
        kind: SettingKind::Number {
            least: 1.0,
            most: MOST_TOKENS,
            whole: true,
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "idle_unload",
        label: "Unload an idle model after",
        unit: "s",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_SECONDS,
            whole: false,
        },
    },
    SettingSpec {
        group: "Waits",
        key: "gpu_timeout",
        label: "Longest wait for the GPU",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Waits",
        key: "http_timeout",
        label: "Longest step of a request",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Waits",
        key: "max_waiting_requests",
        label: "Most requests waiting for a model",
        unit: "",
        kind: SettingKind::Number {
            least: 1.0,
            most: MOST_COUNT,
            whole: true,
        },
    },
];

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
            title: Some("Settings".into()),
            ..TitlebarOptions::default()
        }),
        ..WindowOptions::default()
    };
    cx.open_window(options, |window, cx| {
        cx.new(|cx| SettingsWindow::new(path, main, window, cx))
    })
    .ok()
}

/// Returns the settings file at `path` as its object of settings.
pub fn read_settings_file(path: &Path) -> Result<Map<String, Value>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    match serde_json::from_str(&text) {
        Ok(Value::Object(settings)) => Ok(settings),
        Ok(_) => Err(format!("{} holds no object of settings", path.display())),
        Err(error) => Err(format!("cannot read {}: {error}", path.display())),
    }
}

/// Saves `value` as the setting `key` in the settings file at `path`, or
/// removes the key when `value` is None. The file keeps its other keys, in
/// their order. A new file takes the place of the old one at once, so that a
/// reader never sees half of it.
fn save_setting(path: &Path, key: &str, value: Option<Value>) -> Result<(), String> {
    let mut settings = read_settings_file(path)?;
    match value {
        Some(value) => {
            settings.insert(key.to_string(), value);
        }
        None => {
            settings.shift_remove(key);
        }
    }
    let mut text = serde_json::to_string_pretty(&Value::Object(settings))
        .map_err(|error| format!("cannot write the settings: {error}"))?;
    text.push('\n');
    let new = path.with_extension("json.new");
    std::fs::write(&new, text)
        .and_then(|()| std::fs::rename(&new, path))
        .map_err(|error| format!("cannot save {}: {error}", path.display()))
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
        SettingKind::Path => Ok(Some(Value::String(text.to_string()))),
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
        SettingKind::Seconds => {
            let seconds = read_number(text)?;
            if !(seconds > 0.0 && seconds <= MOST_SECONDS) {
                return Err(format!("seconds, more than 0 and up to {MOST_SECONDS}"));
            }
            Ok(Some(write_number(seconds)))
        }
    }
}

/// A setting's row on screen: its spec and its field.
struct SettingRow {
    /// The setting.
    spec: &'static SettingSpec,
    /// Its field.
    field: Entity<TextField>,
}

/// The Settings window's view.
pub struct SettingsWindow {
    /// The settings file.
    path: PathBuf,
    /// The rows of the Server page.
    rows: Vec<SettingRow>,
    /// Why the file could not be read or a setting saved, if it could not.
    trouble: Option<String>,
    /// The window's own focus, which a click outside the fields takes, so
    /// that a field's editing ends.
    focus: FocusHandle,
    /// The app's main window, which restarts the server.
    main: WeakEntity<MainWindow>,
    /// The subscriptions to the fields' editing.
    _subscriptions: Vec<Subscription>,
}

impl SettingsWindow {
    /// Returns the window's view of the settings file at `path`, in `window`.
    /// Its Restart server asks `main`, the app's main window.
    pub fn new(
        path: PathBuf,
        main: WeakEntity<MainWindow>,
        window: &mut Window,
        cx: &mut Context<SettingsWindow>,
    ) -> Self {
        let (settings, trouble) = match read_settings_file(&path) {
            Ok(settings) => (settings, None),
            Err(trouble) => (Map::new(), Some(trouble)),
        };
        let mut rows = Vec::new();
        let mut subscriptions = Vec::new();
        for spec in &SERVER_SETTINGS {
            let text = settings.get(spec.key).map(write_setting_text);
            let field = cx.new(|cx| {
                let field = TextField::new(
                    text.as_deref().unwrap_or(""),
                    DEFAULT_PLACEHOLDER,
                    window,
                    cx,
                );
                match spec.kind {
                    SettingKind::Path => field.monospaced(),
                    SettingKind::Port | SettingKind::Number { .. } | SettingKind::Seconds => {
                        field.right_aligned()
                    }
                    SettingKind::Host => field,
                }
            });
            subscriptions.push(cx.subscribe(&field, move |view, field, event, cx| {
                if let TextFieldEvent::Committed(text) = event {
                    view.save_field(spec, &field, text, cx);
                }
            }));
            rows.push(SettingRow { spec, field });
        }
        SettingsWindow {
            path,
            rows,
            trouble,
            focus: cx.focus_handle(),
            main,
            _subscriptions: subscriptions,
        }
    }

    /// Saves the text of the field of `spec`, `text`, when it reads right,
    /// and marks the field wrong when it does not.
    fn save_field(
        &mut self,
        spec: &SettingSpec,
        field: &Entity<TextField>,
        text: &str,
        cx: &mut Context<SettingsWindow>,
    ) {
        let saved = read_setting_text(spec.kind, text)
            .and_then(|value| save_setting(&self.path, spec.key, value).map(|()| true));
        let wrong = match saved {
            Ok(_) => {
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

    /// Returns the rows of `group`, in a white group of rows.
    fn render_group(&self, group: &'static str) -> impl IntoElement {
        let rows: Vec<&SettingRow> = self
            .rows
            .iter()
            .filter(|row| row.spec.group == group)
            .collect();
        let last = rows.len().saturating_sub(1);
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
                    .rounded(px(GROUP_RADIUS))
                    .bg(rgb(theme::GROUND))
                    .border_1()
                    .border_color(rgba(theme::HAIRLINE))
                    .children(rows.into_iter().enumerate().map(|(index, row)| {
                        div()
                            .h(px(ROW_HEIGHT))
                            .px_3()
                            .flex()
                            .items_center()
                            .gap_2()
                            .when(index < last, |line| {
                                line.border_b_1().border_color(rgba(theme::HAIRLINE))
                            })
                            .child(div().flex_1().min_w_0().truncate().child(row.spec.label))
                            .child(
                                div()
                                    .flex_none()
                                    .w(px(row.spec.kind.find_field_width()))
                                    .child(row.field.clone()),
                            )
                            .child(
                                div()
                                    .flex_none()
                                    .w(px(UNIT_WIDTH))
                                    .text_size(theme::SMALL_TEXT_SIZE)
                                    .text_color(rgb(theme::INK_TERTIARY))
                                    .child(row.spec.unit),
                            )
                    })),
            )
    }
}

impl Render for SettingsWindow {
    fn render(&mut self, _: &mut Window, _: &mut Context<SettingsWindow>) -> impl IntoElement {
        let mut groups: Vec<&'static str> = Vec::new();
        for spec in &SERVER_SETTINGS {
            if !groups.contains(&spec.group) {
                groups.push(spec.group);
            }
        }
        let trouble: Option<AnyElement> = self.trouble.as_ref().map(|trouble| {
            div()
                .px_2p5()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::DANGER))
                .child(SharedString::from(trouble.clone()))
                .into_any_element()
        });
        let page = div()
            .id("settings")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(theme::GAP)
            .p(theme::MARGIN)
            .children(trouble)
            .children(groups.into_iter().map(|group| self.render_group(group)))
            .when(self.rows.is_empty(), |page| {
                page.child(render_message("No settings".into()))
            });
        let main = self.main.clone();
        let restart = render_card_button("restart", "Restart server", true).on_click(
            move |_: &ClickEvent, _, cx| {
                let _ = main.update(cx, |main, cx| main.restart_server(cx));
            },
        );
        div()
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(theme::PANEL))
            .text_color(rgb(theme::INK))
            .text_size(theme::TEXT_SIZE)
            .child(page)
            .child(
                div()
                    .h(theme::FOOTER_HEIGHT)
                    .flex_none()
                    .px(theme::MARGIN)
                    .flex()
                    .items_center()
                    .justify_end()
                    .border_t_1()
                    .border_color(rgba(theme::HAIRLINE))
                    .bg(rgb(theme::GROUND))
                    .child(restart),
            )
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
        assert_eq!(read_setting_text(SettingKind::Path, "  "), Ok(None));
        assert_eq!(write_setting_text(&Value::from("~/states")), "~/states");
        assert_eq!(write_setting_text(&Value::from(32)), "32");
    }

    #[test]
    fn saving_a_setting_keeps_the_others_in_their_order() {
        let folder =
            std::env::temp_dir().join(format!("eremite-settings-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(
            &path,
            r#"{"port": 8010, "models": [{"model": "a"}], "reserve": 10, "tui": true}"#,
        )
        .unwrap();
        save_setting(&path, "reserve", Some(Value::from(12))).unwrap();
        save_setting(&path, "tui", None).unwrap();
        save_setting(&path, "state_disk", Some(Value::from(64))).unwrap();
        let saved = read_settings_file(&path).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        let keys: Vec<&str> = saved.keys().map(String::as_str).collect();
        assert_eq!(keys, ["port", "models", "reserve", "state_disk"]);
        assert_eq!(saved["reserve"], Value::from(12));
        assert_eq!(saved["models"][0]["model"], "a");
    }
}
