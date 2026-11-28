//! What the window shows while the server does not answer: a card of the
//! checks of what a start needs, of a start that runs, or of a start that
//! ended before the server answered, with its log's last lines. The window
//! adds the card's buttons.

use std::path::Path;

use gpui::{
    AnyElement, Div, FontWeight, IntoElement, ParentElement, Pixels, ScrollHandle, SharedString,
    Stateful, Styled, div, prelude::*, px, rgb, rgba, transparent_black,
};
use serde_json::Value;

use crate::scroll_bar::render_scroll_bar;
use crate::settings::{KEY_CHARS, KEY_VARIABLE, expand_home, read_server_settings};
use crate::settings_window::read_settings_file;
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::theme;

/// The width of the card.
pub const CARD_WIDTH: f32 = 520.0;
/// The radius of the card's corners.
const CARD_RADIUS: f32 = 16.0;
/// The size of a check's mark.
const MARK_SIZE: f32 = 16.0;
/// The radius of the corners of a check's row and of the log's box.
const BOX_RADIUS: f32 = 12.0;
/// The height of a line of the log: the label size's line in whole points,
/// so that the box's height holds its lines with no fraction left to scroll.
const LOG_LINE_HEIGHT: f32 = 16.0;
/// The tallest that the log's lines may stand before they scroll.
const LOG_HEIGHT: f32 = 220.0;
/// The log box's padding at its sides. At its right, it holds the box's
/// scroll bar.
const LOG_PAD: Pixels = px(12.0);

/// A check of what a start of the server needs.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    /// Whether the start has it.
    pub passed: bool,
    /// What it checks.
    pub title: String,
    /// What it found.
    pub detail: String,
}

/// Lists the checks of what a start needs: the server's program at `program`,
/// the settings file at `settings_path`, the API key, and each model's
/// folder that the models file names.
pub fn list_checks(program: Option<&Path>, settings_path: Option<&Path>) -> Vec<Check> {
    let mut checks = Vec::new();
    checks.push(match program {
        Some(program) if program.exists() => Check {
            passed: true,
            title: "Server program".into(),
            detail: program.display().to_string(),
        },
        _ => Check {
            passed: false,
            title: "Server program".into(),
            detail: "missing next to the app: make server builds it".into(),
        },
    });
    let Some(path) = settings_path else {
        checks.push(Check {
            passed: false,
            title: "Settings file".into(),
            detail: "none: HOME is not set".into(),
        });
        return checks;
    };
    let file = read_settings_file(path);
    let settings = read_server_settings(path);
    let has_port = file.as_ref().is_ok_and(|file| {
        let port = file.get("port").and_then(Value::as_u64);
        port.is_some_and(|port| u16::try_from(port).is_ok())
    });
    let file_check = |passed, detail| Check {
        passed,
        title: "Settings file".into(),
        detail,
    };
    checks.push(match (&file, &settings) {
        (Err(why), _) => file_check(false, why.clone()),
        (Ok(_), _) if !has_port => file_check(false, format!("{} has no port", path.display())),
        (Ok(_), Ok(settings)) => {
            file_check(true, format!("{} · {}", path.display(), settings.address))
        }
        // The file reads, with its port: the key's check says what fails.
        (Ok(_), Err(_)) => file_check(true, path.display().to_string()),
    });
    let key_check = |passed, detail| Check {
        passed,
        title: "API key".into(),
        detail,
    };
    let (fewest, most) = (KEY_CHARS.start(), KEY_CHARS.end());
    checks.push(match &settings {
        Ok(settings) => match &settings.key {
            Some(key) if KEY_CHARS.contains(&key.chars().count()) => {
                key_check(true, "found; it never shows".into())
            }
            Some(_) => key_check(
                false,
                format!("the server takes {fewest} to {most} characters"),
            ),
            None => key_check(
                false,
                format!(
                    "none: the settings file names no api_key_file, and {KEY_VARIABLE} is not set"
                ),
            ),
        },
        // The settings file reads, with its port: its key file does not.
        Err(why) if has_port => key_check(false, why.clone()),
        Err(_) => key_check(false, "none: the settings file gives none".into()),
    });
    if let Ok(file) = file {
        let models: Vec<(String, bool)> = file
            .get("models")
            .and_then(|models| models.as_array())
            .into_iter()
            .flatten()
            .filter_map(|model| {
                let folder = model.get("model")?.as_str()?;
                let name = model
                    .get("id")
                    .and_then(|id| id.as_str())
                    .map(str::to_string)
                    .or_else(|| {
                        Path::new(folder)
                            .file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                    })
                    .unwrap_or_else(|| folder.to_string());
                Some((name, expand_home(folder).exists()))
            })
            .collect();
        let missing: Vec<&str> = models
            .iter()
            .filter(|(_, found)| !found)
            .map(|(name, _)| name.as_str())
            .collect();
        checks.push(Check {
            passed: !models.is_empty() && missing.is_empty(),
            title: format!(
                "{} model{}",
                models.len(),
                if models.len() == 1 { "" } else { "s" }
            ),
            detail: match (models.is_empty(), missing.as_slice()) {
                (true, _) => "none in the models file".into(),
                (false, []) => "every model's folder is there".into(),
                (false, missing) => format!("no folder for {}", missing.join(", ")),
            },
        });
    }
    checks
}

/// Returns `check` as a row: a mark, green when it passed and red when not,
/// its title and what it found.
pub fn render_check(check: &Check) -> impl IntoElement {
    let (mark, color) = if check.passed {
        ("✓", theme::GENERATING_INK)
    } else {
        ("✕", theme::DANGER)
    };
    div()
        .flex()
        .items_center()
        .gap_2p5()
        .px_3()
        .py_2()
        .border_1()
        .border_color(transparent_black())
        .child(render_smooth_ground(SmoothLook {
            radius: px(BOX_RADIUS),
            fill: Some(rgb(theme::GROUND)),
            border: Some((px(1.0), rgba(theme::HAIRLINE))),
        }))
        .child(
            div()
                .flex_none()
                .size(px(MARK_SIZE))
                .rounded_full()
                .bg(rgb(color))
                .flex()
                .items_center()
                .justify_center()
                .text_color(rgb(theme::GROUND))
                .text_size(theme::LABEL_SIZE)
                .font_weight(FontWeight::BOLD)
                .child(mark),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(check.title.clone())),
                )
                .child(
                    div()
                        .truncate()
                        .text_size(theme::SMALL_TEXT_SIZE)
                        .text_color(rgb(theme::INK_SECONDARY))
                        .child(SharedString::from(check.detail.clone())),
                ),
        )
}

/// Returns `lines`, the log's last lines, in the monospaced font in a box that
/// scrolls past its tallest with `scroll`, under a scroll bar.
pub fn render_log_lines(lines: &[String], scroll: &ScrollHandle) -> impl IntoElement {
    // The box draws its ground, which stays as the lines scroll inside it.
    div()
        .debug_selector(|| "start-log".into())
        .flex()
        .flex_col()
        .border_1()
        .border_color(transparent_black())
        .child(render_smooth_ground(SmoothLook {
            radius: px(BOX_RADIUS),
            fill: Some(rgb(theme::PANEL)),
            border: Some((px(1.0), rgba(theme::HAIRLINE))),
        }))
        .child(
            div()
                .id("start-log")
                .max_h(px(LOG_HEIGHT))
                .overflow_y_scroll()
                .track_scroll(scroll)
                .px(LOG_PAD)
                .py_2()
                .font_family(theme::CODE_FONT)
                .text_size(theme::LABEL_SIZE)
                .line_height(px(LOG_LINE_HEIGHT))
                .text_color(rgb(theme::INK_SECONDARY))
                .children(lines.iter().enumerate().map(|(index, line)| {
                    div()
                        .debug_selector(move || format!("start-log-line-{index}"))
                        .child(SharedString::from(line.clone()))
                }))
                .child(render_scroll_bar("start-log", scroll, LOG_PAD)),
        )
}

/// Returns the card around `body`: white on the window's ground, in the
/// middle of the view.
pub fn render_card(body: Vec<AnyElement>) -> AnyElement {
    div()
        .flex_1()
        .flex()
        .items_center()
        .justify_center()
        .child(
            div()
                .w(px(CARD_WIDTH))
                .flex()
                .flex_col()
                .gap_3()
                .p_5()
                .rounded(px(CARD_RADIUS))
                .border_1()
                .border_color(transparent_black())
                .shadow_md()
                .child(render_smooth_ground(SmoothLook {
                    radius: px(CARD_RADIUS),
                    fill: Some(rgb(theme::GROUND)),
                    border: Some((px(1.0), rgba(theme::HAIRLINE))),
                }))
                .children(body),
        )
        .into_any_element()
}

/// Returns a button of the card named `id` with `label`: filled with the
/// accent when `primary`, else white inside a hairline.
pub fn render_card_button(id: &'static str, label: &'static str, primary: bool) -> Stateful<Div> {
    let button = div()
        .id(id)
        .h(theme::BUTTON_HEIGHT)
        .px_4()
        .flex()
        .items_center()
        .rounded_full()
        .border_1()
        .font_weight(FontWeight::MEDIUM)
        .child(label);
    if primary {
        button
            .bg(rgb(theme::ACCENT))
            .border_color(rgb(theme::ACCENT))
            .text_color(rgb(theme::GROUND))
    } else {
        button
            .bg(rgb(theme::GROUND))
            .border_color(rgba(theme::HAIRLINE))
            .text_color(rgb(theme::INK))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Context, Render, TestAppContext, Window};

    /// A view of the log box with one long line.
    struct LongLine(ScrollHandle);

    impl Render for LongLine {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let line = "states: saved states in ~/.eremite/states: 4 (0.4 GiB of 32.0 GiB); \
                        4 of them, 416183 tokens, for the models here"
                .to_string();
            div().size_full().flex().child(render_card(vec![
                render_log_lines(&[line], &self.0).into_any_element(),
            ]))
        }
    }

    /// A line longer than the box is wide wraps before the box's padding at
    /// its right, where the scroll bar's thumb sits, so that the thumb never
    /// covers it.
    #[gpui::test]
    fn a_long_log_line_wraps_before_the_bar_gutter(cx: &mut TestAppContext) {
        let (view, cx) = cx.add_window_view(|_, _| LongLine(ScrollHandle::new()));
        let lines = cx.debug_bounds("start-log").expect("the box showed");
        let line = cx
            .debug_bounds("start-log-line-0")
            .expect("the line showed");
        assert!(
            line.right() <= lines.right() - LOG_PAD,
            "the line ends at {:?}, the box at {:?}",
            line.right(),
            lines.right()
        );
        // One line of the label size stands 16 points or so: a wrapped line,
        // twice that at least.
        assert!(line.size.height >= px(30.0), "{:?} tall", line.size.height);
        // the box's ground takes no room among the lines: one line fits
        let scroll = view.read_with(cx, |view, _| view.0.clone());
        assert_eq!(scroll.max_offset().height, px(0.0));
    }

    #[test]
    fn the_checks_name_what_a_start_lacks() {
        let folder = std::env::temp_dir().join(format!("eremite-card-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, r#"{"port": 8010}"#).unwrap();
        let models = format!(
            r#"{{"models": [{{"model": "{}", "id": "here"}},
                {{"model": "/no/such/folder", "id": "gone"}}]}}"#,
            folder.display()
        );
        std::fs::write(folder.join("models.json"), models).unwrap();
        let settings = crate::settings::read_server_settings(&path).ok();
        let checks = list_checks(Some(&folder.join("no-program")), Some(&path));
        // the server takes a key of 16 to 256 characters, and a key file that
        // it cannot read fails the key, not the settings file
        let key_file = folder.join("api-key");
        let with_key = format!(
            r#"{{"port": 8010, "api_key_file": "{}"}}"#,
            key_file.display()
        );
        std::fs::write(&path, &with_key).unwrap();
        std::fs::write(&key_file, "short\n").unwrap();
        let short = list_checks(None, Some(&path));
        std::fs::write(&key_file, "a-key-of-twenty-chars\n").unwrap();
        let whole = list_checks(None, Some(&path));
        std::fs::remove_file(&key_file).unwrap();
        let missing = list_checks(None, Some(&path));
        std::fs::remove_dir_all(&folder).unwrap();
        let read = |checks: &[Check], at: usize| {
            let check = &checks[at];
            (check.title.clone(), check.passed)
        };
        let settings_file = ("Settings file".to_string(), true);
        assert_eq!(read(&short, 1), settings_file);
        assert_eq!(read(&short, 2), ("API key".into(), false));
        assert!(short[2].detail.contains("16 to 256"), "{}", short[2].detail);
        assert_eq!(read(&whole, 2), ("API key".into(), true));
        assert_eq!(read(&missing, 1), settings_file);
        assert_eq!(read(&missing, 2), ("API key".into(), false));
        assert!(
            missing[2].detail.contains("cannot read"),
            "{}",
            missing[2].detail
        );
        let passed: Vec<(&str, bool)> = checks
            .iter()
            .map(|check| (check.title.as_str(), check.passed))
            .collect();
        assert_eq!(
            passed,
            [
                ("Server program", false),
                ("Settings file", true),
                (
                    "API key",
                    settings.as_ref().is_some_and(|s| s.key.is_some())
                ),
                ("2 models", false)
            ]
        );
        assert_eq!(checks[3].detail, "no folder for gone");
    }
}
