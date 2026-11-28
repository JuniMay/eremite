//! The session panel of the Models tab: the chosen session's number and GiB,
//! how full its context window is, its text as its state holds it, and the
//! buttons that copy its text and delete its state. A switch shows the text
//! formatted or raw, in a monospaced font. Formatted, each message shows its
//! role and its token positions, its runs of text as they read, and every
//! other special token as a pill. Raw, the text reads as the session's tokens
//! do, with every special token in place. The newest text shows first;
//! earlier text scrolls above.

use eremite_status_view::session::{Message, Part, SessionText};
use eremite_status_view::status::ModelStatus;
use gpui::{
    AnyElement, ClickEvent, ClipboardItem, Context, FontWeight, IntoElement, ParentElement,
    ScrollHandle, SharedString, Styled, div, prelude::*, px, rgb, rgba,
};

use crate::bar::{BarPart, render_bar};
use crate::models::ModelsChoice;
use crate::motion::{ChoiceLook, fade_in, lay_over, show_choice};
use crate::text::format_count;
use crate::theme;
use crate::tooltip::show_on_hover;

/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;
/// The width of the panel until its edge is dragged.
const PANEL_WIDTH: f32 = 360.0;
/// The radius of the panel's corners.
const PANEL_RADIUS: f32 = 16.0;
/// The width and height of the panel's close button.
const CLOSE_SIZE: f32 = 22.0;
/// The height of a choice on the switch of the text's mode.
const SWITCH_HEIGHT: f32 = 22.0;
/// The family of the session's text and its tags: a monospaced font that
/// macOS has.
const TEXT_FONT: &str = "Menlo";
/// The size of the session's text: a step under the app's text, as Menlo's
/// letters are wider than those of the app's font.
const TEXT_SIZE: f32 = 11.0;

/// How the panel shows a session's text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextMode {
    /// Each message with its role and token positions, its runs of text as
    /// they read, and every other special token as a pill.
    #[default]
    Formatted,
    /// The text as the session's tokens read, with every special token in
    /// place.
    Raw,
}

impl TextMode {
    /// The modes, in the switch's order.
    const ALL: [TextMode; 2] = [TextMode::Formatted, TextMode::Raw];

    /// Returns the mode's name on the switch.
    fn name(self) -> &'static str {
        match self {
            TextMode::Formatted => "Formatted",
            TextMode::Raw => "Raw",
        }
    }

    /// Returns the name of the session's text in the mode, which keys the
    /// text's fade.
    fn text_name(self) -> &'static str {
        match self {
            TextMode::Formatted => "formatted-text",
            TextMode::Raw => "raw-text",
        }
    }
}

/// Returns the panel of the session at `index` of `status`, with `text`, its
/// text once the server answered. `scroll` keeps the text's scroll. A click
/// changes the choice that `choice_of` finds in the window's view `V`.
pub fn render_session_panel<V: 'static>(
    status: &ModelStatus,
    index: usize,
    text: Option<&SessionText>,
    scroll: &ScrollHandle,
    (choice, choice_of): (ModelsChoice, fn(&mut V) -> &mut ModelsChoice),
    cx: &mut Context<V>,
) -> impl IntoElement {
    let session = &status.sessions[index];
    let number = session.number;
    let text = text.filter(|text| text.session == number);
    let close = div()
        .id("close-session-panel")
        .flex_none()
        .size(px(CLOSE_SIZE))
        .rounded_full()
        .bg(rgba(theme::TRACK))
        .flex()
        .items_center()
        .justify_center()
        .text_color(rgb(theme::INK_SECONDARY))
        .child("×")
        .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
            choice_of(view).panel_closed = true;
            cx.notify();
        }));
    let header = div()
        .flex()
        .items_center()
        .gap_2()
        .child(
            div()
                .flex_none()
                .text_size(theme::NAME_SIZE)
                .font_weight(FontWeight::SEMIBOLD)
                .child(SharedString::from(format!("Session {number}"))),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .child(SharedString::from(format!(
                    "{:.2} GiB",
                    session.bytes as f64 / GIB
                ))),
        )
        .child(render_switch(choice.text_mode, choice_of, scroll, cx))
        .child(close);
    let context = text.map(|text| {
        let tip = format!(
            "{} of {} tokens of the context window",
            format_count(text.tokens as f64),
            format_count(text.context_length as f64)
        );
        let part = BarPart {
            share: text.tokens as f64 / text.context_length.max(1) as f64,
            color: theme::ACCENT,
            tip: Some(tip.clone()),
        };
        render_bar(
            ("context", number),
            vec![part],
            Some(tip),
            theme::BAR_HEIGHT,
        )
    });
    let (body, plain): (Vec<AnyElement>, String) = match (text, choice.text_mode) {
        (None, _) => (Vec::new(), String::new()),
        (Some(text), TextMode::Formatted) => (
            text.messages
                .iter()
                .enumerate()
                .map(|(index, message)| render_message(index, message).into_any_element())
                .collect(),
            write_plain_text(text),
        ),
        (Some(text), TextMode::Raw) => {
            let raw = text.write_raw_text();
            (vec![render_raw_text(raw.clone())], raw)
        }
    };
    let messages = div()
        .id("session-text")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .track_scroll(scroll)
        .flex()
        .flex_col()
        .gap_2()
        .children(body);
    // The text fades in when it arrives, and again in the other mode.
    let messages = match text {
        Some(_) => fade_in(messages, (choice.text_mode.text_name(), number)),
        None => messages.into_any_element(),
    };
    // Copy waits for the text, so that the clipboard keeps what it holds.
    let copy = render_button("copy-session", "Copy", theme::INK, theme::HAIRLINE);
    let copy = match text {
        Some(_) => copy.on_click(move |_, _, cx| {
            cx.write_to_clipboard(ClipboardItem::new_string(plain.clone()));
        }),
        None => copy.opacity(theme::DISABLED_OPACITY),
    };
    let armed = choice.delete_armed == Some(number);
    let delete = if session.busy {
        render_button(
            "delete-state",
            "Delete state",
            theme::DANGER,
            theme::DANGER_OUTLINE,
        )
        .opacity(theme::DISABLED_OPACITY)
        .block_mouse_except_scroll()
        .on_hover(show_on_hover("A request runs in this session"))
    } else if armed {
        render_button("delete-state", "Delete state", theme::GROUND, theme::DANGER)
            .bg(rgb(theme::DANGER))
            .block_mouse_except_scroll()
            .on_hover(show_on_hover("Click again to delete"))
            .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                let choice = choice_of(view);
                choice.delete_armed = None;
                choice.delete_asked = Some(number);
                cx.notify();
            }))
    } else {
        render_button(
            "delete-state",
            "Delete state",
            theme::DANGER,
            theme::DANGER_OUTLINE,
        )
        .block_mouse_except_scroll()
        .on_hover(show_on_hover("Delete the state from memory, unsaved"))
        .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
            choice_of(view).delete_armed = Some(number);
            cx.notify();
        }))
    };
    div()
        .w(px(choice.panel_width.unwrap_or(PANEL_WIDTH)))
        .flex_none()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .p_3()
        .rounded(px(PANEL_RADIUS))
        .bg(rgb(theme::PANEL))
        .border_1()
        .border_color(rgba(theme::HAIRLINE))
        .child(header)
        .children(context)
        .child(messages)
        .child(div().flex().gap_2().child(copy).child(delete))
}

/// Returns the switch of the text's modes, with `mode` chosen. A click on a
/// mode changes the choice that `choice_of` finds in the window's view `V`,
/// and `scroll` shows the newest text again. A mode keeps its size when it is
/// chosen.
fn render_switch<V: 'static>(
    mode: TextMode,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    scroll: &ScrollHandle,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let plain = ChoiceLook {
        ground: theme::GROUND,
        outline: theme::GROUND,
        ink: theme::INK,
    };
    let picked_ground = lay_over(theme::ACCENT_TINT, theme::GROUND);
    let picked = ChoiceLook {
        ground: picked_ground,
        outline: picked_ground,
        ink: theme::ACCENT,
    };
    div()
        .flex_none()
        .flex()
        .gap_0p5()
        .p_0p5()
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .border_1()
        .border_color(rgba(theme::HAIRLINE))
        .children(TextMode::ALL.map(|choice| {
            let scroll = scroll.clone();
            let button = div()
                .id(choice.name())
                .h(px(SWITCH_HEIGHT))
                .px_2p5()
                .flex()
                .items_center()
                .rounded_full()
                .text_size(theme::SMALL_TEXT_SIZE)
                .font_weight(FontWeight::MEDIUM)
                .child(choice.name())
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                    choice_of(view).text_mode = choice;
                    scroll.scroll_to_bottom();
                    cx.notify();
                }));
            show_choice(
                button,
                ("chosen-text-mode", choice as usize),
                choice == mode,
                (plain, picked),
            )
        }))
}

/// Returns a button named `id` of the panel, with `label` in `ink` inside an
/// outline of the color `outline`.
fn render_button(
    id: &'static str,
    label: &'static str,
    ink: u32,
    outline: u32,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .h(theme::BUTTON_HEIGHT)
        .px_3()
        .flex()
        .items_center()
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .border_1()
        .border_color(rgba(outline))
        .text_size(theme::TEXT_SIZE)
        .font_weight(FontWeight::MEDIUM)
        .text_color(rgb(ink))
        .child(label)
}

/// Returns a card of the session's text: white, inside a hairline.
fn render_card() -> gpui::Div {
    div()
        .flex_none()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded_lg()
        .bg(rgb(theme::GROUND))
        .border_1()
        .border_color(rgba(theme::HAIRLINE))
}

/// Returns `text` as it reads, in the monospaced font.
fn render_text(text: String) -> AnyElement {
    div()
        .font_family(TEXT_FONT)
        .text_size(px(TEXT_SIZE))
        .child(SharedString::from(text))
        .into_any_element()
}

/// Returns `raw`, the session's text as its tokens read, on one card.
fn render_raw_text(raw: String) -> AnyElement {
    render_card().child(render_text(raw)).into_any_element()
}

/// Returns the message at `index` of a session, formatted: its role and its
/// token positions, then its parts.
fn render_message(index: usize, message: &Message) -> impl IntoElement {
    let span = format!(
        "{}–{}",
        format_count(message.start as f64),
        format_count(message.end as f64)
    );
    let span_tip = format!(
        "Tokens {} to {}",
        format_count(message.start as f64),
        format_count(message.end as f64)
    );
    render_card()
        .child(
            div()
                .flex()
                .justify_between()
                .text_size(theme::LABEL_SIZE)
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(message.role.clone())),
                )
                .child(
                    div()
                        .id(("message-span", index))
                        .text_color(rgb(theme::INK_TERTIARY))
                        .child(SharedString::from(span))
                        .block_mouse_except_scroll()
                        .on_hover(show_on_hover(span_tip)),
                ),
        )
        .children(render_parts(&message.parts))
}

/// Returns the elements of a message's `parts`, formatted: each run of text
/// as it reads, without the line breaks at its ends, and the tags between two
/// runs as one row of pills. A run of only spaces and line breaks shows
/// nothing.
fn render_parts(parts: &[Part]) -> Vec<AnyElement> {
    let mut elements = Vec::new();
    let mut tags: Vec<&str> = Vec::new();
    for part in parts {
        match part {
            Part::Tag(tag) => tags.push(tag),
            Part::Text(text) => {
                let text = text.trim_matches(['\n', '\r']);
                if text.trim().is_empty() {
                    continue;
                }
                if !tags.is_empty() {
                    elements.push(render_pills(std::mem::take(&mut tags)));
                }
                elements.push(render_text(text.to_string()));
            }
        }
    }
    if !tags.is_empty() {
        elements.push(render_pills(tags));
    }
    elements
}

/// Returns `tags` as a row of pills, which wraps where the card ends.
fn render_pills(tags: Vec<&str>) -> AnyElement {
    div()
        .flex()
        .flex_wrap()
        .gap_1()
        .children(tags.into_iter().map(|tag| {
            div()
                .px_1p5()
                .rounded_md()
                .bg(rgba(theme::ACCENT_TINT))
                .text_color(rgb(theme::ACCENT))
                .font_family(TEXT_FONT)
                .text_size(theme::LABEL_SIZE)
                .child(SharedString::from(tag.to_string()))
        }))
        .into_any_element()
}

/// Returns `text` formatted as plain text, for the clipboard: each message's
/// role, then its text and its tags.
fn write_plain_text(text: &SessionText) -> String {
    text.messages
        .iter()
        .map(|message| {
            let parts: String = message
                .parts
                .iter()
                .map(|part| match part {
                    Part::Text(text) | Part::Tag(text) => text.as_str(),
                })
                .collect();
            format!("{}\n{}", message.role, parts.trim())
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plain_text_holds_each_message_with_its_tags() {
        let text = SessionText {
            session: 3,
            tokens: 9,
            context_length: 64,
            messages: vec![
                Message {
                    role: "user".into(),
                    role_token: "<user>".into(),
                    start: 0,
                    end: 4,
                    parts: vec![Part::Text("Hi.".into())],
                },
                Message {
                    role: "assistant".into(),
                    role_token: "<assistant>".into(),
                    start: 4,
                    end: 9,
                    parts: vec![Part::Tag("<think>".into()), Part::Text("Hello.".into())],
                },
            ],
        };
        assert_eq!(
            write_plain_text(&text),
            "user\nHi.\n\nassistant\n<think>Hello."
        );
    }
}
