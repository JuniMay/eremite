//! The session panel of the Models tab: the chosen session's number and GiB,
//! how full its context window is, with a mark at each of its snapshots, its
//! text as its state holds it, and the
//! buttons that copy its text, unload its state to the SSD and delete its
//! state. A switch shows the text
//! formatted or raw, in a monospaced font. Formatted, each message shows its
//! role and its token positions, then its text as it reads, with every other
//! special token in line, in the accent on a tinted ground. Raw, the text
//! reads as the session's tokens do, with every special token in place. The
//! newest text shows first; earlier text scrolls above.

use std::ops::Range;
use std::rc::Rc;

use eremite_status_view::session::{Message, Part, SessionText};
use eremite_status_view::status::{ModelStatus, Place, Session, Snapshot};
use gpui::{
    AnyElement, Bounds, ClickEvent, ClipboardItem, Context, FontWeight, HighlightStyle,
    IntoElement, ParentElement, Pixels, ScrollHandle, SharedString, Styled, StyledText, Window,
    canvas, div, fill, point, prelude::*, px, relative, rgb, rgba, size, transparent_black,
};

use crate::bar::{BarPart, render_bar};
use crate::models::{
    ModelsChoice, StateChange, TICK_HALO, TICK_HOVER_WIDTH, TICK_SIZE, describe_snapshot,
};
use crate::motion::fade_in;
use crate::scroll_bar::render_scroll_bar;
use crate::segmented::{SegmentPick, SegmentedLook, render_segmented};
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::text::format_count;
use crate::theme;
use crate::tooltip::show_on_hover;

/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;
/// The width of the panel until its edge is dragged.
const PANEL_WIDTH: f32 = 360.0;
/// The radius of the panel's corners.
const PANEL_RADIUS: f32 = 16.0;
/// The radius of a message's card's corners.
const MESSAGE_RADIUS: f32 = 8.0;
/// The panel's padding. At the right of the text, it holds the text's scroll
/// bar.
const PANEL_PAD: Pixels = px(12.0);
/// The width and height of the panel's close button.
const CLOSE_SIZE: f32 = 22.0;
/// The size of the session's text: a step under the app's text, as Menlo's
/// letters are wider than those of the app's font.
const TEXT_SIZE: f32 = 11.0;
/// The reach of a tag's ground above and below its letters, in points: room
/// so that the letters keep off its edges, short of the next line's ground.
const TAG_GROUND_HEIGHT_PAD: f32 = 2.0;
/// The reach of a tag's ground past its first and last letters, in points,
/// so that its round corners do not cut them.
const TAG_GROUND_SIDE_PAD: f32 = 1.0;
/// The radius of a tag's ground: round, as the app's pills, at a line's size.
const TAG_GROUND_RADIUS: f32 = 3.0;

/// How the panel shows a session's text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextMode {
    /// Each message with its role and token positions, then its text as it
    /// reads, with every other special token in line on a tinted ground.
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
    (text, scroll): (Option<&SessionText>, &ScrollHandle),
    (choice, choice_of): (ModelsChoice, fn(&mut V) -> &mut ModelsChoice),
    (window, cx): (&mut Window, &mut Context<V>),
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
                .child(SharedString::from(match session.place {
                    Place::Ssd => format!("on the SSD · {:.2} GiB", session.bytes as f64 / GIB),
                    Place::Memory | Place::Other => {
                        format!("{:.2} GiB", session.bytes as f64 / GIB)
                    }
                })),
        )
        .child(render_switch(
            choice.text_mode,
            (choice_of, scroll),
            (window, cx),
        ))
        .child(close);
    let context = text.map(|text| render_context_bar(session, text));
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
        .mr(-PANEL_PAD)
        .pr(PANEL_PAD)
        .flex()
        .flex_col()
        .gap_2()
        .children(body)
        .child(render_scroll_bar("session-text", scroll, PANEL_PAD));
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
    // Why the buttons that change the state do nothing, when they do nothing.
    let delete_refusal = session.busy.then_some("A request runs in this session");
    let unload_refusal = delete_refusal
        .or_else(|| (session.place != Place::Memory).then_some("The state is on the SSD only"))
        .or_else(|| {
            status
                .state_disk
                .is_none()
                .then_some("The server saves no states on the SSD")
        });
    // What a click on Delete state deletes.
    let delete_tip = match session.place {
        Place::Ssd => "Delete the saved state from the SSD",
        Place::Memory | Place::Other => "Delete the state from memory, unsaved",
    };
    let unload = render_button("unload-state", "Unload", theme::INK, theme::HAIRLINE)
        .block_mouse_except_scroll();
    let unload = match unload_refusal {
        Some(reason) => unload
            .opacity(theme::DISABLED_OPACITY)
            .on_hover(show_on_hover(reason)),
        None => unload
            .on_hover(show_on_hover(
                "Save the state on the SSD and free its memory",
            ))
            .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                let choice = choice_of(view);
                choice.delete_armed = None;
                choice.change_asked = Some((number, StateChange::Unload));
                cx.notify();
            })),
    };
    let armed = choice.delete_armed == Some(number);
    let delete = if let Some(reason) = delete_refusal {
        render_button(
            "delete-state",
            "Delete state",
            theme::DANGER,
            theme::DANGER_OUTLINE,
        )
        .opacity(theme::DISABLED_OPACITY)
        .block_mouse_except_scroll()
        .on_hover(show_on_hover(reason))
    } else if armed {
        render_button("delete-state", "Delete state", theme::GROUND, theme::DANGER)
            .bg(rgb(theme::DANGER))
            .block_mouse_except_scroll()
            .on_hover(show_on_hover("Click again to delete"))
            .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                let choice = choice_of(view);
                choice.delete_armed = None;
                choice.change_asked = Some((number, StateChange::Delete));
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
        .on_hover(show_on_hover(delete_tip))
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
        .p(PANEL_PAD)
        .border_1()
        .border_color(transparent_black())
        .child(render_smooth_ground(SmoothLook {
            radius: px(PANEL_RADIUS),
            fill: Some(rgb(theme::PANEL)),
            border: Some((px(1.0), rgba(theme::HAIRLINE))),
        }))
        .child(header)
        .children(context)
        .child(messages)
        .child(div().flex().gap_2().child(copy).child(unload).child(delete))
}

/// Returns the switch of the text's modes, with `mode` chosen. A click on a
/// mode changes the choice that `choice_of` finds in the window's view `V`,
/// and `scroll` shows the newest text again. A mode keeps its size when it is
/// chosen.
fn render_switch<V: 'static>(
    mode: TextMode,
    (choice_of, scroll): (fn(&mut V) -> &mut ModelsChoice, &ScrollHandle),
    (window, cx): (&mut Window, &mut Context<V>),
) -> impl IntoElement {
    let labels = TextMode::ALL.map(|choice| SharedString::from(choice.name()));
    let look = SegmentedLook {
        chosen: TextMode::ALL.iter().position(|&choice| choice == mode),
    };
    let scroll = scroll.clone();
    let pick: SegmentPick<V> = Rc::new(move |view, place, _, cx| {
        if let Some(&choice) = TextMode::ALL.get(place) {
            choice_of(view).text_mode = choice;
            scroll.scroll_to_bottom();
            cx.notify();
        }
    });
    render_segmented("text-mode", &labels, look, pick, (window, cx))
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
        .debug_selector(move || id.to_string())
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

/// Returns the bar of how much of the model's context window the tokens of
/// `session`, whose text is `text`, fill, with a mark at each of its
/// snapshots.
fn render_context_bar(session: &Session, text: &SessionText) -> AnyElement {
    let tip = format!(
        "{} of {} tokens of the context window",
        format_count(text.tokens as f64),
        format_count(text.context_length as f64)
    );
    let length = text.context_length.max(1);
    let part = BarPart {
        share: text.tokens as f64 / length as f64,
        color: theme::ACCENT,
        tip: Some(tip.clone()),
    };
    let bar = render_bar(
        ("context", session.number),
        vec![part],
        Some(tip),
        theme::BAR_HEIGHT,
    );
    let marks = session
        .snapshots
        .iter()
        .filter(|snapshot| snapshot.position > 0)
        .enumerate()
        .map(|(index, snapshot)| render_snapshot_mark(index, snapshot, length));
    div()
        .relative()
        .child(bar)
        .children(marks)
        .into_any_element()
}

/// Returns the mark of `snapshot`, the snapshot at `index`, on the context
/// bar of a window of `length` tokens: a dark tick in a white halo, as the
/// tree's, centered on the bar at the snapshot's position. Resting the
/// pointer on it tells the snapshot's kind and position.
fn render_snapshot_mark(index: usize, snapshot: &Snapshot, length: u64) -> impl IntoElement {
    let share = snapshot.position.min(length) as f32 / length as f32;
    let tick = div()
        .w(px(TICK_SIZE.0))
        .h_full()
        .rounded_full()
        .bg(rgb(theme::INK));
    let halo = div()
        .h_full()
        .p(px(TICK_HALO))
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .child(tick);
    let overhang = (TICK_SIZE.1 - f32::from(theme::BAR_HEIGHT)) / 2.0 + TICK_HALO;
    div()
        .id(("context-snapshot", index))
        .debug_selector(move || format!("context-snapshot-{index}"))
        .absolute()
        .left(relative(share))
        .ml(px(-TICK_HOVER_WIDTH / 2.0))
        .top(px(-overhang))
        .bottom(px(-overhang))
        .w(px(TICK_HOVER_WIDTH))
        .flex()
        .justify_center()
        .child(halo)
        .block_mouse_except_scroll()
        .on_hover(show_on_hover(describe_snapshot(
            snapshot.kind,
            snapshot.position,
        )))
}

/// Returns a card of the session's text: white, inside a hairline.
fn render_card() -> gpui::Div {
    div()
        .flex_none()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .border_1()
        .border_color(transparent_black())
        .child(render_smooth_ground(SmoothLook {
            radius: px(MESSAGE_RADIUS),
            fill: Some(rgb(theme::GROUND)),
            border: Some((px(1.0), rgba(theme::HAIRLINE))),
        }))
}

/// Returns `text` as it reads, in the monospaced font.
fn render_text(text: String) -> AnyElement {
    div()
        .font_family(theme::CODE_FONT)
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
        .child(render_parts(&message.parts))
}

/// Returns a message's `parts` as one text: its runs of text as they read,
/// and its tags in their places, each with its byte range in the text. The
/// line breaks at the text's ends go.
fn join_parts(parts: &[Part]) -> (String, Vec<Range<usize>>) {
    let mut joined = String::new();
    let mut tags = Vec::new();
    for part in parts {
        match part {
            Part::Text(run) => joined.push_str(run),
            Part::Tag(tag) => {
                let start = joined.len();
                joined.push_str(tag);
                tags.push(start..joined.len());
            }
        }
    }
    let breaks = ['\n', '\r'];
    let start = joined.len() - joined.trim_start_matches(breaks).len();
    let end = joined.trim_end_matches(breaks).len().max(start);
    let tags = tags
        .into_iter()
        .map(|tag| tag.start.max(start) - start..tag.end.min(end).max(start) - start)
        .filter(|tag| !tag.is_empty())
        .collect();
    (joined[start..end].to_string(), tags)
}

/// Returns a message's `parts`, formatted: one text in the monospaced font,
/// as it reads, with its tags in line, in the accent on a tinted ground. A
/// tag that a line break cuts keeps the accent but no ground.
fn render_parts(parts: &[Part]) -> AnyElement {
    let (joined, tags) = join_parts(parts);
    let ink = HighlightStyle {
        color: Some(rgb(theme::ACCENT).into()),
        ..Default::default()
    };
    let styled = StyledText::new(joined).with_highlights(tags.iter().map(|tag| (tag.clone(), ink)));
    let layout = styled.layout().clone();
    // The grounds go behind the text, once the text has its lines.
    let grounds = canvas(
        |_, _, _| {},
        move |_, _, window, _| {
            let line_height = layout.line_height();
            let height = px(TEXT_SIZE + 2.0 * TAG_GROUND_HEIGHT_PAD);
            for tag in &tags {
                let start = layout.position_for_index(tag.start);
                let end = layout.position_for_index(tag.end);
                let (Some(start), Some(end)) = (start, end) else {
                    continue;
                };
                if start.y != end.y {
                    continue;
                }
                let side = px(TAG_GROUND_SIDE_PAD);
                let origin = point(start.x - side, start.y + (line_height - height) / 2.0);
                let ground = Bounds::new(origin, size(end.x - start.x + side * 2.0, height));
                window.paint_quad(
                    fill(ground, rgba(theme::ACCENT_TINT)).corner_radii(px(TAG_GROUND_RADIUS)),
                );
            }
        },
    )
    .absolute()
    .size_full();
    div()
        .relative()
        .font_family(theme::CODE_FONT)
        .text_size(px(TEXT_SIZE))
        .child(grounds)
        .child(styled)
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
    use eremite_status_view::status::StateDisk;
    use gpui::{Modifiers, Pixels, Render, TestAppContext};

    /// The width of the tests' cards: room for a message on one line.
    const CARD_WIDTH: f32 = 600.0;

    /// A view of one message's card, for the tests.
    struct MessageCard(Message);

    impl Render for MessageCard {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let card = div()
                .debug_selector(|| "card".into())
                .child(render_message(0, &self.0));
            div().w(px(CARD_WIDTH)).child(card)
        }
    }

    /// Returns a message of the assistant made of `parts`.
    fn write_assistant_message(parts: Vec<Part>) -> Message {
        Message {
            role: "assistant".into(),
            role_token: "<assistant>".into(),
            start: 0,
            end: 3,
            parts,
        }
    }

    /// Returns the height of the card of `message`, laid out in a test window.
    fn measure_card(message: Message, cx: &mut TestAppContext) -> Pixels {
        let (_, cx) = cx.add_window_view(|_, _| MessageCard(message));
        let card = cx.debug_bounds("card").expect("the card showed");
        card.size.height
    }

    /// A view of a session's context bar, for the tests.
    struct ContextBar(Session, SessionText);

    impl Render for ContextBar {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .w(px(CARD_WIDTH))
                .child(render_context_bar(&self.0, &self.1))
        }
    }

    /// The context bar marks each snapshot of the session where its position
    /// lies in the context window.
    #[gpui::test]
    fn the_context_bar_marks_each_snapshot_at_its_position(cx: &mut TestAppContext) {
        let session: Session = serde_json::from_value(serde_json::json!({
            "session": 3, "tokens": 48,
            "snapshots": [{"position": 16, "kind": "branch"},
                          {"position": 48, "kind": "prompt_end"}]
        }))
        .unwrap();
        let length = 64;
        let text = SessionText {
            session: 3,
            tokens: 48,
            context_length: length,
            messages: Vec::new(),
        };
        let (_, cx) = cx.add_window_view(|_, _| ContextBar(session, text));
        for (selector, position) in [("context-snapshot-0", 16), ("context-snapshot-1", 48)] {
            let mark = cx.debug_bounds(selector).expect("the mark showed");
            let middle = f32::from(mark.origin.x + mark.size.width / 2.0);
            let wanted = CARD_WIDTH * position as f32 / length as f32;
            assert!(
                (middle - wanted).abs() < 1.0,
                "{selector} at {middle}, not {wanted}"
            );
        }
    }

    /// A view of the panel of a model's first session, for the tests, with the
    /// Models tab's choice that the panel's clicks change and the scroll of
    /// the session's text.
    struct Panel(ModelStatus, ModelsChoice, ScrollHandle);

    impl Render for Panel {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let choice_of: fn(&mut Panel) -> &mut ModelsChoice = |panel| &mut panel.1;
            render_session_panel(
                &self.0,
                0,
                (None, &self.2),
                (self.1, choice_of),
                (window, cx),
            )
        }
    }

    /// Copy does nothing before the session's text arrived: the clipboard
    /// keeps what it held.
    #[gpui::test]
    fn copy_keeps_the_clipboard_until_the_text_arrives(cx: &mut TestAppContext) {
        let status: ModelStatus = serde_json::from_value(serde_json::json!({
            "sessions": [{"session": 3, "tokens": 48}]
        }))
        .unwrap();
        let (_, cx) =
            cx.add_window_view(|_, _| Panel(status, ModelsChoice::default(), ScrollHandle::new()));
        cx.write_to_clipboard(ClipboardItem::new_string("kept".into()));
        let button = cx.debug_bounds("copy-session").expect("the button showed");
        cx.simulate_click(button.center(), Modifiers::none());
        let held = cx.read_from_clipboard().and_then(|item| item.text());
        assert_eq!(held.as_deref(), Some("kept"));
    }

    /// A click on Unload asks the window to unload the session's state. The
    /// button does nothing for a session that a request runs in, for a session
    /// on the SSD only, nor when the server saves no states on the SSD.
    #[gpui::test]
    fn unload_asks_to_unload_an_idle_sessions_state(cx: &mut TestAppContext) {
        for (busy, place, saves_states, asked) in [
            (false, "memory", true, Some((3, StateChange::Unload))),
            (true, "memory", true, None),
            (false, "ssd", true, None),
            (false, "memory", false, None),
        ] {
            let mut status: ModelStatus = serde_json::from_value(serde_json::json!({
                "sessions": [{"session": 3, "tokens": 48, "busy": busy, "place": place}]
            }))
            .unwrap();
            if saves_states {
                status.state_disk = Some(StateDisk {
                    dir: "/states".into(),
                    gib: 0.0,
                    limit_gib: 32.0,
                });
            }
            let (panel, cx) = cx.add_window_view(|_, _| {
                Panel(status, ModelsChoice::default(), ScrollHandle::new())
            });
            let button = cx.debug_bounds("unload-state").expect("the button showed");
            cx.simulate_click(button.center(), Modifiers::none());
            let choice = panel.read_with(cx, |panel, _| panel.1);
            assert_eq!(
                choice.change_asked, asked,
                "busy {busy}, {place}, saves states {saves_states}"
            );
        }
    }

    /// Two clicks on Delete state ask the window to delete the session's
    /// state, in memory or on the SSD only: the first arms the button, and the
    /// second deletes. The button does nothing for a session that a request
    /// runs in.
    #[gpui::test]
    fn delete_asks_to_delete_a_state_in_memory_or_on_the_ssd(cx: &mut TestAppContext) {
        for (busy, place, asked) in [
            (false, "memory", Some((3, StateChange::Delete))),
            (false, "ssd", Some((3, StateChange::Delete))),
            (true, "memory", None),
        ] {
            let status: ModelStatus = serde_json::from_value(serde_json::json!({
                "sessions": [{"session": 3, "tokens": 48, "busy": busy, "place": place}]
            }))
            .unwrap();
            let (panel, cx) = cx.add_window_view(|_, _| {
                Panel(status, ModelsChoice::default(), ScrollHandle::new())
            });
            for _ in ["arm", "delete"] {
                let button = cx.debug_bounds("delete-state").expect("the button showed");
                cx.simulate_click(button.center(), Modifiers::none());
            }
            let choice = panel.read_with(cx, |panel, _| panel.1);
            assert_eq!(choice.change_asked, asked, "busy {busy}, {place}");
        }
    }

    /// A message's parts join into one text, without the line breaks at its
    /// ends, each tag's range moved with them.
    #[test]
    fn a_messages_parts_join_with_their_tags_in_place() {
        let parts = [
            Part::Text("\n<".into()),
            Part::Tag("｜DSML｜".into()),
            Part::Text(" calls>\n".into()),
            Part::Tag("</think>".into()),
            Part::Text("\n".into()),
        ];
        let (joined, tags) = join_parts(&parts);
        assert_eq!(joined, "<｜DSML｜ calls>\n</think>");
        let read: Vec<&str> = tags.iter().map(|tag| &joined[tag.clone()]).collect();
        assert_eq!(read, ["｜DSML｜", "</think>"]);
    }

    /// A message's tags read in line with its text: "<｜DSML｜ calls>" takes
    /// one line under the role, as a plain line does, not three.
    #[gpui::test]
    fn a_messages_tags_read_in_line_with_its_text(cx: &mut TestAppContext) {
        let tagged = write_assistant_message(vec![
            Part::Text("<".into()),
            Part::Tag("｜DSML｜".into()),
            Part::Text(" calls>".into()),
        ]);
        let plain = write_assistant_message(vec![Part::Text("calls".into())]);
        assert_eq!(measure_card(tagged, cx), measure_card(plain, cx));
    }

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
