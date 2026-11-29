//! The log in Overview: the server's newest log lines, the newest at the
//! bottom, each with its time, what it is about (a model in its color, or the
//! server) and its text, which wraps within the row. Lines that do not fill
//! the box start at its top. Chips choose whose lines show, and a field keeps
//! the lines that contain its text. While the list shows its end, it follows
//! the newest line.

use std::collections::VecDeque;
use std::rc::Rc;

use gpui::{
    AnyElement, ClickEvent, Context, Entity, Font, FontWeight, IntoElement, ListAlignment,
    ListOffset, ListState, ParentElement, Pixels, ScrollHandle, SharedString, Styled, Window, div,
    font, list, prelude::*, px, rgb, rgba, transparent_black,
};

use crate::chip_row::render_chip_row;
use crate::feed::{LogLine, ServerStatus};
use crate::motion::{ChoiceLook, lay_over, show_choice};
use crate::scroll_bar::render_scroll_bar;
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::text::section_label;
use crate::text_field::TextField;
use crate::theme;

/// The height of a line of a log line's text: a line that wraps takes more.
const LINE_HEIGHT: f32 = 19.0;
/// The padding of the box around the list. At its right, it holds the list's
/// scroll bar.
const BOX_PAD: Pixels = px(12.0);
/// How far past the box the list lays out lines, so that a scroll shows no
/// line drawn late: about a box's height.
const LIST_OVERDRAW: f32 = 200.0;
/// The width of a line's time.
const TIME_WIDTH: f32 = 84.0;
/// The width of what a line is about.
const SOURCE_WIDTH: f32 = 150.0;
/// The width of the field of the text that the shown lines contain.
const SEARCH_WIDTH: f32 = 220.0;
/// The height of a chip that chooses whose lines show.
const CHIP_HEIGHT: f32 = 22.0;
/// The share of a model's color in the text that names it: darker than the
/// color, so that small text reads on the panel.
const SOURCE_INK_SHARE: f32 = 0.7;
/// What a line about no model names.
const SERVER: &str = "server";

/// Whose lines the log shows.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum LogShow {
    /// Every line.
    #[default]
    All,
    /// The lines about the model with this id.
    Model(String),
    /// The lines about no model.
    Server,
}

impl LogShow {
    /// Returns whether `line` shows.
    fn passes(&self, line: &LogLine) -> bool {
        match self {
            LogShow::All => true,
            LogShow::Model(id) => line.model.as_ref() == Some(id),
            LogShow::Server => line.model.is_none(),
        }
    }
}

/// The log as the window keeps it.
pub struct LogView {
    /// The kept lines, the oldest first.
    lines: VecDeque<LogLine>,
    /// How many lines to keep: as many as the server keeps.
    kept: usize,
    /// Whose lines show.
    show: LogShow,
    /// The text that the shown lines contain, in lower case; empty, every
    /// line that passes `show` shows.
    query: String,
    /// The field of that text.
    search: Entity<TextField>,
    /// The list of the shown lines: it measures each line as it wraps, and
    /// keeps to its end while it shows it.
    list: ListState,
    /// The scroll of the head's row of chips.
    chips: ScrollHandle,
}

impl LogView {
    /// Returns an empty log, with `search` as the field of the text that the
    /// shown lines contain.
    pub fn new(search: Entity<TextField>) -> LogView {
        LogView {
            lines: VecDeque::new(),
            kept: 0,
            show: LogShow::All,
            query: String::new(),
            search,
            list: ListState::new(0, ListAlignment::Top, px(LIST_OVERDRAW)).measure_all(),
            chips: ScrollHandle::new(),
        }
    }

    /// Adds `lines`, new lines of the server that keeps `kept` lines. After a
    /// restart of the server, the lines kept before go, and the list shows
    /// its end. The oldest lines go past `kept`. The list keeps the heights
    /// of the lines that stay: it gains the new shown lines at its end and
    /// loses the oldest at its start. While it shows its end, it follows the
    /// new lines.
    pub fn take(&mut self, lines: Vec<LogLine>, kept: usize, restarted: bool) {
        self.kept = kept;
        let follows = shows_end(&self.list);
        let added = lines.iter().filter(|line| self.shows(line)).count();
        let dropped = add_lines(&mut self.lines, lines, kept, restarted);
        let dropped = dropped.iter().filter(|line| self.shows(line)).count();
        let count = self.list.item_count();
        let reset = restarted || dropped > count + added;
        if reset {
            self.list.reset(self.list_shown().len());
        } else {
            self.list.splice(count..count, added);
            self.list.splice(0..dropped, 0);
        }
        if reset || follows {
            scroll_to_end(&self.list);
        }
    }

    /// Sets the text that the shown lines contain, and shows the end.
    pub fn search(&mut self, text: &str) {
        self.query = text.trim().to_lowercase();
        self.list.reset(self.list_shown().len());
        scroll_to_end(&self.list);
    }

    /// Shows the lines that `show` chooses, from the end.
    fn show_lines(&mut self, show: LogShow) {
        self.show = show;
        self.list.reset(self.list_shown().len());
        scroll_to_end(&self.list);
    }

    /// Returns the search field: the field of the text that the shown lines
    /// contain.
    #[cfg(test)]
    pub fn find_search_field(&self) -> &Entity<TextField> {
        &self.search
    }

    /// Returns whether `line` shows: it passes `show` and contains the query.
    fn shows(&self, line: &LogLine) -> bool {
        self.show.passes(line) && contains_query(line, &self.query)
    }

    /// Returns the lines that show, the oldest first.
    fn list_shown(&self) -> Vec<LogLine> {
        self.lines
            .iter()
            .filter(|line| self.shows(line))
            .cloned()
            .collect()
    }
}

/// Adds `new` to `lines`, after clearing them when `restarted`, and keeps the
/// newest `kept`. Returns the lines that went past `kept`, the oldest first.
fn add_lines(
    lines: &mut VecDeque<LogLine>,
    new: Vec<LogLine>,
    kept: usize,
    restarted: bool,
) -> Vec<LogLine> {
    if restarted {
        lines.clear();
    }
    lines.extend(new);
    let past = lines.len().saturating_sub(kept);
    lines.drain(..past).collect()
}

/// Returns whether `list` shows its end: its last line at its bottom, or all
/// its lines.
fn shows_end(list: &ListState) -> bool {
    -list.scroll_px_offset_for_scrollbar().y >= list.max_offset_for_scrollbar().height
}

/// Scrolls `list` to its end. Its lines then end at its bottom, or start at
/// its top when they do not fill it.
fn scroll_to_end(list: &ListState) {
    list.scroll_to(ListOffset {
        item_ix: list.item_count(),
        offset_in_item: px(0.0),
    });
}

/// Returns whether the text of `line` contains `query`, a text in lower case,
/// whatever the case of the line's letters. Every line contains an empty
/// query.
fn contains_query(line: &LogLine, query: &str) -> bool {
    query.is_empty() || line.text.to_lowercase().contains(query)
}

/// Returns the colors of a chip that chooses whose lines show, plain and
/// chosen.
fn list_chip_looks() -> (ChoiceLook, ChoiceLook) {
    let picked_ground = lay_over(theme::ACCENT_TINT, theme::GROUND);
    (
        ChoiceLook {
            ground: theme::GROUND,
            outline: lay_over(theme::HAIRLINE, theme::GROUND),
            ink: theme::INK_SECONDARY,
        },
        ChoiceLook {
            ground: picked_ground,
            outline: lay_over(theme::ACCENT_OUTLINE, picked_ground),
            ink: theme::ACCENT,
        },
    )
}

/// Returns the log of `status`'s server: its head, with the chips that choose
/// whose lines show and the field of their text, then the list. `log` is the
/// window's log, and a click changes it through `log_of` in the window's view
/// `V`.
pub fn render_log<V: 'static>(
    status: &ServerStatus,
    (log, log_of): (&LogView, fn(&mut V) -> &mut LogView),
    cx: &mut Context<V>,
) -> impl IntoElement {
    let looks = list_chip_looks();
    let mut choices = vec![(LogShow::All, "All".to_string(), None)];
    choices.extend(status.models.iter().enumerate().map(|(index, model)| {
        (
            LogShow::Model(model.id.clone()),
            model.id.clone(),
            Some(theme::model_color(index)),
        )
    }));
    choices.push((LogShow::Server, "Server".to_string(), None));
    let chips: Vec<AnyElement> = choices
        .into_iter()
        .enumerate()
        .map(|(index, (show, name, color))| {
            let chosen = show == log.show;
            let chip = div()
                .id(("log-show", index))
                .flex_none()
                .h(px(CHIP_HEIGHT))
                .px_2p5()
                .flex()
                .items_center()
                .gap_1p5()
                .rounded_full()
                .border_1()
                .text_size(theme::SMALL_TEXT_SIZE)
                .font_weight(FontWeight::MEDIUM)
                .children(
                    color.map(|color| div().size(theme::DOT_SIZE).rounded_full().bg(rgb(color))),
                )
                .child(SharedString::from(name))
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                    log_of(view).show_lines(show.clone());
                    cx.notify();
                }));
            show_choice(chip, ("chosen-log-show", index), chosen, looks)
        })
        .collect();
    let ids: Vec<String> = status.models.iter().map(|model| model.id.clone()).collect();
    let shown: Rc<Vec<LogLine>> = Rc::new(log.list_shown());
    let lines = list(log.list.clone(), move |index, window, _| {
        match shown.get(index) {
            Some(line) => render_line(index, line, &ids, measure_time_drop(window)),
            None => div().into_any_element(),
        }
    })
    .flex_1()
    .min_h_0();
    // The list draws only its rows on the screen, so the bar goes after it,
    // in a box that does not scroll. The list reaches into the box's right
    // padding, which holds the bar, and each row keeps clear of it.
    let lines = div()
        .relative()
        .flex_1()
        .min_h_0()
        .mr(-BOX_PAD)
        .flex()
        .flex_col()
        .child(lines)
        .child(render_scroll_bar("log-lines", &log.list, BOX_PAD));
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap_1p5()
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(div().flex_none().child(section_label("Log")))
                .child(div().flex_1().min_w_0().child(render_chip_row(
                    "log-chips",
                    (chips, CHIP_HEIGHT),
                    &log.chips,
                    cx,
                )))
                .child(
                    div()
                        .flex_none()
                        .w(px(SEARCH_WIDTH))
                        .child(log.search.clone()),
                ),
        )
        .child(
            div()
                .debug_selector(|| "log-box".into())
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .px(BOX_PAD)
                .py_1p5()
                .border_1()
                .border_color(transparent_black())
                .child(render_smooth_ground(SmoothLook {
                    radius: theme::TILE_RADIUS,
                    fill: Some(rgb(theme::PANEL)),
                    border: Some((px(1.0), rgba(theme::HAIRLINE))),
                }))
                .child(lines),
        )
}

/// Returns how far a line's time stands below its row's top, so that it
/// stands on the baseline of the line's text. Both are centered in the same
/// line height by their font's ascent and descent, and the time's font is
/// smaller.
fn measure_time_drop(window: &Window) -> Pixels {
    let text_system = window.text_system();
    // A font's ascent plus its descent, which the text system gives below
    // zero: a line's baseline stands half of it below the line's middle.
    let rise = |font: &Font, size: Pixels| {
        let id = text_system.resolve_font(font);
        text_system.ascent(id, size) + text_system.descent(id, size)
    };
    let text = rise(&window.text_style().font(), theme::SMALL_TEXT_SIZE);
    let time = rise(&font(theme::CODE_FONT), theme::LABEL_SIZE);
    (text - time) / 2.0
}

/// Returns `line`, the list's row `row`, as a row: its time, what it is
/// about, and its text, which wraps within the row, each of its lines
/// LINE_HEIGHT high. The time stands `time_drop` below the row's top, on the
/// text's baseline. `ids` names the served models, in their order, for their
/// colors.
fn render_line(row: usize, line: &LogLine, ids: &[String], time_drop: Pixels) -> AnyElement {
    let index = line
        .model
        .as_ref()
        .and_then(|model| ids.iter().position(|id| id == model));
    let (source, ink) = match (&line.model, index) {
        (Some(model), Some(index)) => (
            model.clone(),
            theme::shade(theme::model_color(index), SOURCE_INK_SHARE),
        ),
        (Some(model), None) => (model.clone(), theme::INK_SECONDARY),
        (None, _) => (SERVER.to_string(), theme::INK_TERTIARY),
    };
    // The list lays each row out on its own, as wide as its content unless
    // the row takes the list's width, and only a row of that width wraps its
    // text. The list sets its rows across its whole width, the box's right
    // padding too, so the row keeps clear of the scroll bar there.
    div()
        .debug_selector(move || format!("log-line-{row}"))
        .w_full()
        .pr(BOX_PAD)
        .flex()
        .items_start()
        .gap_2()
        .text_size(theme::SMALL_TEXT_SIZE)
        .line_height(px(LINE_HEIGHT))
        .child(
            div()
                .debug_selector(move || format!("log-time-{row}"))
                .relative()
                .top(time_drop)
                .flex_none()
                .w(px(TIME_WIDTH))
                .font_family(theme::CODE_FONT)
                .text_size(theme::LABEL_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .child(SharedString::from(line.time.clone())),
        )
        .child(
            div()
                .flex_none()
                .w(px(SOURCE_WIDTH))
                .truncate()
                .font_weight(FontWeight::MEDIUM)
                .text_color(rgb(ink))
                .child(SharedString::from(source)),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .debug_selector(move || format!("log-text-{row}"))
                .child(SharedString::from(line.text.clone())),
        )
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns a line about `model` that says `text`.
    fn line(model: Option<&str>, text: &str) -> LogLine {
        LogLine {
            time: "10:41:02.000".into(),
            model: model.map(str::to_string),
            text: text.into(),
        }
    }

    #[test]
    fn the_log_keeps_its_newest_lines_and_shows_those_chosen() {
        let lines = [
            line(None, "POST /v1/responses: request #12"),
            line(
                Some("deepseek-v4.1-flash"),
                "#12 reuses 27,300 prompt tokens",
            ),
            line(Some("d1-2b"), "#15 ranks 8 search results"),
        ];
        let show = |show: LogShow| -> Vec<&str> {
            lines
                .iter()
                .filter(|line| show.passes(line))
                .map(|line| line.text.as_str())
                .collect()
        };
        assert_eq!(show(LogShow::All).len(), 3);
        assert_eq!(show(LogShow::Server), ["POST /v1/responses: request #12"]);
        assert_eq!(
            show(LogShow::Model("d1-2b".into())),
            ["#15 ranks 8 search results"]
        );
        assert!(contains_query(&lines[1], "reuses"));
        assert!(contains_query(&lines[0], "post /v1"), "any case");
        assert!(!contains_query(&lines[0], "ranks"));
        // the newest two of three stay, and the oldest goes; a restart starts
        // again
        let mut kept = VecDeque::new();
        let past = add_lines(&mut kept, lines.to_vec(), 2, false);
        assert_eq!(kept.front(), Some(&lines[1]));
        assert_eq!(past, [lines[0].clone()]);
        add_lines(&mut kept, vec![lines[0].clone()], 2, true);
        assert_eq!(kept.len(), 1);
    }

    /// The list keeps one row for each shown line, as lines come and go and as
    /// the chips and the search change what shows.
    #[gpui::test]
    fn the_list_keeps_a_row_for_each_shown_line(cx: &mut gpui::TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| gpui::Empty);
        let search = cx.update(|window, cx| cx.new(|cx| TextField::new("", "", window, cx)));
        let mut log = LogView::new(search);
        let count = |log: &LogView| (log.list.item_count(), log.list_shown().len());
        log.take(vec![line(None, "a"), line(Some("m"), "b")], 3, false);
        assert_eq!(count(&log), (2, 2));
        // four lines of three kept: "a" goes
        log.take(vec![line(None, "c"), line(None, "d")], 3, false);
        assert_eq!(count(&log), (3, 3));
        log.show_lines(LogShow::Server);
        assert_eq!(count(&log), (2, 2));
        // "b", not shown, goes, and "e", not shown, comes
        log.take(vec![line(Some("m"), "e")], 3, false);
        assert_eq!(count(&log), (2, 2));
        log.search("d");
        assert_eq!(count(&log), (1, 1));
        log.take(Vec::new(), 3, true);
        assert_eq!(count(&log), (0, 0));
    }

    /// The width of the tests' row: narrower than the tests' long line.
    const ROW_WIDTH: f32 = 400.0;

    /// A line of the server's that is longer than the log is wide.
    const LONG_LINE: &str = "states: saved states in ~/.eremite/states: 4 (0.4 GiB of 32.0 GiB); \
                             4 of them, 416183 tokens, for the models here";

    /// A view of a log row of a long line.
    struct LongRow;

    impl gpui::Render for LongRow {
        fn render(&mut self, window: &mut gpui::Window, _: &mut Context<Self>) -> impl IntoElement {
            let line = line(None, LONG_LINE);
            div()
                .w(px(ROW_WIDTH))
                .child(render_line(0, &line, &[], measure_time_drop(window)))
        }
    }

    /// A line too long for its row wraps within the row, rather than running
    /// past its end.
    #[gpui::test]
    fn a_long_line_wraps_within_its_row(cx: &mut gpui::TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| LongRow);
        let row = cx.debug_bounds("log-line-0").expect("the row showed");
        assert!(row.size.width <= px(ROW_WIDTH), "{:?} wide", row.size.width);
        assert!(
            row.size.height >= px(2.0 * LINE_HEIGHT),
            "{:?} tall",
            row.size.height
        );
    }

    /// The width of the tests' Overview log: the width of the log in the
    /// user's window.
    const LOG_WIDTH: f32 = 860.0;
    /// The height of the tests' Overview log: room for fewer lines than the
    /// test gives, so that the list scrolls.
    const LOG_HEIGHT: f32 = 220.0;

    /// A view of the Overview log, LOG_WIDTH wide and LOG_HEIGHT high, as the
    /// window shows it.
    struct WholeLog(LogView, ServerStatus);

    impl gpui::Render for WholeLog {
        fn render(&mut self, _: &mut gpui::Window, cx: &mut Context<Self>) -> impl IntoElement {
            let log_of: fn(&mut WholeLog) -> &mut LogView = |view| &mut view.0;
            div()
                .w(px(LOG_WIDTH))
                .h(px(LOG_HEIGHT))
                .flex()
                .flex_col()
                .child(render_log(&self.1, (&self.0, log_of), cx))
        }
    }

    /// In the Overview log, a line longer than the log wraps within its row,
    /// and every row's text ends before the box's padding at its right, which
    /// holds the scroll bar's thumb.
    #[gpui::test]
    fn the_logs_long_lines_wrap_within_the_box(cx: &mut gpui::TestAppContext) {
        let status: ServerStatus =
            serde_json::from_str(r#"{"models": [{"id": "deepseek-v4.1-flash"}, {"id": "d1-2b"}]}"#)
                .expect("the server's form");
        let lines = vec![
            line(Some("deepseek-v4.1-flash"), "serving deepseek-v4.1-flash"),
            line(Some("d1-2b"), "serving d1-2b at http://127.0.0.1:8008/v1"),
            line(
                None,
                "~/Models/d1-2B: registered LFM3 d1; weights load on first request",
            ),
            line(None, LONG_LINE),
            line(Some("d1-2b"), LONG_LINE),
        ];
        // The names of the rows and of their texts, one for each line.
        let rows = [
            "log-line-0",
            "log-line-1",
            "log-line-2",
            "log-line-3",
            "log-line-4",
        ];
        let texts = [
            "log-text-0",
            "log-text-1",
            "log-text-2",
            "log-text-3",
            "log-text-4",
        ];
        let count = lines.len();
        assert_eq!((rows.len(), texts.len()), (count, count));
        let (_, cx) = cx.add_window_view(|window, cx| {
            let search = cx.new(|cx| TextField::new("", "", window, cx));
            let mut log = LogView::new(search);
            log.take(lines, count, false);
            WholeLog(log, status)
        });
        let log_box = cx.debug_bounds("log-box").expect("the log showed");
        let gutter_left = log_box.right() - BOX_PAD;
        let mut shown = 0;
        for text in texts {
            let Some(bounds) = cx.debug_bounds(text) else {
                continue;
            };
            shown += 1;
            assert!(
                bounds.right() <= gutter_left,
                "{text} ends at {:?}, past the gutter at {:?}",
                bounds.right(),
                gutter_left
            );
        }
        assert!(shown > 0, "no row showed");
        // The newest line, a long one, shows at the bottom, wrapped.
        let newest = cx
            .debug_bounds(rows[count - 1])
            .expect("the newest line showed");
        assert!(
            newest.size.height >= px(2.0 * LINE_HEIGHT),
            "{:?} tall",
            newest.size.height
        );
    }

    /// Returns the Overview log of a server that serves no model, with
    /// `lines`.
    fn open_log(
        lines: Vec<LogLine>,
        cx: &mut gpui::TestAppContext,
    ) -> (Entity<WholeLog>, &mut gpui::VisualTestContext) {
        let status: ServerStatus =
            serde_json::from_str(r#"{"models": []}"#).expect("the server's form");
        let count = lines.len();
        cx.add_window_view(|window, cx| {
            let search = cx.new(|cx| TextField::new("", "", window, cx));
            let mut log = LogView::new(search);
            log.take(lines, count, false);
            WholeLog(log, status)
        })
    }

    /// A log of fewer lines than its box holds starts at the box's top.
    #[gpui::test]
    fn a_short_log_starts_at_the_top_of_its_box(cx: &mut gpui::TestAppContext) {
        let lines = vec![
            line(None, "listening on 127.0.0.1:8008"),
            line(None, "serving d1-2b at http://127.0.0.1:8008/v1"),
        ];
        let (_, cx) = open_log(lines, cx);
        let log_box = cx.debug_bounds("log-box").expect("the log showed");
        let first = cx
            .debug_bounds("log-line-0")
            .expect("the first line showed");
        assert!(
            first.top() < log_box.top() + px(LINE_HEIGHT),
            "the first line starts at {:?}, the box at {:?}",
            first.top(),
            log_box.top()
        );
    }

    /// Returns where the log's row `row` shows, while it shows.
    fn find_row(row: usize, cx: &mut gpui::VisualTestContext) -> Option<gpui::Bounds<Pixels>> {
        cx.debug_bounds(format!("log-line-{row}").leak())
    }

    /// While the log shows its end, it follows its newest line. Scrolled back,
    /// it stays where it is as new lines come.
    #[gpui::test]
    fn the_log_follows_its_newest_line_while_it_shows_its_end(cx: &mut gpui::TestAppContext) {
        // Twice as many lines as the box holds.
        let count = 2 * (LOG_HEIGHT / LINE_HEIGHT) as usize;
        let lines = (0..count)
            .map(|index| line(None, &format!("line {index}")))
            .collect();
        let (view, cx) = open_log(lines, cx);
        // Adds the line `index` to the log, and draws the log again.
        let add = |index: usize, cx: &mut gpui::VisualTestContext| {
            view.update(cx, |view, cx| {
                let line = line(None, &format!("line {index}"));
                view.0.take(vec![line], usize::MAX, false);
                cx.notify();
            });
            cx.run_until_parked();
        };
        let log_box = cx.debug_bounds("log-box").expect("the log showed");
        let newest = find_row(count - 1, cx).expect("the newest line showed");
        assert!(
            newest.bottom() <= log_box.bottom(),
            "the newest line shows whole"
        );
        assert!(find_row(0, cx).is_none(), "the oldest line is past the top");
        add(count, cx);
        assert!(
            find_row(count, cx).is_some(),
            "the log follows its new line"
        );
        view.update(cx, |view, cx| {
            view.0.list.scroll_to(ListOffset {
                item_ix: 0,
                offset_in_item: px(0.0),
            });
            cx.notify();
        });
        add(count + 1, cx);
        assert!(find_row(0, cx).is_some(), "the log stays at its top");
        assert!(
            find_row(count + 1, cx).is_none(),
            "the new line waits below"
        );
    }

    /// Returns where a line of `font` at `size` has its baseline, in a line
    /// LINE_HEIGHT high that starts at `top`, as the text system puts it:
    /// centered by its ascent and descent, the descent below zero.
    fn find_baseline(top: Pixels, (font, size): (Font, Pixels), window: &gpui::Window) -> Pixels {
        let text_system = window.text_system();
        let id = text_system.resolve_font(&font);
        let rise = text_system.ascent(id, size) + text_system.descent(id, size);
        top + (px(LINE_HEIGHT) + rise) / 2.0
    }

    /// A line's time stands on its text's baseline, though its font is
    /// smaller.
    #[gpui::test]
    fn a_lines_time_stands_on_its_texts_baseline(cx: &mut gpui::TestAppContext) {
        let (_, cx) = open_log(vec![line(None, "listening on 127.0.0.1:8008")], cx);
        let time = cx.debug_bounds("log-time-0").expect("the time showed");
        let text = cx.debug_bounds("log-text-0").expect("the text showed");
        let (gap, scale) = cx.update(|window, _| {
            let time_font = (font(theme::CODE_FONT), theme::LABEL_SIZE);
            let text_font = (window.text_style().font(), theme::SMALL_TEXT_SIZE);
            let time = find_baseline(time.top(), time_font, window);
            let text = find_baseline(text.top(), text_font, window);
            ((time - text).abs(), window.scale_factor())
        });
        // The layout puts each box on whole device pixels, so half of one is
        // as near as two baselines can stand.
        assert!(gap <= px(0.5 / scale), "the baselines stand {gap:?} apart");
    }
}
