//! The Models tab: one model at a time. A row of chips names each model, in
//! its color, with what it does; arrows slide the row when it holds more
//! chips than fit. Under it are the chosen model's States: the line of its
//! states' figures, and the tree of its sessions along the token positions,
//! the terminal UI's tree. A run that several sessions share is dark, and
//! thicker for more sessions, up to a ceiling. A session's own run is in the
//! accent while a request runs in it, and gray while it is idle. A dot marks
//! where runs part, and a tick each session's latest prompt-end snapshot. A
//! label at each session's end chooses the session.

use std::cell::RefCell;
use std::rc::Rc;

use eremite_status_view::status::{Activity, ModelStatus, Phase, Session};
use eremite_status_view::tree::build_session_tree;
use gpui::{
    AnyElement, App, Bounds, ClickEvent, Context, Div, FontWeight, IntoElement, ParentElement,
    PathBuilder, Pixels, ShapedLine, SharedString, Stateful, Styled, TextStyle, Window, canvas,
    div, fill, point, prelude::*, px, relative, rgb, rgba, size,
};

use crate::feed::{ServedModel, ServerStatus};
use crate::text::{format_count, format_duration, format_percent, render_message};
use crate::theme;

/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;
/// The height of a model's chip.
const CHIP_HEIGHT: f32 = 26.0;
/// The width of a model's dot in its chip.
const CHIP_DOT_SIZE: f32 = 8.0;
/// The width of an arrow button beside the chips.
const ARROW_WIDTH: f32 = 24.0;
/// The share of an arrow button's look that shows while it cannot slide the
/// chips further.
const DISABLED_OPACITY: f32 = 0.3;
/// The height of a row of the tree: a session's label, and a shared run's
/// note above its line.
const TREE_ROW_HEIGHT: f32 = 48.0;
/// The space above the tree's first row and under its last.
const TREE_PAD: f32 = 12.0;
/// The space at the tree's left, before position 0, for the round end of the
/// first run.
const TREE_LEFT: f32 = 8.0;
/// The room at the tree's right for the labels after the sessions' ends.
const LABEL_ROOM: f32 = 260.0;
/// The thickness of a session's own run.
const BASE_THICKNESS: f32 = 2.0;
/// The ceiling that a shared run's thickness approaches and never passes.
const THICKNESS_CEILING: f32 = 12.0;
/// The sessions over which a shared run's thickness goes most of the way to
/// the ceiling: it grows by 1 − e^(−sessions / spread).
const THICKNESS_SPREAD: f32 = 2.5;
/// The longest curve of a run that parts from its parent's row.
const CURVE_LENGTH: f32 = 60.0;
/// The share of a run's length that its curve takes at most.
const CURVE_SHARE: f32 = 0.6;
/// The radius of a fork's dot.
const FORK_RADIUS: f32 = 4.0;
/// The width of a fork dot's outline.
const FORK_OUTLINE: f32 = 1.5;
/// A snapshot's tick: its width and its height.
const TICK_SIZE: (f32, f32) = (2.0, 17.0);
/// The white around a snapshot's tick, so that it stands off its run.
const TICK_HALO: f32 = 1.5;
/// The width of a line of the positions' grid.
const GRID_WIDTH: f32 = 1.0;
/// The height of a session's label.
const LABEL_HEIGHT: f32 = 22.0;
/// The space between a session's end and its label.
const LABEL_GAP: f32 = 8.0;
/// The height of a shared run's note, above its line.
const NOTE_HEIGHT: f32 = 18.0;
/// The space between a shared run's note and its line.
const NOTE_GAP: f32 = 6.0;
/// The height of the positions' axis and of the key.
const AXIS_HEIGHT: f32 = 16.0;
/// The size of a swatch of the key: its width and its height.
const SWATCH_SIZE: (f32, f32) = (16.0, 5.0);
/// The most marks of the positions' axis.
const AXIS_MARKS_MOST: u64 = 5;
/// The least space between the name of a mark of the positions' axis and the
/// next mark, so that the names read apart.
const AXIS_NAME_GAP: f32 = 8.0;
/// The steps of the positions' axis: these times a power of ten.
const AXIS_STEP_MULTIPLES: [u64; 3] = [1, 2, 5];
/// The ten that the axis's steps are powers of.
const DECIMAL_BASE: u64 = 10;
/// The gray of an idle session's run.
const IDLE_RUN: u32 = 0xAEAEB2;
/// The words of the plans of a request's start, in the order that the
/// terminal UI shows them.
const PLAN_WORDS: [&str; 5] = ["cold", "continued", "repeated", "forked", "loaded"];

/// What the Models tab chose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModelsChoice {
    /// The chosen model's index in the server's models.
    pub model: usize,
    /// The index of the first chip that the chip row shows.
    pub first_chip: usize,
    /// The number of the chosen session. None chooses the session used last.
    pub session: Option<u64>,
}

/// Returns the Models tab of `status`, with what `choice` chose. A click
/// changes the choice that `choice_of` finds in the window's view `V`.
pub fn render_models<V: 'static>(
    status: &ServerStatus,
    choice: ModelsChoice,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> AnyElement {
    let Some(last) = status.models.len().checked_sub(1) else {
        return render_message("The server serves no models".into());
    };
    let model = choice.model.min(last);
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(render_chips(status, choice, choice_of, cx))
        .child(render_states(
            &status.models[model].status,
            choice.session,
            choice_of,
            cx,
        ))
        .into_any_element()
}

/// Returns the row of the models' chips from the first one that `choice`
/// shows, between the arrows that slide it by one chip.
fn render_chips<V: 'static>(
    status: &ServerStatus,
    choice: ModelsChoice,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let count = status.models.len();
    let first = choice.first_chip.min(count.saturating_sub(1));
    let chips: Vec<Stateful<Div>> = status
        .models
        .iter()
        .enumerate()
        .skip(first)
        .map(|(index, model)| {
            render_chip(index, model, index == choice.model).on_click(cx.listener(
                move |view, _: &ClickEvent, _, cx| {
                    let choice = choice_of(view);
                    if choice.model != index {
                        choice.model = index;
                        choice.session = None;
                    }
                    cx.notify();
                },
            ))
        })
        .collect();
    let slide =
        |name: &'static str, glyph: &'static str, to: Option<usize>, cx: &mut Context<V>| {
            let arrow = div()
                .id(name)
                .flex_none()
                .w(px(ARROW_WIDTH))
                .h(px(CHIP_HEIGHT))
                .rounded_lg()
                .flex()
                .items_center()
                .justify_center()
                .text_size(theme::NAME_SIZE)
                .child(glyph);
            match to {
                Some(to) => arrow.bg(rgb(theme::PANEL)).on_click(cx.listener(
                    move |view, _: &ClickEvent, _, cx| {
                        choice_of(view).first_chip = to;
                        cx.notify();
                    },
                )),
                None => arrow.opacity(DISABLED_OPACITY),
            }
        };
    let earlier = slide("earlier-models", "‹", first.checked_sub(1), cx);
    let later = slide(
        "later-models",
        "›",
        (first + 1 < count).then_some(first + 1),
        cx,
    );
    div()
        .flex()
        .items_center()
        .gap_1()
        .child(earlier)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .flex()
                .gap_1p5()
                .children(chips),
        )
        .child(later)
}

/// Returns the chip of `model`, the model at `index`: its dot in its color, a
/// ring while it is not loaded; its name; and what it does. A chosen chip is
/// in the accent.
fn render_chip(index: usize, model: &ServedModel, chosen: bool) -> Stateful<Div> {
    let color = theme::model_color(index);
    let dot = div().flex_none().size(px(CHIP_DOT_SIZE)).rounded_full();
    let dot = if model.status.loaded {
        dot.bg(rgb(color))
    } else {
        dot.border_1().border_color(rgb(color))
    };
    let (name_ink, word_ink) = if chosen {
        (theme::ACCENT, theme::INK_SECONDARY)
    } else {
        (theme::INK, theme::INK_TERTIARY)
    };
    div()
        .id(("model-chip", index))
        .flex_none()
        .h(px(CHIP_HEIGHT))
        .px_3()
        .rounded_full()
        .flex()
        .items_center()
        .gap_1p5()
        .text_size(theme::SMALL_TEXT_SIZE)
        .border_1()
        .when(chosen, |chip| {
            chip.bg(rgba(theme::ACCENT_TINT))
                .border_color(rgba(theme::ACCENT_OUTLINE))
        })
        .when(!chosen, |chip| {
            chip.bg(rgb(theme::PANEL))
                .border_color(rgba(theme::HAIRLINE))
        })
        .child(dot)
        .child(
            div()
                .font_weight(if chosen {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(rgb(name_ink))
                .child(SharedString::from(model.id.clone())),
        )
        .child(
            div()
                .text_color(rgb(word_ink))
                .child(describe_model(&model.status)),
        )
}

/// Returns what a model does, for its chip: whether it loads, failed to load
/// or is not loaded, else its phase.
fn describe_model(status: &ModelStatus) -> &'static str {
    match (status.loaded, status.phase) {
        (_, Phase::Loading) => "loading",
        (false, _) if status.load_error.is_some() => "failed to load",
        (false, _) => "not loaded",
        (true, Phase::Prefill) => "prefill",
        (true, Phase::Decode) => "decoding",
        (true, Phase::Generating) => "generating",
        (true, Phase::Held) => "held",
        (true, Phase::Idle) => "idle",
    }
}

/// Returns the States of the model of `status`: the line of its states'
/// figures, then the tree of its sessions with its axis and its key, or a
/// note while it has no sessions. `session` is the chosen session's number.
fn render_states<V: 'static>(
    status: &ModelStatus,
    session: Option<u64>,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let summary = div()
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(theme::INK_SECONDARY))
        .child(SharedString::from(describe_states(status)));
    let body = if status.sessions.is_empty() {
        render_message("No sessions yet".into())
    } else {
        render_tree(status, session, choice_of, cx).into_any_element()
    };
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .child(summary)
        .child(body)
}

/// Returns the line of a model's states' figures: its sessions, the GiB that
/// the state cache counts for them, the share of the prompt tokens that came
/// from the state cache, and how many requests started with each plan.
fn describe_states(status: &ModelStatus) -> String {
    let sessions = match status.sessions.len() {
        1 => "1 session".to_string(),
        count => format!("{count} sessions"),
    };
    let totals = &status.totals;
    let reused = match totals.prompt_tokens {
        0 => "—".to_string(),
        prompt => format_percent(totals.reused_tokens as f64 / prompt as f64),
    };
    let plans: Vec<String> = PLAN_WORDS
        .iter()
        .map(|word| format!("{word} {}", status.plans.get(*word).copied().unwrap_or(0)))
        .collect();
    format!(
        "{sessions} · {:.2} GiB of states · {reused} of prompt tokens reused · {}",
        status.state_cache_gib,
        plans.join(" · ")
    )
}

/// A run of the tree as the canvas paints it.
#[derive(Clone, Debug, PartialEq)]
struct Run {
    /// Its first position.
    start: u64,
    /// The position after it.
    end: u64,
    /// Its row.
    row: usize,
    /// Its parent's row, or None for a root.
    parent_row: Option<usize>,
    /// Its thickness.
    thickness: f32,
    /// Its color.
    color: u32,
}

/// The tree of a model's sessions, as the Models tab draws it: in token
/// positions and rows.
#[derive(Clone, Debug, PartialEq)]
struct TreeLook {
    /// The runs, the sessions' own runs first, so that shared runs lie over
    /// them.
    runs: Vec<Run>,
    /// The forks, where runs part: each a position and a row.
    forks: Vec<(u64, usize)>,
    /// The ticks of the sessions' prompt-end snapshots: each a position and
    /// a row.
    ticks: Vec<(u64, usize)>,
    /// The notes of the shared runs: each a position, a row and the count of
    /// the sessions that share the run.
    notes: Vec<(u64, usize, usize)>,
    /// The sessions' labels: each the position where the session ends, its
    /// row and the session's index.
    labels: Vec<(u64, usize, usize)>,
    /// The highest position: the axis's end.
    span: u64,
    /// The tree's rows.
    rows: usize,
}

/// Lays out the tree of the sessions of `status`: each run's look, the
/// forks, the snapshots' ticks, the shared runs' notes, the sessions' labels
/// and the axis's end.
fn lay_out_tree(status: &ModelStatus) -> TreeLook {
    let sessions = &status.sessions;
    let (nodes, rows) = build_session_tree(sessions);
    let span = nodes.iter().map(|node| node.end).max().unwrap_or(0).max(1);
    let mut own = Vec::new();
    let mut shared = Vec::new();
    let mut notes = Vec::new();
    for node in &nodes {
        let count = node.sessions.len();
        let (thickness, color) = if count > 1 {
            notes.push((node.start, node.row, count));
            (find_thickness(count), theme::INK_SECONDARY)
        } else if sessions[node.sessions.start].busy {
            (BASE_THICKNESS, theme::ACCENT)
        } else {
            (BASE_THICKNESS, IDLE_RUN)
        };
        let run = Run {
            start: node.start,
            end: node.end,
            row: node.row,
            parent_row: node.parent.map(|parent| nodes[parent].row),
            thickness,
            color,
        };
        if count > 1 { &mut shared } else { &mut own }.push(run);
    }
    let forks = nodes
        .iter()
        .filter(|node| node.children.len() > 1)
        .map(|node| (node.end, node.row))
        .collect();
    let labels = nodes
        .iter()
        .flat_map(|node| node.ending.iter().map(|&i| (node.end, node.row, i)))
        .collect();
    // A session's tick sits on the run of its path that holds its prompt's
    // end.
    let ticks = sessions
        .iter()
        .enumerate()
        .filter_map(|(i, session)| {
            let end = session.prompt_end.filter(|&end| end > 0)?;
            nodes
                .iter()
                .find(|node| node.sessions.contains(&i) && node.start < end && end <= node.end)
                .map(|node| (end, node.row))
        })
        .collect();
    own.extend(shared);
    TreeLook {
        runs: own,
        forks,
        ticks,
        notes,
        labels,
        span,
        rows,
    }
}

/// Returns the thickness of a run that `sessions` share: it grows with them
/// and never passes THICKNESS_CEILING.
fn find_thickness(sessions: usize) -> f32 {
    let growth = 1.0 - (-(sessions as f32) / THICKNESS_SPREAD).exp();
    BASE_THICKNESS + (THICKNESS_CEILING - BASE_THICKNESS) * growth
}

/// The marks of the positions' axis for one drawing of the tree. The first
/// of the tree and the axis to paint works them out, so that the grid's
/// lines and the axis's names stand at the same positions.
type AxisMarks = Rc<RefCell<Option<Vec<u64>>>>;

/// Lists the marks of the positions' axis up to `span` across `width`: every
/// step from 0, with the smallest step of AXIS_STEP_MULTIPLES times a power
/// of ten that leaves at most AXIS_MARKS_MOST steps, and room for each mark's
/// name, as `measure` measures it, and AXIS_NAME_GAP before the next mark.
fn list_axis_marks(span: u64, width: Pixels, measure: impl Fn(&str) -> Pixels) -> Vec<u64> {
    let mut power = 1;
    loop {
        for multiple in AXIS_STEP_MULTIPLES {
            let step = multiple * power;
            if span / step > AXIS_MARKS_MOST {
                continue;
            }
            let marks: Vec<u64> = (0..=span / step).map(|mark| mark * step).collect();
            let room = width * (step as f32 / span as f32) - px(AXIS_NAME_GAP);
            // The last mark's name runs on past the tree's end.
            let others = &marks[..marks.len() - 1];
            if others
                .iter()
                .all(|&mark| measure(&name_axis_mark(mark, false)) <= room)
            {
                return marks;
            }
        }
        power *= DECIMAL_BASE;
    }
}

/// Returns the name of the axis's mark at `mark`: its count, with "tokens"
/// after it when `is_last`.
fn name_axis_mark(mark: u64, is_last: bool) -> String {
    let count = format_count(mark as f64);
    if is_last {
        format!("{count} tokens")
    } else {
        count
    }
}

/// Returns the marks that `marks` holds. Without them, it works them out for
/// positions up to `span` across `width`, in the axis's text, and keeps them.
fn find_axis_marks(marks: &AxisMarks, span: u64, width: Pixels, window: &Window) -> Vec<u64> {
    marks
        .borrow_mut()
        .get_or_insert_with(|| {
            let style = find_axis_style(window);
            list_axis_marks(span, width, |name| {
                shape_axis_name(name, &style, window).width
            })
        })
        .clone()
}

/// Returns the text style of the axis's names: the window's font at the
/// label size, in the tertiary ink.
fn find_axis_style(window: &Window) -> TextStyle {
    let mut style = window.text_style();
    style.font_size = theme::LABEL_SIZE.into();
    style.color = rgb(theme::INK_TERTIARY).into();
    style
}

/// Returns `name`, an axis mark's name, shaped in `style`.
fn shape_axis_name(name: &str, style: &TextStyle, window: &Window) -> ShapedLine {
    window.text_system().shape_line(
        SharedString::from(name.to_string()),
        theme::LABEL_SIZE,
        &[style.to_run(name.len())],
        None,
    )
}

/// Returns the index of the session with the number `chosen` in `sessions`.
/// Without a choice, or once that session is gone, it is the session used
/// last.
fn find_chosen_session(sessions: &[Session], chosen: Option<u64>) -> Option<usize> {
    chosen
        .and_then(|number| sessions.iter().position(|session| session.number == number))
        .or_else(|| {
            (0..sessions.len()).min_by(|&a, &b| {
                sessions[a]
                    .idle_seconds
                    .total_cmp(&sessions[b].idle_seconds)
            })
        })
}

/// Returns the label of the session at `index` of `status`: its number, what
/// the request in it does or how long it has been idle, and its GiB.
fn describe_session(status: &ModelStatus, index: usize) -> String {
    let session = &status.sessions[index];
    let running = status
        .requests
        .iter()
        .find(|request| request.session == Some(session.number));
    let doing = match running {
        Some(request) => {
            let what = match request.status {
                Activity::Prefill => "prefill",
                Activity::Generating => "generating",
                Activity::Decoding | Activity::Waiting => "decoding",
            };
            format!("{what} #{}", request.id)
        }
        None => format!("idle {}", format_duration(session.idle_seconds as u64)),
    };
    format!(
        "session {} · {doing} · {:.2} GiB",
        session.number,
        session.bytes as f64 / GIB
    )
}

/// Returns the tree of the sessions of `status` with its axis and its key.
/// The tree scrolls when its rows are more than the room holds. A session's
/// label chooses it; `chosen` is the chosen session's number.
fn render_tree<V: 'static>(
    status: &ModelStatus,
    chosen: Option<u64>,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let look = lay_out_tree(status);
    let chosen = find_chosen_session(&status.sessions, chosen);
    let span = look.span as f32;
    let row_middle = |row: usize| TREE_PAD + (row as f32 + 0.5) * TREE_ROW_HEIGHT;
    let notes = look.notes.iter().map(|&(start, row, count)| {
        div()
            .absolute()
            .left(relative(start as f32 / span))
            .top(px(row_middle(row) - NOTE_GAP - NOTE_HEIGHT))
            .h(px(NOTE_HEIGHT))
            .ml(px(LABEL_GAP))
            .px_2()
            .rounded_full()
            .bg(rgb(theme::GROUND))
            .border_1()
            .border_color(rgba(theme::HAIRLINE))
            .flex()
            .items_center()
            .text_size(theme::LABEL_SIZE)
            .text_color(rgb(theme::INK_SECONDARY))
            .child(SharedString::from(format!("shared by {count}")))
    });
    let labels: Vec<Stateful<Div>> = look
        .labels
        .iter()
        .map(|&(end, row, index)| {
            let number = status.sessions[index].number;
            let is_chosen = chosen == Some(index);
            div()
                .id(("session-label", index))
                .absolute()
                .left(relative(end as f32 / span))
                .top(px(row_middle(row) - LABEL_HEIGHT / 2.0))
                .h(px(LABEL_HEIGHT))
                .ml(px(LABEL_GAP))
                .px_2()
                .rounded_full()
                .border_1()
                .flex()
                .items_center()
                .whitespace_nowrap()
                .text_size(theme::SMALL_TEXT_SIZE)
                .when(is_chosen, |label| {
                    label
                        .bg(rgba(theme::ACCENT_TINT))
                        .border_color(rgba(theme::ACCENT_OUTLINE))
                        .text_color(rgb(theme::ACCENT))
                        .font_weight(FontWeight::SEMIBOLD)
                })
                .when(!is_chosen, |label| {
                    label
                        .bg(rgb(theme::GROUND))
                        .border_color(rgba(theme::HAIRLINE))
                        .text_color(rgb(theme::INK_SECONDARY))
                })
                .child(SharedString::from(describe_session(status, index)))
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                    choice_of(view).session = Some(number);
                    cx.notify();
                }))
        })
        .collect();
    let height = 2.0 * TREE_PAD + look.rows as f32 * TREE_ROW_HEIGHT;
    let marks = AxisMarks::default();
    let (painted, grid_marks) = (look.clone(), marks.clone());
    let positions = div()
        .absolute()
        .top_0()
        .bottom_0()
        .left(px(TREE_LEFT))
        .right(px(LABEL_ROOM))
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| paint_tree(&painted, &grid_marks, bounds, window),
            )
            .absolute()
            .size_full(),
        )
        .children(notes)
        .children(labels);
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .id("session-tree")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .child(div().relative().w_full().h(px(height)).child(positions)),
        )
        .child(render_axis(marks, look.span))
        .child(render_key())
}

/// Paints the tree of `look` in `bounds`, the room of its positions: the
/// positions' grid at the axis's `marks`, the runs, the forks' dots and the
/// snapshots' ticks.
fn paint_tree(look: &TreeLook, marks: &AxisMarks, bounds: Bounds<Pixels>, window: &mut Window) {
    let x =
        |position: u64| bounds.origin.x + bounds.size.width * (position as f32 / look.span as f32);
    let y = |row: usize| bounds.origin.y + px(TREE_PAD + (row as f32 + 0.5) * TREE_ROW_HEIGHT);
    for mark in find_axis_marks(marks, look.span, bounds.size.width, window) {
        let line = Bounds::new(
            point(x(mark), bounds.origin.y),
            size(px(GRID_WIDTH), bounds.size.height),
        );
        window.paint_quad(fill(line, rgba(theme::TRACK)));
    }
    for run in &look.runs {
        let (start, end, row_y) = (x(run.start), x(run.end), y(run.row));
        let thickness = px(run.thickness);
        let mut flat_start = start;
        if let Some(parent_row) = run.parent_row.filter(|&row| row != run.row) {
            // The run leaves its parent's row on a curve.
            let parent_y = y(parent_row);
            let length = px(CURVE_LENGTH.min(f32::from(end - start) * CURVE_SHARE));
            let mut curve = PathBuilder::stroke(thickness);
            curve.move_to(point(start, parent_y));
            curve.cubic_bezier_to(
                point(start + length, row_y),
                point(start + length / 2.0, parent_y),
                point(start + length / 2.0, row_y),
            );
            // A curve that fails to build stays blank.
            if let Ok(path) = curve.build() {
                window.paint_path(path, rgb(run.color));
            }
            flat_start = start + length;
        }
        let half = thickness / 2.0;
        let flat = Bounds::new(
            point(flat_start - half, row_y - half),
            size((end - flat_start).max(px(0.0)) + thickness, thickness),
        );
        window.paint_quad(fill(flat, rgb(run.color)).corner_radii(half));
    }
    let radius = px(FORK_RADIUS);
    for &(position, row) in &look.forks {
        let dot = Bounds::new(
            point(x(position) - radius, y(row) - radius),
            size(radius * 2.0, radius * 2.0),
        );
        let quad = fill(dot, rgb(theme::GROUND))
            .corner_radii(radius)
            .border_widths(px(FORK_OUTLINE))
            .border_color(rgb(theme::INK_SECONDARY));
        window.paint_quad(quad);
    }
    let (width, height) = (px(TICK_SIZE.0), px(TICK_SIZE.1));
    let halo = px(TICK_HALO);
    for &(position, row) in &look.ticks {
        let corner = point(x(position) - width / 2.0, y(row) - height / 2.0);
        let around = Bounds::new(
            point(corner.x - halo, corner.y - halo),
            size(width + halo * 2.0, height + halo * 2.0),
        );
        window.paint_quad(fill(around, rgb(theme::GROUND)).corner_radii(width / 2.0 + halo));
        let tick = Bounds::new(corner, size(width, height));
        window.paint_quad(fill(tick, rgb(theme::INK)).corner_radii(width / 2.0));
    }
}

/// Returns the positions' axis under the tree, for positions up to `span`:
/// the name of each of `marks` under its grid line.
fn render_axis(marks: AxisMarks, span: u64) -> impl IntoElement {
    div().relative().flex_none().h(px(AXIS_HEIGHT)).child(
        canvas(
            |_, _, _| (),
            move |bounds, _, window, cx| paint_axis(&marks, span, bounds, window, cx),
        )
        .absolute()
        .top_0()
        .bottom_0()
        .left(px(TREE_LEFT))
        .right(px(LABEL_ROOM)),
    )
}

/// Paints the names of the axis's `marks`, for positions up to `span`, in
/// `bounds`, the room of the tree's positions: each from its mark on.
fn paint_axis(
    marks: &AxisMarks,
    span: u64,
    bounds: Bounds<Pixels>,
    window: &mut Window,
    cx: &mut App,
) {
    let marks = find_axis_marks(marks, span, bounds.size.width, window);
    let style = find_axis_style(window);
    for (i, &mark) in marks.iter().enumerate() {
        let name = name_axis_mark(mark, i + 1 == marks.len());
        let line = shape_axis_name(&name, &style, window);
        let x = bounds.origin.x + bounds.size.width * (mark as f32 / span as f32);
        // A name that fails to paint stays blank.
        let _ = line.paint(point(x, bounds.origin.y), bounds.size.height, window, cx);
    }
}

/// Returns the key under the axis: the colors of a decoding and an idle
/// session, a shared run, a snapshot and a fork.
fn render_key() -> impl IntoElement {
    let line = |color: u32, height: f32, name: &'static str| {
        div()
            .flex()
            .items_center()
            .gap_1p5()
            .child(
                div()
                    .w(px(SWATCH_SIZE.0))
                    .h(px(height))
                    .rounded_full()
                    .bg(rgb(color)),
            )
            .child(name)
    };
    div()
        .flex_none()
        .h(px(AXIS_HEIGHT))
        .flex()
        .items_center()
        .gap_4()
        .text_size(theme::LABEL_SIZE)
        .text_color(rgb(theme::INK_SECONDARY))
        .child(line(theme::ACCENT, SWATCH_SIZE.1, "a request runs in it"))
        .child(line(IDLE_RUN, SWATCH_SIZE.1, "idle"))
        .child(line(
            theme::INK_SECONDARY,
            find_thickness(2),
            "shared: thicker for more sessions",
        ))
        .child(
            div()
                .flex()
                .items_center()
                .gap_1p5()
                .child(
                    div()
                        .w(px(TICK_SIZE.0))
                        .h(px(TICK_SIZE.1 * 0.7))
                        .rounded_full()
                        .bg(rgb(theme::INK)),
                )
                .child("prompt-end snapshot"),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_1p5()
                .child(
                    div()
                        .size(px(FORK_RADIUS * 2.0))
                        .rounded_full()
                        .border_1()
                        .border_color(rgb(theme::INK_SECONDARY)),
                )
                .child("fork"),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// deepseek-v4.1-flash's status as the worker builds it: five sessions in
    /// the order of their tokens. Session 5 decodes request 5. Sessions 2, 3,
    /// 4 and 1 share their first 7 tokens, and all share 2.
    const STATUS: &str = r#"{
        "loaded": true, "phase": "decode", "state_cache_gib": 0.33,
        "requests": [{"request": 5, "status": "decoding", "session": 5,
                      "prompt_tokens": 23, "generated_tokens": 581}],
        "sessions": [
            {"session": 5, "tokens": 604, "idle_seconds": 0, "busy": true,
             "bytes": 53687091, "prompt_end": 23, "shared_with_next": 2},
            {"session": 2, "tokens": 550, "idle_seconds": 23, "busy": false,
             "bytes": 53687091, "prompt_end": 518, "shared_with_next": 7},
            {"session": 3, "tokens": 469, "idle_seconds": 30, "busy": false,
             "bytes": 53687091, "prompt_end": 437, "shared_with_next": 7},
            {"session": 4, "tokens": 434, "idle_seconds": 23, "busy": false,
             "bytes": 53687091, "prompt_end": 402, "shared_with_next": 7},
            {"session": 1, "tokens": 673, "idle_seconds": 44, "busy": false,
             "bytes": 53687091, "prompt_end": 625, "shared_with_next": 0}],
        "totals": {"requests": 4, "prompt_tokens": 1938, "reused_tokens": 12},
        "plans": {"cold": 1, "forked": 4}
    }"#;

    /// Returns the test's status.
    fn status() -> ModelStatus {
        serde_json::from_str(STATUS).expect("the worker's form")
    }

    #[test]
    fn the_tree_draws_shared_runs_over_the_sessions_own_runs() {
        let look = lay_out_tree(&status());
        assert_eq!(look.span, 673);
        assert_eq!(look.rows, 5);
        // all five share 2 tokens, and four of them 7
        let shared: Vec<(u64, u64, f32)> = look
            .runs
            .iter()
            .filter(|run| run.color == theme::INK_SECONDARY)
            .map(|run| (run.start, run.end, run.thickness))
            .collect();
        assert_eq!(
            shared,
            [(0, 2, find_thickness(5)), (2, 7, find_thickness(4))]
        );
        // the shared runs come after the sessions' own runs
        let first_shared = look
            .runs
            .iter()
            .position(|run| run.color == theme::INK_SECONDARY);
        assert_eq!(first_shared, Some(look.runs.len() - 2));
        // session 5 decodes: its own run is in the accent
        let decoding: Vec<(u64, u64)> = look
            .runs
            .iter()
            .filter(|run| run.color == theme::ACCENT)
            .map(|run| (run.start, run.end))
            .collect();
        assert_eq!(decoding, [(2, 604)]);
        assert!(find_thickness(5) > find_thickness(4));
        assert!(find_thickness(1000) <= THICKNESS_CEILING);
        // the runs part at 2 and at 7
        assert_eq!(look.forks, [(2, 0), (7, 1)]);
        // each session's prompt end, on its own run
        assert_eq!(look.ticks.len(), 5);
        assert!(look.ticks.contains(&(23, 0)));
        // every session has a label at its end
        assert_eq!(look.labels.len(), 5);
        assert_eq!(look.notes, [(0, 0, 5), (2, 1, 4)]);
    }

    #[test]
    fn the_figures_and_labels_read_as_the_terminal_ui_reads_them() {
        let status = status();
        assert_eq!(
            describe_states(&status),
            "5 sessions · 0.33 GiB of states · 1% of prompt tokens reused · \
             cold 1 · continued 0 · repeated 0 · forked 4 · loaded 0"
        );
        assert_eq!(
            describe_session(&status, 0),
            "session 5 · decoding #5 · 0.05 GiB"
        );
        assert_eq!(
            describe_session(&status, 4),
            "session 1 · idle 44 s · 0.05 GiB"
        );
        // without a choice, the session used last
        assert_eq!(find_chosen_session(&status.sessions, None), Some(0));
        assert_eq!(find_chosen_session(&status.sessions, Some(3)), Some(2));
        assert_eq!(find_chosen_session(&status.sessions, Some(99)), Some(0));
    }

    /// The axis takes the smallest step that leaves few marks, and a larger
    /// one where the marks' names would not fit between them.
    #[test]
    fn the_axis_takes_the_smallest_step_whose_names_fit() {
        // A name 6 points wide for each of its letters.
        let measure = |name: &str| px(6.0 * name.chars().count() as f32);
        let wide = px(2000.0);
        assert_eq!(list_axis_marks(673, wide, measure), [0, 200, 400, 600]);
        assert_eq!(
            list_axis_marks(42_000, wide, measure),
            [0, 10_000, 20_000, 30_000, 40_000]
        );
        assert_eq!(list_axis_marks(3, wide, measure), [0, 1, 2, 3]);
        // Across 150 points, a step of 10,000 of 42,000 tokens leaves 35.7
        // points: less than "10,000", 36 points, and the gap. A step of
        // 20,000 leaves 71.4.
        assert_eq!(
            list_axis_marks(42_000, px(150.0), measure),
            [0, 20_000, 40_000]
        );
        // With no room at all, the axis keeps its start.
        assert_eq!(list_axis_marks(42_000, px(0.0), measure), [0]);
        assert_eq!(name_axis_mark(40_000, true), "40,000 tokens");
        assert_eq!(describe_model(&status()), "decoding");
    }
}
