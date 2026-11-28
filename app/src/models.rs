//! The Models tab: one model at a time. A row of chips names each model, in
//! its color, with what it does; arrows slide the row when it holds more
//! chips than fit. A model that makes images, videos or transcripts shows its
//! jobs (jobs.rs). Another shows its states' memory at the row's right, and
//! under it the tree of its sessions along the token positions, the terminal
//! UI's tree. A run that several sessions share is dark, and thicker for more
//! sessions, up to a ceiling. A session's own run is in the accent while a
//! request runs in it, and gray while it is idle. A ring marks where runs
//! part, and a tick each session's latest prompt-end snapshot. A label at each
//! session's end chooses the session, and opens its panel beside the tree.
//! Resting the pointer on a run, a tick or a label tells its details.

use std::cell::RefCell;
use std::rc::Rc;

use eremite_status_view::session::SessionText;
use eremite_status_view::status::{Activity, ModelStatus, Phase, Session};
use eremite_status_view::tree::build_session_tree;
use gpui::{
    AnyElement, App, Bounds, ClickEvent, Context, Div, DragMoveEvent, EmptyView, FontWeight,
    IntoElement, ParentElement, PathBuilder, Pixels, ScrollHandle, ShapedLine, SharedString,
    Stateful, Styled, TextStyle, Window, canvas, div, fill, linear_color_stop, linear_gradient,
    point, prelude::*, px, relative, rgb, rgba, size,
};

use crate::feed::{ServedModel, ServerStatus};
use crate::jobs::render_jobs;
use crate::motion::{ChoiceLook, lay_over, show_choice};
use crate::session_panel::{TextMode, render_session_panel};
use crate::text::{format_count, format_duration, render_message};
use crate::theme;
use crate::tooltip::show_on_hover;

/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;
/// The height of a model's chip.
const CHIP_HEIGHT: f32 = 26.0;
/// The width of a model's dot in its chip.
const CHIP_DOT_SIZE: f32 = 8.0;
/// The width and height of the chevron in an arrow beside the chips.
const CHEVRON_SIZE: (f32, f32) = (5.0, 9.0);
/// The width of the chevron's line.
const CHEVRON_STROKE: f32 = 1.5;
/// The width of the fade at an end of the chip row where more chips lie past
/// it.
const EDGE_FADE_WIDTH: f32 = 28.0;
/// The angle of a gradient that runs from left to right, in degrees from the
/// top, clockwise.
const GRADIENT_TO_RIGHT: f32 = 90.0;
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
/// The least room for the tree's runs, between its left space and its
/// labels' room, when the session panel is dragged wider.
const TREE_LEAST_RUNS: f32 = 200.0;
/// The narrowest the tree can be: its left space, the least room for its
/// runs, and its labels' room.
const TREE_LEAST_WIDTH: f32 = TREE_LEFT + TREE_LEAST_RUNS + LABEL_ROOM;
/// The narrowest the session panel can be dragged: room for its header's
/// name, size, mode switch and close button.
const PANEL_LEAST_WIDTH: f32 = 320.0;
/// The width of the line that shows on the edge between the tree and the
/// session panel while the pointer is on it.
const EDGE_LINE_WIDTH: f32 = 2.0;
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
/// The space between a label above or under a row's line and where a label
/// on the line would be, so that the two never touch.
const LABEL_TIER_GAP: f32 = 2.0;
/// The height of the band around a run's line that shows the run's tooltip.
const HOVER_BAND: f32 = 16.0;
/// The width around a snapshot's tick that shows the tick's tooltip.
const TICK_HOVER_WIDTH: f32 = 8.0;
/// The height of the positions' axis.
const AXIS_HEIGHT: f32 = 16.0;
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

/// What the Models tab chose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModelsChoice {
    /// The chosen model's index in the server's models.
    pub model: usize,
    /// The number of the chosen session. None chooses the session used last.
    pub session: Option<u64>,
    /// Whether the session panel is closed.
    pub panel_closed: bool,
    /// How the session panel shows the session's text.
    pub text_mode: TextMode,
    /// The width in points that the session panel was dragged to. None keeps
    /// its first width.
    pub panel_width: Option<f32>,
    /// The session whose state the next click on its delete button deletes.
    pub delete_armed: Option<u64>,
    /// The session whose state the window asks the server to delete.
    pub delete_asked: Option<u64>,
}

impl ModelsChoice {
    /// Chooses the model at `index`: another model shows the session that it
    /// used last, and forgets a delete that a first click armed.
    pub fn choose_model(&mut self, index: usize) {
        if self.model != index {
            self.model = index;
            self.session = None;
            self.delete_armed = None;
        }
    }
}

/// Returns the Models tab of `status`, with what `choice` chose. `text` is the
/// chosen model's session text, once the server answered, and `scroll` keeps
/// its messages' scroll; `chips` keeps the chip row's scroll. A click changes
/// the choice that `choice_of` finds in the window's view `V`.
pub fn render_models<V: 'static>(
    status: &ServerStatus,
    (choice, choice_of): (ModelsChoice, fn(&mut V) -> &mut ModelsChoice),
    (text, scroll): (Option<&SessionText>, &ScrollHandle),
    chips: &ScrollHandle,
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
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme::GAP)
                .child(div().flex_1().min_w_0().child(render_chips(
                    status,
                    choice,
                    (choice_of, chips),
                    cx,
                )))
                .when(!status.models[model].kind.makes_jobs(), |row| {
                    row.child(render_states_memory(&status.models[model].status))
                }),
        )
        .child(if status.models[model].kind.makes_jobs() {
            render_jobs(&status.models[model], model)
        } else {
            render_states(
                &status.models[model].status,
                (choice, choice_of),
                (text, scroll),
                cx,
            )
        })
        .into_any_element()
}

/// Which way an arrow beside the chips scrolls their row.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slide {
    /// Back, to the chips before.
    Back,
    /// On, to the chips after.
    On,
}

/// Returns the chip that an arrow going `slide` brings into view: going on,
/// the first chip that ends past the row's right edge; going back, the last
/// that starts before its left edge. `view` is the row's left and right edge,
/// and `spans` each chip's left and right edge where it now shows. None when
/// every chip that way shows whole.
fn find_chip_to_show(view: (f32, f32), spans: &[(f32, f32)], slide: Slide) -> Option<usize> {
    /// The part of a point by which a chip may pass an edge and still count
    /// as shown whole: layout rounds edges to fractions of a point.
    const EDGE_SLACK: f32 = 0.5;
    match slide {
        Slide::On => spans
            .iter()
            .position(|&(_, right)| right > view.1 + EDGE_SLACK),
        Slide::Back => spans
            .iter()
            .rposition(|&(left, _)| left < view.0 - EDGE_SLACK),
    }
}

/// Returns the arrow that scrolls the chip row `chips` of `count` chips going
/// `slide`, or a dimmed arrow when `enabled` is false: a round button with a
/// chevron.
fn render_arrow<V: 'static>(
    slide: Slide,
    enabled: bool,
    (chips, count): (&ScrollHandle, usize),
    cx: &mut Context<V>,
) -> Stateful<Div> {
    let chevron = canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let center = bounds.center();
            let (half_width, half_height) = (px(CHEVRON_SIZE.0 / 2.0), px(CHEVRON_SIZE.1 / 2.0));
            let (tip, tail) = match slide {
                Slide::Back => (center.x - half_width, center.x + half_width),
                Slide::On => (center.x + half_width, center.x - half_width),
            };
            let mut path = PathBuilder::stroke(px(CHEVRON_STROKE));
            path.move_to(point(tail, center.y - half_height));
            path.line_to(point(tip, center.y));
            path.line_to(point(tail, center.y + half_height));
            if let Ok(path) = path.build() {
                window.paint_path(path, rgb(theme::INK_SECONDARY));
            }
        },
    )
    .size_full();
    let name = match slide {
        Slide::Back => "earlier-models",
        Slide::On => "later-models",
    };
    let arrow = div()
        .id(name)
        .flex_none()
        .size(px(CHIP_HEIGHT))
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .border_1()
        .border_color(rgba(theme::HAIRLINE))
        .child(chevron);
    if !enabled {
        return arrow.opacity(theme::DISABLED_OPACITY);
    }
    let chips = chips.clone();
    arrow
        .hover(|arrow| arrow.bg(rgb(theme::PANEL)))
        .on_click(cx.listener(move |_, _: &ClickEvent, _, cx| {
            let view = chips.bounds();
            let shift = chips.offset().x;
            let spans: Vec<(f32, f32)> = (0..count)
                .filter_map(|index| chips.bounds_for_item(index))
                .map(|chip| {
                    (
                        f32::from(chip.left() + shift),
                        f32::from(chip.right() + shift),
                    )
                })
                .collect();
            let edges = (f32::from(view.left()), f32::from(view.right()));
            if let Some(index) = find_chip_to_show(edges, &spans, slide) {
                chips.scroll_to_item(index);
                cx.notify();
            }
        }))
}

/// Returns the row of the models' chips, which scrolls sideways when they do
/// not all fit: then round arrows at its ends bring the next chip into view,
/// and the row fades out at an end where more chips lie past it. `chips`
/// keeps the row's scroll.
fn render_chips<V: 'static>(
    status: &ServerStatus,
    choice: ModelsChoice,
    (choice_of, chips): (fn(&mut V) -> &mut ModelsChoice, &ScrollHandle),
    cx: &mut Context<V>,
) -> impl IntoElement {
    let count = status.models.len();
    let looks = list_chip_looks();
    let row: Vec<AnyElement> = status
        .models
        .iter()
        .enumerate()
        .map(|(index, model)| {
            let chip = render_chip(index, model).on_click(cx.listener(
                move |view, _: &ClickEvent, _, cx| {
                    choice_of(view).choose_model(index);
                    cx.notify();
                },
            ));
            show_choice(chip, ("chosen-chip", index), index == choice.model, looks)
        })
        .collect();
    // The row's scroll in the frame before tells whether the chips overflow
    // and how far the row has scrolled.
    let most = chips.max_offset().width;
    let overflows = most > px(0.0);
    let scrolled = -chips.offset().x;
    let (more_before, more_after) = (scrolled > px(0.0), scrolled < most);
    let fade = |at_left: bool| {
        let (from, to) = if at_left {
            (rgb(theme::GROUND), rgba(theme::CLEAR_GROUND))
        } else {
            (rgba(theme::CLEAR_GROUND), rgb(theme::GROUND))
        };
        div()
            .absolute()
            .top_0()
            .bottom_0()
            .w(px(EDGE_FADE_WIDTH))
            .when(at_left, |fade| fade.left_0())
            .when(!at_left, |fade| fade.right_0())
            .bg(linear_gradient(
                GRADIENT_TO_RIGHT,
                linear_color_stop(from, 0.0),
                linear_color_stop(to, 1.0),
            ))
    };
    let earlier = overflows.then(|| render_arrow(Slide::Back, more_before, (chips, count), cx));
    let later = overflows.then(|| render_arrow(Slide::On, more_after, (chips, count), cx));
    div()
        .flex()
        .items_center()
        .gap_1p5()
        .children(earlier)
        .child(
            div()
                .relative()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .id("model-chips")
                        .overflow_x_scroll()
                        .track_scroll(chips)
                        .flex()
                        .gap_1p5()
                        .children(row),
                )
                .when(overflows && more_before, |row| row.child(fade(true)))
                .when(overflows && more_after, |row| row.child(fade(false))),
        )
        .children(later)
}

/// Returns the colors of a model's chip, plain and chosen: gray on the
/// window's ground, or in the accent.
fn list_chip_looks() -> (ChoiceLook, ChoiceLook) {
    let picked_ground = lay_over(theme::ACCENT_TINT, theme::GROUND);
    (
        ChoiceLook {
            ground: theme::PANEL,
            outline: lay_over(theme::HAIRLINE, theme::PANEL),
            ink: theme::INK,
        },
        ChoiceLook {
            ground: picked_ground,
            outline: lay_over(theme::ACCENT_OUTLINE, picked_ground),
            ink: theme::ACCENT,
        },
    )
}

/// Returns the chip of `model`, the model at `index`, without its colors: its
/// dot in its color, a ring while it is not loaded; its name; and what it
/// does.
fn render_chip(index: usize, model: &ServedModel) -> Stateful<Div> {
    let color = theme::model_color(index);
    let dot = div().flex_none().size(px(CHIP_DOT_SIZE)).rounded_full();
    let dot = if model.status.loaded {
        dot.bg(rgb(color))
    } else {
        dot.border_1().border_color(rgb(color))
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
        .child(dot)
        .child(
            div()
                .font_weight(FontWeight::MEDIUM)
                .child(SharedString::from(model.id.clone())),
        )
        .child(
            div()
                .text_color(rgb(theme::INK_TERTIARY))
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

/// Returns the memory of the states of the model of `status`, which tells
/// the model's state room on hover.
fn render_states_memory(status: &ModelStatus) -> impl IntoElement {
    div()
        .id("states-memory")
        .flex_none()
        .text_size(theme::SMALL_TEXT_SIZE)
        .font_weight(FontWeight::SEMIBOLD)
        .child(SharedString::from(format!(
            "{:.2} GiB",
            status.state_cache_gib
        )))
        .block_mouse_except_scroll()
        .on_hover(show_on_hover(format!(
            "States in memory: {:.2} of {:.2} GiB",
            status.state_cache_gib, status.state_cache_limit_gib
        )))
}

/// What the edge between the tree and the session panel drags.
struct PanelEdge;

/// Returns the width of the session panel when it is dragged to `wanted`
/// points, in a room `room` points wide that it shares with the tree and the
/// edge between them: at least PANEL_LEAST_WIDTH, and at most what leaves the
/// tree its least width.
fn fit_panel_width(wanted: f32, room: f32) -> f32 {
    let most = room - TREE_LEAST_WIDTH - f32::from(theme::GAP);
    wanted.min(most).max(PANEL_LEAST_WIDTH)
}

/// Returns the States of the model of `status`: the tree of its sessions with
/// its axis, and the chosen session's panel beside it unless it is closed; or
/// a note while the model has no sessions. Dragging the edge between the tree
/// and the panel widens or narrows the panel, and the tree takes the rest.
fn render_states<V: 'static>(
    status: &ModelStatus,
    (choice, choice_of): (ModelsChoice, fn(&mut V) -> &mut ModelsChoice),
    (text, scroll): (Option<&SessionText>, &ScrollHandle),
    cx: &mut Context<V>,
) -> AnyElement {
    if status.sessions.is_empty() {
        return render_message("No sessions yet".into());
    }
    let tree = render_tree(status, choice.session, choice_of, cx);
    let chosen = find_chosen_session(&status.sessions, choice.session);
    let panel = match chosen.filter(|_| !choice.panel_closed) {
        Some(index) => Some(render_session_panel(
            status,
            index,
            text,
            scroll,
            (choice, choice_of),
            cx,
        )),
        None => None,
    };
    // The edge is the gap between the tree and the panel; a line in it shows
    // while the pointer is on it.
    let edge = panel.is_some().then(|| {
        div()
            .id("panel-edge")
            .group("panel-edge")
            .flex_none()
            .w(theme::GAP)
            .flex()
            .justify_center()
            .cursor_col_resize()
            .child(
                div()
                    .w(px(EDGE_LINE_WIDTH))
                    .h_full()
                    .rounded_full()
                    .group_hover("panel-edge", |line| line.bg(rgba(theme::ACCENT_OUTLINE))),
            )
            .on_drag(PanelEdge, |_, _, _, cx| cx.new(|_| EmptyView))
    });
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .child(div().flex_1().min_w_0().flex().flex_col().child(tree))
        .children(edge)
        .children(panel)
        .on_drag_move(
            cx.listener(move |view, event: &DragMoveEvent<PanelEdge>, _, cx| {
                let bounds = event.bounds;
                let wanted = bounds.right() - event.event.position.x - theme::GAP / 2.0;
                let width = fit_panel_width(f32::from(wanted), f32::from(bounds.size.width));
                choice_of(view).panel_width = Some(width);
                cx.notify();
            }),
        )
        .into_any_element()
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
    /// The sessions that share it.
    sessions: usize,
    /// The index of the session whose own run it is, or None for a shared run.
    session: Option<usize>,
}

/// Where a session's label sits against its row's line.
#[derive(Clone, Copy, Debug, PartialEq)]
enum LabelPlace {
    /// On the line, after the row's last run.
    OnLine,
    /// Above the line, where the row goes on past the session's end.
    Above,
    /// Under the line, where the row goes on past the session's end and a
    /// label sits above the line before it.
    Under,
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
    /// The sessions' labels: each the position where the session ends, its
    /// row, where the label sits against the row's line, and the session's
    /// index.
    labels: Vec<(u64, usize, LabelPlace, usize)>,
    /// The highest position: the axis's end.
    span: u64,
    /// The tree's rows.
    rows: usize,
}

/// Lays out the tree of the sessions of `status`: each run's look, the
/// forks, the snapshots' ticks, the sessions' labels and the axis's end.
fn lay_out_tree(status: &ModelStatus) -> TreeLook {
    let sessions = &status.sessions;
    let (nodes, rows) = build_session_tree(sessions);
    let span = nodes.iter().map(|node| node.end).max().unwrap_or(0).max(1);
    let mut own = Vec::new();
    let mut shared = Vec::new();
    for node in &nodes {
        let count = node.sessions.len();
        let (thickness, color) = if count > 1 {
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
            sessions: count,
            session: (count == 1).then_some(node.sessions.start),
        };
        if count > 1 { &mut shared } else { &mut own }.push(run);
    }
    let forks = nodes
        .iter()
        .filter(|node| node.children.len() > 1)
        .map(|node| (node.end, node.row))
        .collect();
    // A session's label sits on its row's line where the row ends. Where the
    // row goes on, the labels sit above and under the line by turns, so that
    // none covers the next one.
    let mut turns = vec![false; rows];
    let mut labels = Vec::new();
    for node in &nodes {
        for (k, &session) in node.ending.iter().enumerate() {
            let place = if node.children.is_empty() && k == 0 {
                LabelPlace::OnLine
            } else {
                let under = turns[node.row];
                turns[node.row] = !under;
                if under {
                    LabelPlace::Under
                } else {
                    LabelPlace::Above
                }
            };
            labels.push((node.end, node.row, place, session));
        }
    }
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
pub fn find_chosen_session(sessions: &[Session], chosen: Option<u64>) -> Option<usize> {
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

/// Returns the label of the session at `index` of `status`: its number and
/// its GiB.
fn describe_session(status: &ModelStatus, index: usize) -> String {
    let session = &status.sessions[index];
    format!(
        "session {} · {:.2} GiB",
        session.number,
        session.bytes as f64 / GIB
    )
}

/// Returns the tooltip of the session at `index` of `status`: what the request
/// in it does or how long it has been idle, and its tokens.
fn describe_session_tip(status: &ModelStatus, index: usize) -> String {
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
                Activity::Decoding => "decoding",
                Activity::Waiting => "waiting",
            };
            format!("{what} #{}", request.id)
        }
        None => format!("idle {}", format_duration(session.idle_seconds as u64)),
    };
    format!(
        "Session {}: {doing}, {} tokens",
        session.number,
        format_count(session.tokens as f64)
    )
}

/// Returns the tooltip of `run` of the tree of `status`: who holds it and its
/// token positions.
fn describe_run(status: &ModelStatus, run: &Run) -> String {
    let span = format!(
        "tokens {} to {}",
        format_count(run.start as f64),
        format_count(run.end as f64)
    );
    match run.session {
        Some(index) => format!("Session {}: {span}", status.sessions[index].number),
        None => format!("Shared by {} sessions: {span}", run.sessions),
    }
}

/// Returns the tree of the sessions of `status` with its axis. The tree
/// scrolls when its rows are more than the room holds. A session's label
/// chooses it; `chosen` is the chosen session's number.
fn render_tree<V: 'static>(
    status: &ModelStatus,
    chosen: Option<u64>,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> impl IntoElement + use<V> {
    let look = lay_out_tree(status);
    let chosen = find_chosen_session(&status.sessions, chosen);
    let span = look.span as f32;
    let row_middle = |row: usize| TREE_PAD + (row as f32 + 0.5) * TREE_ROW_HEIGHT;
    let run_targets: Vec<Stateful<Div>> = look
        .runs
        .iter()
        .enumerate()
        .map(|(index, run)| {
            div()
                .id(("run", index))
                .absolute()
                .left(relative(run.start as f32 / span))
                .w(relative((run.end - run.start) as f32 / span))
                .top(px(row_middle(run.row) - HOVER_BAND / 2.0))
                .h(px(HOVER_BAND))
                .block_mouse_except_scroll()
                .on_hover(show_on_hover(describe_run(status, run)))
        })
        .collect();
    let tick_targets = look
        .ticks
        .iter()
        .enumerate()
        .map(|(index, &(position, row))| {
            div()
                .id(("tick", index))
                .absolute()
                .left(relative(position as f32 / span))
                .ml(px(-TICK_HOVER_WIDTH / 2.0))
                .top(px(row_middle(row) - TICK_SIZE.1 / 2.0))
                .w(px(TICK_HOVER_WIDTH))
                .h(px(TICK_SIZE.1))
                .block_mouse_except_scroll()
                .on_hover(show_on_hover(format!(
                    "Prompt-end snapshot at token {}",
                    format_count(position as f64)
                )))
        });
    let picked_ground = lay_over(theme::ACCENT_TINT, theme::GROUND);
    let label_looks = (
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
    );
    let labels: Vec<AnyElement> = look
        .labels
        .iter()
        .map(|&(end, row, place, index)| {
            let number = status.sessions[index].number;
            let on_line = row_middle(row) - LABEL_HEIGHT / 2.0;
            let top = match place {
                LabelPlace::OnLine => on_line,
                LabelPlace::Above => on_line - LABEL_HEIGHT - LABEL_TIER_GAP,
                LabelPlace::Under => on_line + LABEL_HEIGHT + LABEL_TIER_GAP,
            };
            let label = div()
                .id(("session-label", index))
                .absolute()
                .left(relative(end as f32 / span))
                .top(px(top))
                .h(px(LABEL_HEIGHT))
                .ml(px(LABEL_GAP))
                .px_2()
                .rounded_full()
                .border_1()
                .flex()
                .items_center()
                .whitespace_nowrap()
                .text_size(theme::SMALL_TEXT_SIZE)
                .child(SharedString::from(describe_session(status, index)))
                .block_mouse_except_scroll()
                .on_hover(show_on_hover(describe_session_tip(status, index)))
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                    let choice = choice_of(view);
                    choice.session = Some(number);
                    choice.panel_closed = false;
                    choice.delete_armed = None;
                    cx.notify();
                }));
            show_choice(
                label,
                ("chosen-session", number),
                chosen == Some(index),
                label_looks,
            )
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
        .children(run_targets)
        .children(tick_targets)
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

    /// Another model shows the session that it used last, and forgets a
    /// delete that a first click armed, as another session does: back on the
    /// first model, its session asks for two clicks again.
    #[test]
    fn choosing_another_model_forgets_an_armed_delete() {
        let mut choice = ModelsChoice {
            session: Some(3),
            delete_armed: Some(3),
            ..ModelsChoice::default()
        };
        choice.choose_model(0);
        assert_eq!(choice.delete_armed, Some(3), "the same model keeps it");
        choice.choose_model(1);
        assert_eq!((choice.model, choice.session), (1, None));
        assert_eq!(choice.delete_armed, None);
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
        // a shared run tells how many share it; an own run, whose it is
        let status = status();
        assert_eq!(
            describe_run(&status, &look.runs[5]),
            "Shared by 5 sessions: tokens 0 to 2"
        );
        assert_eq!(
            describe_run(&status, &look.runs[0]),
            "Session 5: tokens 2 to 604"
        );
    }

    #[test]
    fn an_arrow_shows_the_next_chip_that_its_way_hides() {
        // a row from 0 to 300 that scrolled 50 points on: the first chip is
        // cut at the left, the third at the right
        let spans = [(-50.0, 70.0), (76.0, 196.0), (202.0, 322.0)];
        assert_eq!(find_chip_to_show((0.0, 300.0), &spans, Slide::On), Some(2));
        assert_eq!(
            find_chip_to_show((0.0, 300.0), &spans, Slide::Back),
            Some(0)
        );
        // chips that pass an edge by less than the slack count as whole
        let spans = [(0.0, 120.0), (126.0, 300.3)];
        assert_eq!(find_chip_to_show((0.0, 300.0), &spans, Slide::On), None);
        assert_eq!(find_chip_to_show((0.0, 300.0), &spans, Slide::Back), None);
    }

    #[test]
    fn a_dragged_panel_keeps_its_least_width_and_the_trees() {
        let room = 1200.0;
        assert_eq!(fit_panel_width(500.0, room), 500.0);
        // narrower than its least width
        assert_eq!(fit_panel_width(100.0, room), PANEL_LEAST_WIDTH);
        // so wide that the tree would get less than its least width
        let most = room - TREE_LEAST_WIDTH - f32::from(theme::GAP);
        assert_eq!(fit_panel_width(room, room), most);
        // a room too small for both keeps the panel's least width
        assert_eq!(fit_panel_width(500.0, 400.0), PANEL_LEAST_WIDTH);
    }

    #[test]
    fn a_label_where_its_row_goes_on_sits_off_the_line() {
        // Session 7 ends at 8 tokens where session 8 goes on in its row, to
        // 11; session 9 parts from them at 2.
        let status: ModelStatus = serde_json::from_str(
            r#"{"sessions": [
                {"session": 7, "tokens": 8, "shared_with_next": 8},
                {"session": 8, "tokens": 11, "shared_with_next": 2},
                {"session": 9, "tokens": 11, "shared_with_next": 0}]}"#,
        )
        .expect("the worker's form");
        let look = lay_out_tree(&status);
        let mut places: Vec<(usize, u64, LabelPlace)> = look
            .labels
            .iter()
            .map(|&(end, _, place, index)| (index, end, place))
            .collect();
        places.sort_by_key(|&(index, _, _)| index);
        assert_eq!(
            places,
            [
                (0, 8, LabelPlace::Above),
                (1, 11, LabelPlace::OnLine),
                (2, 11, LabelPlace::OnLine)
            ]
        );
    }

    #[test]
    fn a_sessions_label_and_tooltip_read_as_the_terminal_ui_reads_them() {
        let status = status();
        assert_eq!(describe_session(&status, 0), "session 5 · 0.05 GiB");
        assert_eq!(
            describe_session_tip(&status, 0),
            "Session 5: decoding #5, 604 tokens"
        );
        assert_eq!(
            describe_session_tip(&status, 4),
            "Session 1: idle 44 s, 673 tokens"
        );
        // a request that waits in its session waits, as the terminal UI says
        let waiting: ModelStatus = serde_json::from_value(serde_json::json!({
            "requests": [{"request": 7, "status": "waiting", "session": 3}],
            "sessions": [{"session": 3, "tokens": 48, "busy": true}]
        }))
        .unwrap();
        assert_eq!(
            describe_session_tip(&waiting, 0),
            "Session 3: waiting #7, 48 tokens"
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
