//! The Models tab: one model at a time. A row of chips names each model, in
//! its color, with what it does; arrows slide the row when it holds more
//! chips than fit. A model that makes images, videos or transcripts shows its
//! jobs (jobs.rs). A model with routed experts has a switch of its States and
//! its Experts (experts.rs) at the row's right. Its States show its states'
//! memory on the row, and under it the tree of its sessions along the token
//! positions, the terminal UI's tree. A run that several sessions share is
//! dark, and thicker for more sessions, up to a ceiling. A session's own run
//! is in the accent while a request runs in it, and its label then starts
//! with a dot in the accent; the run is gray while the session is idle. A
//! ring marks where runs part, and a tick each of a session's snapshots. A
//! label at each session's end chooses the session, and opens its panel
//! beside the tree. Resting the pointer on a run, a tick or a label tells its
//! details. A scroll with ⌘ over the tree or its axis zooms the positions
//! around the pointer; zoomed in, the tree scrolls sideways, and the axis
//! follows it.

use std::cell::RefCell;
use std::rc::Rc;

use eremite_status_view::samples::Samples;
use eremite_status_view::session::SessionText;
use eremite_status_view::status::{Activity, ModelStatus, Phase, Place, Session, SnapshotKind};
use eremite_status_view::tree::build_session_tree;
use gpui::{
    AnyElement, App, Bounds, ClickEvent, Context, DispatchPhase, Div, DragMoveEvent, EmptyView,
    FontWeight, IntoElement, ParentElement, PathBuilder, Pixels, Point, ScrollHandle,
    ScrollWheelEvent, ShapedLine, SharedString, Stateful, Styled, TextStyle, Window, canvas, div,
    fill, point, prelude::*, px, relative, rgb, rgba, size,
};

use crate::chip_row::render_chip_row;
use crate::experts::{has_experts, render_experts};
use crate::feed::{ServedModel, ServerStatus};
use crate::jobs::render_jobs;
use crate::motion::{ChoiceLook, lay_over, show_choice};
use crate::scroll_bar::{BAR_GUTTER, keep_scroll_handle, render_scroll_bar};
use crate::segmented::{SegmentPick, SegmentedLook, render_segmented};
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
/// The width of a dot of a run on the SSD only: a point more than a session's
/// own run is thick, so that the dots read as clearly as its line.
const SSD_DOT_SIZE: f32 = BASE_THICKNESS + 1.0;
/// The distance between the middles of two dots of a run on the SSD only:
/// twice a dot, so that each gap is as wide as a dot.
const SSD_DOT_SPACING: f32 = 2.0 * SSD_DOT_SIZE;
/// The points along a run's curve that its dots follow: enough that every
/// dot lies on the curve to within a fraction of a point.
const CURVE_SAMPLES: usize = 24;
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
pub const TICK_SIZE: (f32, f32) = (2.0, 17.0);
/// The white around a snapshot's tick, so that it stands off its run.
pub const TICK_HALO: f32 = 1.5;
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
pub const TICK_HOVER_WIDTH: f32 = 8.0;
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
/// The points that a scroll with ⌘ over the tree runs to double its zoom, or
/// to halve it: a short swipe on a trackpad.
const ZOOM_DOUBLING_SCROLL: f32 = 120.0;
/// The widest that one token grows as the tree zooms in, in points: wide
/// enough to tell the runs and ticks of neighboring tokens apart.
const MOST_TOKEN_WIDTH: f32 = 8.0;

/// A change to a session's state that the session panel asks the server for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateChange {
    /// Deletes the state from memory without saving it to the SSD, or the
    /// saved state of a session on the SSD only.
    Delete,
    /// Saves the state to the SSD, then deletes it from memory.
    Unload,
}

/// What the Models tab shows of a model with routed experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelView {
    /// Its sessions' states.
    #[default]
    States,
    /// Where the experts were that its decoding requests' tokens chose.
    Experts,
}

impl ModelView {
    /// The views, in the switch's order.
    const ALL: [ModelView; 2] = [ModelView::States, ModelView::Experts];

    /// Returns the view's name on the switch.
    fn name(self) -> &'static str {
        match self {
            ModelView::States => "States",
            ModelView::Experts => "Experts",
        }
    }
}

/// What the Models tab chose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModelsChoice {
    /// The chosen model's index in the server's models.
    pub model: usize,
    /// What the tab shows of a model with routed experts.
    pub view: ModelView,
    /// The number of the decoding request whose experts the Experts view
    /// shows. None, or a request that no longer decodes, shows the first.
    pub request: Option<u64>,
    /// The number of the chosen session. None chooses the session used last.
    pub session: Option<u64>,
    /// Whether the session panel is closed.
    pub panel_closed: bool,
    /// How the session panel shows the session's text.
    pub text_mode: TextMode,
    /// The width in points that the session panel was dragged to. None keeps
    /// its first width.
    pub panel_width: Option<f32>,
    /// How many times wider than the tree's room its positions are, zoomed
    /// in: the tree then scrolls sideways over them. None fits them all in
    /// the room.
    pub tree_zoom: Option<f32>,
    /// The session whose state the next click on its delete button deletes.
    pub delete_armed: Option<u64>,
    /// The session whose state the window asks the server to change, with the
    /// change.
    pub change_asked: Option<(u64, StateChange)>,
}

impl ModelsChoice {
    /// Chooses the model at `index`: another model shows the session that it
    /// used last, forgets a delete that a first click armed, and fits its
    /// tree in the room.
    pub fn choose_model(&mut self, index: usize) {
        if self.model != index {
            self.model = index;
            self.session = None;
            self.delete_armed = None;
            self.tree_zoom = None;
        }
    }
}

/// Returns the Models tab of `status`, with what `choice` chose. `text` is the
/// chosen model's session text, once the server answered, and `scroll` keeps
/// its messages' scroll; `chips` keeps the chip row's scroll. `samples` give
/// the Experts view's figures. A click changes the choice that `choice_of`
/// finds in the window's view `V`.
pub fn render_models<V: 'static>(
    (status, samples): (&ServerStatus, &Samples),
    (choice, choice_of): (ModelsChoice, fn(&mut V) -> &mut ModelsChoice),
    (text, scroll): (Option<&SessionText>, &ScrollHandle),
    chips: &ScrollHandle,
    (window, cx): (&mut Window, &mut Context<V>),
) -> AnyElement {
    let Some(last) = status.models.len().checked_sub(1) else {
        return render_message("The server serves no models".into());
    };
    let model = choice.model.min(last);
    let served = &status.models[model];
    // A model without routed experts shows its states.
    let has_experts = !served.kind.makes_jobs() && has_experts(&served.status.engine_counters);
    let view = if has_experts {
        choice.view
    } else {
        ModelView::States
    };
    // The view switch sits at the row's right end, so that the memory of the
    // states, which only the States view shows, moves nothing else.
    let row = div()
        .flex()
        .items_center()
        .gap(theme::GAP)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(render_chips(status, choice, (choice_of, chips), cx)),
        )
        .when(
            !served.kind.makes_jobs() && view == ModelView::States,
            |row| row.child(render_states_memory(&served.status)),
        )
        .when(has_experts, |row| {
            row.child(render_view_switch(view, choice_of, (window, cx)))
        });
    let body = if served.kind.makes_jobs() {
        render_jobs(served, model)
    } else if view == ModelView::Experts {
        render_experts(
            &served.status,
            (samples, model),
            (choice, choice_of),
            (window, cx),
        )
    } else {
        render_states(
            &served.status,
            (choice, choice_of),
            (text, scroll),
            (window, cx),
        )
    };
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(row)
        .child(body)
        .into_any_element()
}

/// Returns the switch of a model's views, with `view` chosen. A click on a
/// view changes the choice that `choice_of` finds in the window's view `V`. A
/// view keeps its size when it is chosen.
fn render_view_switch<V: 'static>(
    view: ModelView,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    (window, cx): (&mut Window, &mut Context<V>),
) -> impl IntoElement {
    let labels = ModelView::ALL.map(|choice| SharedString::from(choice.name()));
    let look = SegmentedLook {
        chosen: ModelView::ALL.iter().position(|&choice| choice == view),
    };
    let pick: SegmentPick<V> = Rc::new(move |window_view, place, _, cx| {
        if let Some(&choice) = ModelView::ALL.get(place) {
            choice_of(window_view).view = choice;
            cx.notify();
        }
    });
    render_segmented("model-view", &labels, look, pick, (window, cx))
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
    render_chip_row("model-chips", (row, CHIP_HEIGHT), chips, cx)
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

/// Returns what a snapshot's tick or mark says: its kind and its position.
pub fn describe_snapshot(kind: SnapshotKind, position: u64) -> String {
    let kind = match kind {
        SnapshotKind::PromptEnd => "Prompt-end snapshot",
        SnapshotKind::GenerationEnd => "Generation-end snapshot",
        SnapshotKind::Branch => "Branch snapshot",
        SnapshotKind::Other => "Snapshot",
    };
    format!("{kind} at token {}", format_count(position as f64))
}

/// Returns what a model does, for its chip: whether it loads, failed to load
/// or is not loaded, else its phase.
pub fn describe_model(status: &ModelStatus) -> &'static str {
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
    (window, cx): (&mut Window, &mut Context<V>),
) -> AnyElement {
    if status.sessions.is_empty() {
        return render_message("No sessions yet".into());
    }
    let shown = find_shown_session(&status.sessions, &choice);
    let tree = render_tree(status, (shown, choice.tree_zoom), choice_of, cx);
    let panel = shown.map(|index| {
        render_session_panel(
            status,
            index,
            (text, scroll),
            (choice, choice_of),
            (window, cx),
        )
    });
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
    /// Whether the run is on the SSD only: no session that holds it is in
    /// memory. Such a run is dotted.
    is_on_ssd_only: bool,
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
    /// The ticks of the sessions' snapshots: each a position, a row and the
    /// snapshot's kind.
    ticks: Vec<(u64, usize, SnapshotKind)>,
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
            is_on_ssd_only: sessions[node.sessions.clone()]
                .iter()
                .all(|session| session.place == Place::Ssd),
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
    // A snapshot's tick sits on the run of its session's path that holds its
    // position. Sessions that share a run share its ticks.
    let mut ticks = Vec::new();
    for (i, session) in sessions.iter().enumerate() {
        for snapshot in session
            .snapshots
            .iter()
            .filter(|snapshot| snapshot.position > 0)
        {
            let position = snapshot.position;
            let node = nodes.iter().find(|node| {
                node.sessions.contains(&i) && node.start < position && position <= node.end
            });
            let tick = node.map(|node| (position, node.row, snapshot.kind));
            if let Some(tick) = tick.filter(|tick| !ticks.contains(tick)) {
                ticks.push(tick);
            }
        }
    }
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

/// The step between the marks of the positions' axis for one drawing of the
/// tree. The first of the tree and the axis to paint works it out, so that
/// the grid's lines and the axis's names stand at the same positions.
type AxisStep = Rc<RefCell<Option<u64>>>;

/// Returns the step between the marks of the positions' axis, for `span`
/// positions across `width` points, of which those from `first` to `last`
/// show: the smallest step of AXIS_STEP_MULTIPLES times a power of ten that
/// leaves at most AXIS_MARKS_MOST steps among the positions that show, and
/// room for each shown mark's name, as `measure` measures it, and
/// AXIS_NAME_GAP before the next mark.
fn choose_axis_step(
    span: u64,
    width: Pixels,
    (first, last): (u64, u64),
    measure: impl Fn(&str) -> Pixels,
) -> u64 {
    let mut power = 1;
    loop {
        for multiple in AXIS_STEP_MULTIPLES {
            let step = multiple * power;
            if (last - first) / step > AXIS_MARKS_MOST {
                continue;
            }
            let marks = list_shown_marks(step, (first, last));
            let room = width * (step as f32 / span as f32) - px(AXIS_NAME_GAP);
            // The last shown mark's name runs on past the room's end.
            let others = &marks[..marks.len().saturating_sub(1)];
            if others
                .iter()
                .all(|&mark| measure(&name_axis_mark(mark, false)) <= room)
            {
                return step;
            }
        }
        power *= DECIMAL_BASE;
    }
}

/// Lists the marks `step` apart from position 0 that lie between `first` and
/// `last`.
fn list_shown_marks(step: u64, (first, last): (u64, u64)) -> Vec<u64> {
    (first.div_ceil(step)..=last / step)
        .map(|mark| mark * step)
        .collect()
}

/// Returns the first and the last of `span` positions that show in the room
/// of the tree's positions, zoomed `zoom` times and scrolled as the tree's
/// scroller `scroll` is.
fn find_shown_positions(span: u64, scroll: &ScrollHandle, zoom: f32) -> (u64, u64) {
    let room = find_tree_room(scroll);
    if room <= 0.0 {
        return (0, span);
    }
    let width = room * zoom;
    let scrolled = -f32::from(scroll.offset().x);
    let share = |x: f32| (x / width).clamp(0.0, 1.0) * span as f32;
    let first = share(scrolled).ceil() as u64;
    let last = (share(scrolled + room).floor() as u64).max(first);
    (first.min(span), last.min(span))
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

/// Returns the step that `step` holds. Without one, it works it out for
/// `span` positions across `width` points, of which those from the first to
/// the last of `shown` show, in the axis's text, and keeps it.
fn find_axis_step(
    step: &AxisStep,
    span: u64,
    (width, shown): (Pixels, (u64, u64)),
    window: &Window,
) -> u64 {
    *step.borrow_mut().get_or_insert_with(|| {
        let style = find_axis_style(window);
        choose_axis_step(span, width, shown, |name| {
            shape_axis_name(name, &style, window).width
        })
    })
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

/// Returns the index of the session that the States view shows chosen among
/// `sessions`, in its panel and by its label: the chosen session, or the
/// session used last, while the panel is open; none while it is closed.
fn find_shown_session(sessions: &[Session], choice: &ModelsChoice) -> Option<usize> {
    find_chosen_session(sessions, choice.session).filter(|_| !choice.panel_closed)
}

/// Returns the label of the session at `index` of `status`: its number, "on
/// the SSD" for a session on the SSD only, and its GiB.
fn describe_session(status: &ModelStatus, index: usize) -> String {
    let session = &status.sessions[index];
    let gib = session.bytes as f64 / GIB;
    match session.place {
        Place::Ssd => format!("session {} · on the SSD · {gib:.2} GiB", session.number),
        Place::Memory | Place::Other => format!("session {} · {gib:.2} GiB", session.number),
    }
}

/// Returns the tooltip of the session at `index` of `status`: what the request
/// in it does or how long it has been idle, whether it is on the SSD only, and
/// its tokens.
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
        None => {
            let idle = format_duration(session.idle_seconds as u64);
            match session.place {
                Place::Ssd => format!("on the SSD, idle {idle}"),
                Place::Memory | Place::Other => format!("idle {idle}"),
            }
        }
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
/// scrolls when its rows are more than the room holds, and sideways while
/// `zoom` widens its positions. A session's label chooses it; `shown` is the
/// index of the session whose label shows chosen. A scroll with ⌘ over the
/// tree or its axis zooms the positions around the pointer, in the choice
/// that `choice_of` finds in the window's view `V`.
fn render_tree<V: 'static>(
    status: &ModelStatus,
    (shown, zoom): (Option<usize>, Option<f32>),
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> impl IntoElement + use<V> {
    let look = lay_out_tree(status);
    let tree_scroll = keep_scroll_handle("session-tree", cx);
    let zoom = zoom.unwrap_or(1.0);
    // The room for the positions that the scroller had in the last frame:
    // less its gutter and the labels' room.
    let room = find_tree_room(&tree_scroll);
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
    // The positions as the last frame drew them, as wide as the zoom makes
    // them, so that a tick on a run's curve takes the curve's height.
    let drawn = Bounds::new(point(px(0.0), px(0.0)), size(px(room * zoom), px(0.0)));
    let tick_targets = look
        .ticks
        .iter()
        .enumerate()
        .map(|(index, &(position, row, kind))| {
            let middle = place_tick(&look, (position, row), drawn);
            div()
                .id(("tick", index))
                .absolute()
                .left(relative(position as f32 / span))
                .ml(px(-TICK_HOVER_WIDTH / 2.0))
                .top(middle.y - px(TICK_SIZE.1 / 2.0))
                .w(px(TICK_HOVER_WIDTH))
                .h(px(TICK_SIZE.1))
                .block_mouse_except_scroll()
                .on_hover(show_on_hover(describe_snapshot(kind, position)))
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
            let session = &status.sessions[index];
            let number = session.number;
            let on_line = row_middle(row) - LABEL_HEIGHT / 2.0;
            let top = match place {
                LabelPlace::OnLine => on_line,
                LabelPlace::Above => on_line - LABEL_HEIGHT - LABEL_TIER_GAP,
                LabelPlace::Under => on_line + LABEL_HEIGHT + LABEL_TIER_GAP,
            };
            let label = div()
                .id(("session-label", index))
                .debug_selector(move || format!("session-label-{number}"))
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
                .gap_1p5()
                .whitespace_nowrap()
                .text_size(theme::SMALL_TEXT_SIZE)
                .when(session.busy, |label| {
                    label.child(
                        div()
                            .debug_selector(move || format!("session-dot-{number}"))
                            .flex_none()
                            .size(theme::DOT_SIZE)
                            .rounded_full()
                            .bg(rgb(theme::ACCENT)),
                    )
                })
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
                shown == Some(index),
                label_looks,
            )
        })
        .collect();
    let height = 2.0 * TREE_PAD + look.rows as f32 * TREE_ROW_HEIGHT;
    let step = AxisStep::default();
    let (painted, grid_step, grid_scroll) = (look.clone(), step.clone(), tree_scroll.clone());
    let positions = div()
        .debug_selector(|| "tree-positions".into())
        .absolute()
        .top_0()
        .bottom_0()
        .left(px(TREE_LEFT))
        .right(px(LABEL_ROOM))
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let shown = find_shown_positions(painted.span, &grid_scroll, zoom);
                    paint_tree(&painted, (&grid_step, shown), bounds, window)
                },
            )
            .absolute()
            .size_full(),
        )
        .children(run_targets)
        .children(tick_targets)
        .children(labels);
    // Zoomed in, the positions take the room times the zoom.
    let content = div().relative().h(px(height));
    let content = if zoom > 1.0 && room > 0.0 {
        content.w(px(TREE_LEFT + room * zoom + LABEL_ROOM))
    } else {
        content.w_full()
    };
    div()
        .relative()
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
                .overflow_scroll()
                .track_scroll(&tree_scroll)
                .pr(BAR_GUTTER)
                .child(content.child(positions))
                .child(render_scroll_bar("session-tree", &tree_scroll, BAR_GUTTER)),
        )
        .child(render_axis((step, look.span), (&tree_scroll, zoom)))
        .child(render_zoom_watch(look.span, (&tree_scroll, choice_of), cx))
}

/// Returns the room in points for the tree's positions when they all fit: the
/// width that the tree's scroller `scroll` had in the last frame, less its
/// gutter, the space before position 0 and the labels' room. It is 0 before
/// the first frame.
fn find_tree_room(scroll: &ScrollHandle) -> f32 {
    let width = f32::from(scroll.bounds().size.width - BAR_GUTTER);
    (width - TREE_LEFT - LABEL_ROOM).max(0.0)
}

/// Returns the zoom of the tree after a scroll with ⌘ of `scroll` points over
/// it, from `zoom`: a scroll up zooms in, and a scroll down zooms out, to the
/// zoom that fits the `span` positions in `room` points. A token grows to
/// MOST_TOKEN_WIDTH at most.
fn zoom_tree(zoom: f32, scroll: f32, room: f32, span: u64) -> f32 {
    let most = (span as f32 * MOST_TOKEN_WIDTH / room).max(1.0);
    (zoom * (scroll / ZOOM_DOUBLING_SCROLL).exp2()).clamp(1.0, most)
}

/// Returns how far the tree scrolls to the left after its zoom changed from
/// `from` to `to`, so that the position under the pointer stays under it.
/// `pointer` is the pointer's distance from the scroller's left edge,
/// `scrolled` how far the tree was scrolled to the left, and `room` the
/// positions' room when they all fit.
fn keep_pointer_position(pointer: f32, scrolled: f32, room: f32, (from, to): (f32, f32)) -> f32 {
    // The share of all positions that lies left of the pointer.
    let share = ((pointer + scrolled - TREE_LEFT) / (room * from)).clamp(0.0, 1.0);
    (TREE_LEFT + share * room * to - pointer).max(0.0)
}

/// Returns a watch of the scrolls with ⌘ over the tree and its axis, which
/// zoom the tree's `span` positions around the pointer in the choice that
/// `choice_of` finds in the window's view `V`, and keep the position under
/// the pointer in place in the tree's scroller `scroll`. The watch takes such
/// a scroll before the tree's scroller can, and draws nothing.
fn render_zoom_watch<V: 'static>(
    span: u64,
    (scroll, choice_of): (&ScrollHandle, fn(&mut V) -> &mut ModelsChoice),
    cx: &mut Context<V>,
) -> impl IntoElement {
    let (view, scroll) = (cx.weak_entity(), scroll.clone());
    canvas(
        |_, _, _| (),
        move |bounds, _, window, _| {
            let (view, scroll) = (view.clone(), scroll.clone());
            window.on_mouse_event(move |event: &ScrollWheelEvent, phase, window, cx| {
                if phase != DispatchPhase::Capture
                    || !event.modifiers.platform
                    || !bounds.contains(&event.position)
                {
                    return;
                }
                cx.stop_propagation();
                let room = find_tree_room(&scroll);
                if room <= 0.0 {
                    return;
                }
                let lines = event.delta.pixel_delta(window.line_height());
                let pointer = f32::from(event.position.x - scroll.bounds().origin.x);
                let offset = scroll.offset();
                let _ = view.update(cx, |view, cx| {
                    let choice = choice_of(view);
                    let from = choice.tree_zoom.unwrap_or(1.0);
                    let to = zoom_tree(from, f32::from(lines.y), room, span);
                    choice.tree_zoom = (to > 1.0).then_some(to);
                    let scrolled = -f32::from(offset.x);
                    let kept = keep_pointer_position(pointer, scrolled, room, (from, to));
                    scroll.set_offset(point(px(-kept), offset.y));
                    cx.notify();
                });
            });
        },
    )
    .absolute()
    .size_full()
}

/// Paints the tree of `look` in `bounds`, the room of its positions: the
/// positions' grid at the axis's marks, `step` apart, the runs, the forks'
/// dots and the snapshots' ticks. `shown` holds the first and the last
/// positions that show; the grid's lines stand under the window's clip.
fn paint_tree(
    look: &TreeLook,
    (step, shown): (&AxisStep, (u64, u64)),
    bounds: Bounds<Pixels>,
    window: &mut Window,
) {
    let x =
        |position: u64| bounds.origin.x + bounds.size.width * (position as f32 / look.span as f32);
    let y = |row: usize| bounds.origin.y + px(TREE_PAD + (row as f32 + 0.5) * TREE_ROW_HEIGHT);
    let step = find_axis_step(step, look.span, (bounds.size.width, shown), window);
    let clip = window.content_mask().bounds;
    let marks = list_shown_marks(step, (0, look.span))
        .into_iter()
        .filter(|&mark| clip.left() <= x(mark) && x(mark) <= clip.right());
    for mark in marks {
        let line = Bounds::new(
            point(x(mark), bounds.origin.y),
            size(px(GRID_WIDTH), bounds.size.height),
        );
        window.paint_quad(fill(line, rgba(theme::TRACK)));
    }
    for run in &look.runs {
        let (start, end, row_y) = (x(run.start), x(run.end), y(run.row));
        let curve = run
            .parent_row
            .filter(|&row| row != run.row)
            .map(|row| lay_out_curve((start, end), (y(row), row_y)));
        if run.is_on_ssd_only {
            // Dots of one size along the curve and the flat part, so that the
            // run reads as a light line round the bend too, however many
            // sessions share it.
            let mut path = curve.map_or_else(
                || vec![point(start, row_y)],
                |curve| sample_curve(curve, CURVE_SAMPLES),
            );
            path.push(point(end, row_y));
            let dot = px(SSD_DOT_SIZE);
            for at in place_dots(&path, SSD_DOT_SPACING) {
                let bounds = Bounds::new(point(at.x - dot / 2.0, at.y - dot / 2.0), size(dot, dot));
                window.paint_quad(fill(bounds, rgb(run.color)).corner_radii(dot / 2.0));
            }
            continue;
        }
        let thickness = px(run.thickness);
        let flat_start = match curve {
            Some([from, first, second, to]) => {
                let mut stroke = PathBuilder::stroke(thickness);
                stroke.move_to(from);
                stroke.cubic_bezier_to(to, first, second);
                // A curve that fails to build stays blank.
                if let Ok(path) = stroke.build() {
                    window.paint_path(path, rgb(run.color));
                }
                to.x
            }
            None => start,
        };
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
    for &(position, row, _) in &look.ticks {
        let middle = place_tick(look, (position, row), bounds);
        let corner = point(middle.x - width / 2.0, middle.y - height / 2.0);
        let around = Bounds::new(
            point(corner.x - halo, corner.y - halo),
            size(width + halo * 2.0, height + halo * 2.0),
        );
        window.paint_quad(fill(around, rgb(theme::GROUND)).corner_radii(width / 2.0 + halo));
        let tick = Bounds::new(corner, size(width, height));
        window.paint_quad(fill(tick, rgb(theme::INK)).corner_radii(width / 2.0));
    }
}

/// Returns the curve on which a run that the tree draws from `start` to `end`
/// across leaves its parent's row, at height `parent_y`, for its own row, at
/// height `row_y`: the curve's start, its two control points, and where it
/// meets the run's row. It takes CURVE_SHARE of the run at most, and
/// CURVE_LENGTH at most.
fn lay_out_curve(
    (start, end): (Pixels, Pixels),
    (parent_y, row_y): (Pixels, Pixels),
) -> [Point<Pixels>; 4] {
    let length = px(CURVE_LENGTH.min(f32::from(end - start) * CURVE_SHARE));
    [
        point(start, parent_y),
        point(start + length / 2.0, parent_y),
        point(start + length / 2.0, row_y),
        point(start + length, row_y),
    ]
}

/// Returns the height at `x` of `path`, points from left to right: on the
/// line between the two points around `x`, or at the nearest end past them.
fn find_height_at(path: &[Point<Pixels>], x: Pixels) -> Pixels {
    let after = path.iter().position(|at| at.x >= x).unwrap_or(path.len());
    match (
        after.checked_sub(1).map(|before| path[before]),
        path.get(after).copied(),
    ) {
        (Some(from), Some(to)) if to.x > from.x => {
            from.y + (to.y - from.y) * ((x - from.x) / (to.x - from.x))
        }
        (_, Some(at)) | (Some(at), None) => at.y,
        (None, None) => px(0.0),
    }
}

/// Returns the middle of the tick of a snapshot at `position` on row `row` of
/// the tree of `look`, drawn in `bounds`, the room of its positions: on the
/// row, or on the curve where the run that holds `position` still leaves its
/// parent's row there.
fn place_tick(
    look: &TreeLook,
    (position, row): (u64, usize),
    bounds: Bounds<Pixels>,
) -> Point<Pixels> {
    let x =
        |position: u64| bounds.origin.x + bounds.size.width * (position as f32 / look.span as f32);
    let y = |row: usize| bounds.origin.y + px(TREE_PAD + (row as f32 + 0.5) * TREE_ROW_HEIGHT);
    let at = point(x(position), y(row));
    let run = look
        .runs
        .iter()
        .find(|run| run.row == row && run.start < position && position <= run.end);
    let Some((run, parent_row)) =
        run.and_then(|run| Some((run, run.parent_row.filter(|&parent| parent != run.row)?)))
    else {
        return at;
    };
    let curve = lay_out_curve((x(run.start), x(run.end)), (y(parent_row), y(run.row)));
    if at.x >= curve[3].x {
        return at;
    }
    point(
        at.x,
        find_height_at(&sample_curve(curve, CURVE_SAMPLES), at.x),
    )
}

/// Samples `count` + 1 points along the curve from `curve[0]` to `curve[3]`
/// that `curve[1]` and `curve[2]` bend, the first and the last at its ends.
fn sample_curve(curve: [Point<Pixels>; 4], count: usize) -> Vec<Point<Pixels>> {
    let [from, first, second, to] = curve;
    (0..=count)
        .map(|k| {
            let t = k as f32 / count as f32;
            let u = 1.0 - t;
            // How much each of the four points pulls the curve at t.
            let pulls = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
            point(
                from.x * pulls[0] + first.x * pulls[1] + second.x * pulls[2] + to.x * pulls[3],
                from.y * pulls[0] + first.y * pulls[1] + second.y * pulls[2] + to.y * pulls[3],
            )
        })
        .collect()
}

/// Places dots along `path`, the line through its points, about `spacing`
/// apart: the first at its start, the last at its end and the rest evenly
/// between. Returns the dots' middles.
fn place_dots(path: &[Point<Pixels>], spacing: f32) -> Vec<Point<Pixels>> {
    let Some(&start) = path.first() else {
        return Vec::new();
    };
    let steps: Vec<f32> = path
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).magnitude() as f32)
        .collect();
    let length: f32 = steps.iter().sum();
    if length <= 0.0 {
        return vec![start];
    }
    let gaps = (length / spacing).round().max(1.0) as usize;
    let mut dots = Vec::with_capacity(gaps + 1);
    // The step of the path that the next dot lies on, and the path's length
    // before that step.
    let (mut step, mut walked) = (0, 0.0);
    for gap in 0..=gaps {
        let along = length * gap as f32 / gaps as f32;
        while step + 1 < steps.len() && walked + steps[step] < along {
            walked += steps[step];
            step += 1;
        }
        let share = if steps[step] > 0.0 {
            ((along - walked) / steps[step]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (from, to) = (path[step], path[step + 1]);
        dots.push(point(
            from.x + (to.x - from.x) * share,
            from.y + (to.y - from.y) * share,
        ));
    }
    dots
}

/// Returns the positions' axis under the tree, for positions up to `span`:
/// the name of each mark, `step` apart, under its grid line. The marks move
/// with the tree's scroller `scroll`, and spread with its `zoom`.
fn render_axis(
    (step, span): (AxisStep, u64),
    (scroll, zoom): (&ScrollHandle, f32),
) -> impl IntoElement {
    let scroll = scroll.clone();
    div().relative().flex_none().h(px(AXIS_HEIGHT)).child(
        div()
            .debug_selector(|| "tree-axis".into())
            .absolute()
            .top_0()
            .bottom_0()
            .left(px(TREE_LEFT))
            // As far from the right as the tree's positions, which leave the
            // labels' room and the tree's scroll bar gutter.
            .right(px(LABEL_ROOM) + BAR_GUTTER)
            .child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, cx| {
                        paint_axis((&step, span), (&scroll, zoom), bounds, window, cx)
                    },
                )
                .absolute()
                .size_full(),
            ),
    )
}

/// Paints the names of the axis's marks, `step` apart, for positions up to
/// `span`, in `bounds`, the room of the tree's positions when they all fit:
/// each from its mark on. The positions spread `zoom` times as wide, and
/// move left as far as the tree's scroller `scroll` scrolled. Only the marks
/// that show in the room have names, and the last of them names the unit.
fn paint_axis(
    (step, span): (&AxisStep, u64),
    (scroll, zoom): (&ScrollHandle, f32),
    bounds: Bounds<Pixels>,
    window: &mut Window,
    cx: &mut App,
) {
    let width = bounds.size.width * zoom;
    let shown = find_shown_positions(span, scroll, zoom);
    let step = find_axis_step(step, span, (width, shown), window);
    let marks = list_shown_marks(step, shown);
    let style = find_axis_style(window);
    let left = bounds.origin.x + scroll.offset().x;
    for (i, &mark) in marks.iter().enumerate() {
        let name = name_axis_mark(mark, i + 1 == marks.len());
        let line = shape_axis_name(&name, &style, window);
        let x = left + width * (mark as f32 / span as f32);
        // A name that fails to paint stays blank.
        let _ = line.paint(point(x, bounds.origin.y), bounds.size.height, window, cx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// deepseek-v4.1-flash's status as the worker builds it: five sessions in
    /// the order of their tokens. Session 5 decodes request 5. Sessions 2, 3,
    /// 4 and 1 share their first 7 tokens, and all share 2. Each session has
    /// a prompt-end snapshot; session 2 also has a branch snapshot at 7 and
    /// a generation-end one at its end.
    const STATUS: &str = r#"{
        "loaded": true, "phase": "decode", "state_cache_gib": 0.33,
        "requests": [{"request": 5, "status": "decoding", "session": 5,
                      "prompt_tokens": 23, "generated_tokens": 581}],
        "sessions": [
            {"session": 5, "tokens": 604, "idle_seconds": 0, "busy": true,
             "bytes": 53687091, "prompt_end": 23, "shared_with_next": 2,
             "snapshots": [{"position": 23, "kind": "prompt_end"}]},
            {"session": 2, "tokens": 550, "idle_seconds": 23, "busy": false,
             "bytes": 53687091, "prompt_end": 518, "shared_with_next": 7,
             "snapshots": [{"position": 7, "kind": "branch"},
                           {"position": 518, "kind": "prompt_end"},
                           {"position": 550, "kind": "generation_end"}]},
            {"session": 3, "tokens": 469, "idle_seconds": 30, "busy": false,
             "bytes": 53687091, "prompt_end": 437, "shared_with_next": 7,
             "snapshots": [{"position": 437, "kind": "prompt_end"}]},
            {"session": 4, "tokens": 434, "idle_seconds": 23, "busy": false,
             "bytes": 53687091, "prompt_end": 402, "shared_with_next": 7,
             "snapshots": [{"position": 402, "kind": "prompt_end"}]},
            {"session": 1, "tokens": 673, "idle_seconds": 44, "busy": false,
             "bytes": 53687091, "prompt_end": 625, "shared_with_next": 0,
             "snapshots": [{"position": 625, "kind": "prompt_end"}]}],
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

    /// While the panel is open, it shows the chosen session, whose label is
    /// chosen; once the panel is closed, no label is chosen.
    #[test]
    fn closing_the_panel_leaves_no_label_chosen() {
        let sessions = status().sessions;
        let open = ModelsChoice {
            session: Some(1),
            ..ModelsChoice::default()
        };
        let shown = find_shown_session(&sessions, &open).map(|index| sessions[index].number);
        assert_eq!(shown, Some(1));
        let closed = ModelsChoice {
            panel_closed: true,
            ..open
        };
        assert_eq!(find_shown_session(&sessions, &closed), None);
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
        // every snapshot of every session, on the run that holds it
        assert_eq!(look.ticks.len(), 7);
        assert!(look.ticks.contains(&(23, 0, SnapshotKind::PromptEnd)));
        let kinds = |wanted| look.ticks.iter().filter(|tick| tick.2 == wanted).count();
        assert_eq!(kinds(SnapshotKind::Branch), 1);
        assert_eq!(kinds(SnapshotKind::GenerationEnd), 1);
        assert_eq!(
            describe_snapshot(SnapshotKind::Branch, 7),
            "Branch snapshot at token 7"
        );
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

    /// A snapshot on the bend where a run leaves its parent's row stands on
    /// the bend, between the two rows; one farther on stands on the run's row.
    #[test]
    fn a_snapshot_on_a_bend_stands_on_the_bend() {
        let status: ModelStatus = serde_json::from_str(
            r#"{"sessions": [
                {"session": 1, "place": "memory", "tokens": 1000, "shared_with_next": 400,
                 "idle_seconds": 5, "bytes": 1048576},
                {"session": 2, "place": "memory", "tokens": 1000, "shared_with_next": 0,
                 "idle_seconds": 9, "bytes": 1048576,
                 "snapshots": [{"position": 410, "kind": "branch"},
                               {"position": 900, "kind": "prompt_end"}]}]}"#,
        )
        .expect("the worker's form");
        let look = lay_out_tree(&status);
        // A point a position, 1,000 positions across 1,000 points.
        let bounds = Bounds::new(point(px(0.0), px(0.0)), size(px(1000.0), px(400.0)));
        let bent = look
            .runs
            .iter()
            .find(|run| run.parent_row.is_some_and(|parent| parent != run.row))
            .expect("a run that leaves its parent's row");
        let row_y = |row: usize| px(TREE_PAD + (row as f32 + 0.5) * TREE_ROW_HEIGHT);
        let (parent_y, own_y) = (row_y(bent.parent_row.unwrap()), row_y(bent.row));
        let on_bend = place_tick(&look, (410, bent.row), bounds);
        let between = (parent_y.min(own_y), parent_y.max(own_y));
        assert!(
            between.0 < on_bend.y && on_bend.y < between.1,
            "the tick at 410 stands at {:?}, off the bend between {:?}",
            on_bend.y,
            between
        );
        assert_eq!(place_tick(&look, (900, bent.row), bounds).y, own_y);
    }

    /// The height of the tests' tree: room for a few rows and the axis.
    const TREE_HEIGHT: f32 = 300.0;

    /// A view of a model's session tree, TREE_LEAST_WIDTH wide.
    struct Tree(ModelStatus, ModelsChoice);

    impl gpui::Render for Tree {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let choice_of: fn(&mut Tree) -> &mut ModelsChoice = |view| &mut view.1;
            div()
                .w(px(TREE_LEAST_WIDTH))
                .h(px(TREE_HEIGHT))
                .flex()
                .flex_col()
                .child(render_tree(
                    &self.0,
                    (None, self.1.tree_zoom),
                    choice_of,
                    cx,
                ))
        }
    }

    /// At the tree's least width, the tree draws a session on the SSD only as
    /// dots, beside a session in memory, and the axis under them: the drawing
    /// runs to its end.
    #[gpui::test]
    fn the_tree_draws_a_session_on_the_ssd_only(cx: &mut gpui::TestAppContext) {
        let status: ModelStatus = serde_json::from_str(
            r#"{"sessions": [
                {"session": 7, "place": "memory", "tokens": 20000, "shared_with_next": 8000,
                 "idle_seconds": 5, "bytes": 1073741824},
                {"session": 9, "place": "ssd", "tokens": 416183, "shared_with_next": 0,
                 "idle_seconds": 120, "bytes": 536870912}]}"#,
        )
        .expect("the worker's form");
        let (_, cx) = cx.add_window_view(|_, _| Tree(status, ModelsChoice::default()));
        cx.run_until_parked();
        let scroll = cx.update(|_, cx| keep_scroll_handle("session-tree", cx));
        assert!(scroll.bounds().size.width > px(0.0), "the tree showed");
    }

    /// A scroll with ⌘ doubles the zoom for each ZOOM_DOUBLING_SCROLL points
    /// up and halves it down, from the zoom that fits every position up to
    /// MOST_TOKEN_WIDTH points a token. The position under the pointer stays
    /// under it.
    #[test]
    fn a_scroll_with_command_zooms_around_the_pointer() {
        let (room, span) = (500.0, 250_000);
        assert_eq!(zoom_tree(1.0, ZOOM_DOUBLING_SCROLL, room, span), 2.0);
        assert_eq!(zoom_tree(4.0, -ZOOM_DOUBLING_SCROLL, room, span), 2.0);
        assert_eq!(
            zoom_tree(1.5, -10.0 * ZOOM_DOUBLING_SCROLL, room, span),
            1.0
        );
        let most = span as f32 * MOST_TOKEN_WIDTH / room;
        assert_eq!(zoom_tree(most, ZOOM_DOUBLING_SCROLL, room, span), most);
        // The share of the positions left of the pointer, at `zoom`, scrolled
        // `scrolled` points.
        let share = |pointer: f32, scrolled: f32, zoom: f32| {
            (pointer + scrolled - TREE_LEFT) / (room * zoom)
        };
        let (pointer, scrolled) = (300.0, 120.0);
        let kept = keep_pointer_position(pointer, scrolled, room, (2.0, 8.0));
        assert!((share(pointer, kept, 8.0) - share(pointer, scrolled, 2.0)).abs() < 1e-6);
        // Back to the zoom that fits, nothing is scrolled.
        assert_eq!(
            keep_pointer_position(pointer, scrolled, room, (2.0, 1.0)),
            0.0
        );
    }

    /// Sessions one under another, more than the tests' tree shows: the
    /// tree scrolls up and down.
    fn list_tall_sessions() -> ModelStatus {
        let sessions: Vec<serde_json::Value> = (0..12)
            .map(|number| {
                serde_json::json!({"session": number, "place": "memory",
                    "tokens": 1000 * (number + 1), "shared_with_next": 0,
                    "idle_seconds": number, "bytes": 1048576})
            })
            .collect();
        serde_json::from_value(serde_json::json!({ "sessions": sessions }))
            .expect("the worker's form")
    }

    /// A scroll with ⌘ over the tree zooms its positions, which then reach
    /// past the room so that the tree scrolls sideways; it does not scroll
    /// the tree up or down, as a plain scroll does.
    #[gpui::test]
    fn a_scroll_with_command_zooms_the_tree(cx: &mut gpui::TestAppContext) {
        let (view, cx) =
            cx.add_window_view(|_, _| Tree(list_tall_sessions(), ModelsChoice::default()));
        cx.run_until_parked();
        let scroll = cx.update(|_, cx| keep_scroll_handle("session-tree", cx));
        // Scrolls `delta` points up over the tree, with `modifiers`.
        let wheel = |delta: f32, modifiers: gpui::Modifiers, cx: &mut gpui::VisualTestContext| {
            cx.simulate_event(ScrollWheelEvent {
                position: scroll.bounds().center(),
                delta: gpui::ScrollDelta::Pixels(point(px(0.0), px(delta))),
                modifiers,
                touch_phase: gpui::TouchPhase::Moved,
            });
            cx.run_until_parked();
        };
        let down = -ZOOM_DOUBLING_SCROLL / 2.0;
        wheel(down, gpui::Modifiers::none(), cx);
        let scrolled = scroll.offset().y;
        assert!(scrolled < px(0.0), "a plain scroll scrolls the tree down");
        wheel(ZOOM_DOUBLING_SCROLL, gpui::Modifiers::command(), cx);
        assert_eq!(view.read_with(cx, |view, _| view.1.tree_zoom), Some(2.0));
        assert_eq!(scroll.offset().y, scrolled, "the zoom scrolled nothing up");
        assert!(
            scroll.max_offset().width > px(0.0),
            "the tree scrolls sideways"
        );
    }

    /// Zoomed and scrolled sideways, the tree's positions and the axis's
    /// marks spread and move alike, so that a mark names the grid line over
    /// it.
    #[gpui::test]
    fn the_axis_follows_the_trees_zoom_and_scroll(cx: &mut gpui::TestAppContext) {
        let zoom = 4.0;
        let choice = ModelsChoice {
            tree_zoom: Some(zoom),
            ..ModelsChoice::default()
        };
        let (view, cx) = cx.add_window_view(|_, _| Tree(list_tall_sessions(), choice));
        // The second frame lays the positions out in the room of the first.
        cx.run_until_parked();
        let scroll = cx.update(|_, cx| keep_scroll_handle("session-tree", cx));
        scroll.set_offset(point(px(-60.0), px(0.0)));
        view.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        let positions = cx
            .debug_bounds("tree-positions")
            .expect("the positions showed");
        let axis = cx.debug_bounds("tree-axis").expect("the axis showed");
        let scale = cx.update(|window, _| window.scale_factor());
        // Each rounding moves a place by half a device pixel at most, and the
        // zoom spreads the axis's rounding as many times.
        let near = px((1.0 + zoom) / (2.0 * scale));
        let left = axis.left() + scroll.offset().x;
        assert!(
            (positions.left() - left).abs() <= near,
            "{positions:?}, {left:?}"
        );
        let width = axis.size.width * zoom;
        assert!(
            (positions.size.width - width).abs() <= near,
            "{positions:?}, {width:?}"
        );
    }

    /// A session that a request runs in shows a dot at the start of its label,
    /// which stays within the tree at the tree's least width. An idle
    /// session's label shows none.
    #[gpui::test]
    fn a_busy_sessions_label_shows_a_dot(cx: &mut gpui::TestAppContext) {
        let status: ModelStatus = serde_json::from_str(
            r#"{"sessions": [
                {"session": 7, "place": "memory", "tokens": 20000, "shared_with_next": 8000,
                 "idle_seconds": 5, "bytes": 1073741824},
                {"session": 9, "place": "memory", "tokens": 416183, "shared_with_next": 0,
                 "busy": true, "bytes": 536870912}]}"#,
        )
        .expect("the worker's form");
        let (_, cx) = cx.add_window_view(|_, _| Tree(status, ModelsChoice::default()));
        cx.run_until_parked();
        assert!(
            cx.debug_bounds("session-dot-7").is_none(),
            "an idle session shows no dot"
        );
        let dot = cx
            .debug_bounds("session-dot-9")
            .expect("the busy session's dot");
        let label = cx.debug_bounds("session-label-9").expect("its label");
        let tree = cx.update(|_, cx| keep_scroll_handle("session-tree", cx).bounds());
        assert!(label.contains(&dot.center()), "the dot sits in the label");
        assert!(
            label.right() <= tree.right(),
            "the label ends at {:?}, the tree at {:?}",
            label.right(),
            tree.right()
        );
    }

    /// A session on the SSD only draws its own run dotted, and the run that it
    /// shares with a session in memory stays solid. Its label and its tooltip
    /// say that it is on the SSD.
    #[test]
    fn a_session_on_the_ssd_only_runs_dotted() {
        let status: ModelStatus = serde_json::from_str(
            r#"{"sessions": [
                {"session": 7, "place": "memory", "tokens": 20, "shared_with_next": 8,
                 "idle_seconds": 5, "bytes": 1073741824},
                {"session": 9, "place": "ssd", "tokens": 30, "shared_with_next": 0,
                 "idle_seconds": 120, "bytes": 536870912}]}"#,
        )
        .expect("the worker's form");
        let look = lay_out_tree(&status);
        let mut runs: Vec<(u64, u64, bool)> = look
            .runs
            .iter()
            .map(|run| (run.start, run.end, run.is_on_ssd_only))
            .collect();
        runs.sort_by_key(|&(start, end, _)| (start, end));
        assert_eq!(runs, [(0, 8, false), (8, 20, false), (8, 30, true)]);
        assert_eq!(
            describe_session(&status, 1),
            "session 9 · on the SSD · 0.50 GiB"
        );
        assert_eq!(
            describe_session_tip(&status, 1),
            "Session 9: on the SSD, idle 2 min, 30 tokens"
        );
        assert_eq!(describe_session(&status, 0), "session 7 · 1.00 GiB");
    }

    /// The dots of a path start at its start, end at its end and lie evenly
    /// along it, round its bends too.
    #[test]
    fn the_dots_lie_evenly_along_a_path() {
        let at = |x: f32, y: f32| point(px(x), px(y));
        let places = |dots: Vec<Point<Pixels>>| -> Vec<(f32, f32)> {
            dots.iter()
                .map(|dot| (f32::from(dot.x), f32::from(dot.y)))
                .collect()
        };
        // 20 points at about 5 apart: 4 gaps, a dot at each bend's corner.
        let bent = [at(0.0, 0.0), at(10.0, 0.0), at(10.0, 10.0)];
        assert_eq!(
            places(place_dots(&bent, 5.0)),
            [
                (0.0, 0.0),
                (5.0, 0.0),
                (10.0, 0.0),
                (10.0, 5.0),
                (10.0, 10.0)
            ]
        );
        // 20 points at about 6 apart: 3 gaps of 6⅔ rather than a short last one.
        let straight = place_dots(&[at(0.0, 0.0), at(20.0, 0.0)], 6.0);
        let xs: Vec<f32> = straight.iter().map(|dot| f32::from(dot.x)).collect();
        assert_eq!(xs.len(), 4);
        for (x, wanted) in xs.iter().zip([0.0, 20.0 / 3.0, 40.0 / 3.0, 20.0]) {
            assert!((x - wanted).abs() < 1e-4, "{xs:?}");
        }
        // A path of no length is one dot.
        assert_eq!(
            places(place_dots(&[at(3.0, 4.0), at(3.0, 4.0)], 6.0)),
            [(3.0, 4.0)]
        );
        assert!(place_dots(&[], 6.0).is_empty());
    }

    /// A run's curve starts at its parent's row, ends on its own row, and
    /// stays between the two.
    #[test]
    fn a_sampled_curve_runs_between_its_rows() {
        let at = |x: f32, y: f32| point(px(x), px(y));
        let curve = [at(0.0, 0.0), at(30.0, 0.0), at(30.0, 40.0), at(60.0, 40.0)];
        let points = sample_curve(curve, CURVE_SAMPLES);
        assert_eq!(points.len(), CURVE_SAMPLES + 1);
        assert_eq!(points.first(), Some(&curve[0]));
        assert_eq!(points.last(), Some(&curve[3]));
        assert!(
            points
                .windows(2)
                .all(|pair| pair[0].x <= pair[1].x && pair[0].y <= pair[1].y)
        );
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
        // The marks of all `span` positions across `width` points.
        let list = |span: u64, width: Pixels| {
            let step = choose_axis_step(span, width, (0, span), measure);
            list_shown_marks(step, (0, span))
        };
        assert_eq!(list(673, wide), [0, 200, 400, 600]);
        assert_eq!(list(42_000, wide), [0, 10_000, 20_000, 30_000, 40_000]);
        assert_eq!(list(3, wide), [0, 1, 2, 3]);
        // Across 150 points, a step of 10,000 of 42,000 tokens leaves 35.7
        // points: less than "10,000", 36 points, and the gap. A step of
        // 20,000 leaves 71.4.
        assert_eq!(list(42_000, px(150.0)), [0, 20_000, 40_000]);
        // With no room at all, the axis keeps its start.
        assert_eq!(list(42_000, px(0.0)), [0]);
        // Zoomed ten times, with the positions from 20,000 to 24,200
        // showing, the step is ten times smaller.
        let zoomed = choose_axis_step(42_000, px(20_000.0), (20_000, 24_200), measure);
        assert_eq!(
            list_shown_marks(zoomed, (20_000, 24_200)),
            [20_000, 21_000, 22_000, 23_000, 24_000]
        );
        assert_eq!(name_axis_mark(40_000, true), "40,000 tokens");
        assert_eq!(describe_model(&status()), "decoding");
    }
}
