//! Prefix sharing and session inspection using the same tree as the desktop app.
use super::*;
use eremite_core::view::{
    memory::format_tile_gib,
    status::{Place, Session},
    tree::build_session_tree,
};
use gpui::{PathBuilder, canvas};

/// Session fixtures, ordered by their shared token prefixes.
#[derive(Deserialize, Default)]
pub struct Sessions {
    /// Context capacity in tokens.
    pub context: u64,
    /// Recorded dimensions, simulated text.
    pub sessions: Vec<Session>,
    /// Common messages in reading order.
    #[cfg(any(test, feature = "snapshots"))]
    pub conversation: Vec<[String; 2]>,
    /// A distinct final exchange for each selectable leaf.
    #[cfg(any(test, feature = "snapshots"))]
    pub endings: Vec<[String; 2]>,
}
/// One immutable set of transcripts and state metadata.
pub fn data() -> &'static Sessions {
    /// Decode once for the whole preview.
    static SESSIONS: OnceLock<Sessions> = OnceLock::new();
    SESSIONS.get_or_init(|| {
        #[cfg(any(test, feature = "snapshots"))]
        {
            serde_json::from_str(include_str!("../assets/sessions.json")).expect("session samples")
        }
        #[cfg(not(any(test, feature = "snapshots")))]
        {
            Sessions::default()
        }
    })
}
/// Coordinates are fractions of the plot so resizing preserves the focal point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Magnification relative to fitting all rows.
    pub zoom: f32,
    /// Top-left translation as fractions of the two plot spans.
    pub offset: [f32; 2],
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            zoom: 1.,
            offset: [0.; 2],
        }
    }
}
impl Camera {
    /// The viewport can never pan past the first or last branch.
    fn pan(&mut self, delta: [f32; 2]) {
        for (p, shift) in self.offset.iter_mut().zip(delta) {
            *p = (*p + shift).clamp(1. - self.zoom, 0.);
        }
    }
    /// Keep the token and row under the cursor fixed until an edge is reached.
    fn magnify(&mut self, factor: f32, pivot: [f32; 2]) {
        let target = (self.zoom * factor).clamp(1., super::data().max_zoom);
        let change = 1. - target / self.zoom;
        self.zoom = target;
        self.pan(std::array::from_fn(|i| {
            (pivot[i] - self.offset[i]) * change
        }))
    }
}
/// Per-window tree navigation and optional session reader.
#[derive(Default)]
pub struct Canvas {
    /// The tree owns the whole page until the user selects a leaf.
    pub reader_open: bool,
    /// Target view, including pending zoom motion.
    pub camera: Camera,
    /// Toolbar zoom starts from the last displayed position.
    from: Camera,
    /// One shared spring moves scale and pan together.
    easing: eremite_gpui::motion::Spring,
    /// Actual plot on screen, after all parent animations.
    plot: std::rc::Rc<std::cell::Cell<Rect>>,
    /// Previous cursor position while panning.
    pub drag: Option<gpui::Point<gpui::Pixels>>,
    /// A drag ending over a label must not activate it.
    moved: bool,
}
impl Canvas {
    /// Direct manipulation interrupts toolbar motion at the visible position.
    fn displayed(&self) -> Camera {
        let t = self.easing.value;
        let mix = |to: f32, from: f32| to + (from - to) * t;
        Camera {
            zoom: mix(self.camera.zoom, self.from.zoom),
            offset: std::array::from_fn(|i| mix(self.camera.offset[i], self.from.offset[i])),
        }
    }
    /// Stop at the current visual position before a new gesture.
    fn interrupt(&mut self) {
        self.camera = self.displayed();
        self.easing = Default::default();
    }
    /// Finish a button zoom with the same response as the drawer.
    pub fn advance(&mut self, d: Design, dt: f32) -> bool {
        self.easing.follow_menu(0., d, dt)
    }
    /// Preserve the position of the anchor relative to the actual painted plot.
    fn zoom_at(&mut self, at: gpui::Point<gpui::Pixels>, factor: f32) {
        let [left, top, w, h] = self.plot.get();
        if w <= 0. || h <= 0. || !factor.is_finite() || factor == 1. {
            return;
        }
        self.interrupt();
        self.camera.magnify(
            factor,
            [
                ((at.x.as_f32() - left) / w).clamp(0., 1.),
                ((at.y.as_f32() - top) / h).clamp(0., 1.),
            ],
        );
    }
    /// A wheel or modified scroll zooms. A two-finger scroll pans the current view.
    fn scroll(&mut self, event: &ScrollEvent) {
        let [_, _, w, h] = self.plot.get();
        if w <= 0. || h <= 0. {
            return;
        }
        let delta = event.delta.pixel_delta(px(ui().row));
        let dy = delta.y.as_f32();
        if event.modifiers.platform
            || event.modifiers.control
            || matches!(event.delta, gpui::ScrollDelta::Lines(_))
        {
            // Four wheel detents double or halve the visible scale.
            self.zoom_at(event.position, (dy / ui().zoom_step()).exp2())
        } else {
            self.interrupt();
            self.camera.pan([delta.x.as_f32() / w, dy / h]);
        }
    }
    /// Follow the captured pointer even after it leaves the plot.
    pub fn move_to(&mut self, to: gpui::Point<gpui::Pixels>) -> bool {
        let Some(last) = self.drag else { return false };
        let [_, _, w, h] = self.plot.get();
        let distance = (to.x - last.x).as_f32().hypot((to.y - last.y).as_f32());
        if (!self.moved && distance < ui().unit) || distance == 0. || w <= 0. || h <= 0. {
            return false;
        }
        self.camera
            .pan([(to.x - last.x).as_f32() / w, (to.y - last.y).as_f32() / h]);
        self.moved = true;
        self.drag = Some(to);
        true
    }
    /// Keyboard and toolbar controls operate on the same view.
    pub fn key(&mut self, key: &str) -> bool {
        self.moved = false;
        let shown = self.displayed();
        match key {
            "+" | "=" => self.camera.magnify(2., [0.5; 2]),
            "-" => self.camera.magnify(0.5, [0.5; 2]),
            "0" => self.camera = Camera::default(),
            _ => return false,
        }
        self.from = shown;
        self.easing = eremite_gpui::motion::Spring::at(1.);
        true
    }
}
impl Widths {
    /// One text rectangle for the wrapping, drawing and pointer paths.
    pub(super) fn text_rect(&self, w: f32, h: f32) -> Rect {
        let m = ui();
        let width = w - self.split(w) - m.margin;
        let top = 2. * m.band + m.gap;
        // Balance the leftover space instead of clipping the top line at the end.
        let available = (h - top - m.action_band() - m.margin).max(0.);
        let line = m.reader_line();
        let height = (available / line).floor() * line;
        [
            m.margin,
            top + (available - height) / 2.,
            width - 2. * m.margin,
            height,
        ]
    }
}
/// Assign rows for the graphical labels while retaining shared prefix lengths.
fn canvas_tree(sessions: &[Session]) -> (Vec<eremite_core::view::tree::TreeNode>, usize) {
    let (mut nodes, _) = build_session_tree(sessions);
    // The textual diagram can share a line. Each clickable endpoint needs its own row.
    for node in &mut nodes {
        node.row = node.sessions.start;
    }
    (nodes, sessions.len())
}
/// Joining neighboring leaves after deletion preserves the shortest shared run between them.
fn remaining(original: &[Session], indices: &[usize]) -> Vec<Session> {
    indices
        .iter()
        .enumerate()
        .map(|(slot, &index)| {
            let mut s = original[index].clone();
            s.shared_with_next = indices
                .get(slot + 1)
                .and_then(|&next| {
                    original[index..next]
                        .iter()
                        .map(|s| s.shared_with_next)
                        .min()
                })
                .unwrap_or(0);
            s
        })
        .collect()
}
/// Connect a parent to a continuation on its own row or a curved fork on a new row.
fn run(from: [f32; 2], to: [f32; 2], weight: f32, ink: u32, ssd: bool) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, _, win, _| {
            let at = |x: f32, y: f32| point(bounds.left() + px(x), bounds.top() + px(y));
            let mut path = PathBuilder::stroke(px(weight));
            if ssd {
                path = path.dash_array(&[px(weight), px(weight * DASH_SPACING)])
            }
            let [x, y] = from;
            let [end, base] = to;
            path.move_to(at(x, y));
            if base != y {
                let bend = ((end - x) / 2.).min((base - y).abs() / 2.).min(ui().margin);
                path.curve_to(at(x + bend, y + bend), at(x + bend, y));
                path.line_to(at(x + bend, base - bend));
                path.curve_to(at(x + 2. * bend, base), at(x + bend, base));
            }
            path.line_to(at(end, base));
            if let Ok(path) = path.build() {
                win.paint_path(path, rgb(ink))
            }
        },
    )
    .absolute()
    .inset_0()
}
impl Desktop {
    /// Model-scoped storage status for a stable leaf, even after its neighbors disappear.
    fn on_disk(&self, model: usize, leaf: usize) -> bool {
        self.leaves(model)[leaf].place == Place::Ssd
            || self
                .unloaded
                .contains(&(self.library.entries[model].dir.clone(), leaf))
    }
    /// Project shared runs onto the token axis and end each at its selectable session.
    fn tree(
        &self,
        width: f32,
        h: f32,
        model: Option<usize>,
        leaves: &[Session],
        cx: &Context<Self>,
    ) -> Div {
        let m = ui();
        if leaves.is_empty() {
            let msg = model
                .and_then(|i| self.served(i))
                .and_then(|m| m.status.load_error.as_deref())
                .unwrap_or("No cached sessions");
            return self
                .card([0., 0., width, h])
                .child(strong(
                    [m.margin, m.margin, width - 2. * m.margin, m.control],
                    "KV cache",
                    m.heading,
                    self.colors.ink,
                ))
                .child(text(
                    [m.margin, m.band, width - 2. * m.margin, m.row],
                    msg.to_string(),
                    m.body,
                    self.colors.sub,
                ));
        }
        let indices: Vec<_> = (0..leaves.len())
            .filter(|i| {
                model.is_none_or(|id| {
                    !self
                        .deleted
                        .contains(&(self.library.entries[id].dir.clone(), *i))
                })
            })
            .collect();
        let visible;
        let sessions = if indices.len() == leaves.len() {
            leaves
        } else {
            visible = remaining(leaves, &indices);
            &visible
        };
        let stored = |index| model.is_none_or(|i| self.on_disk(i, index));
        let (nodes, rows) = canvas_tree(sessions);
        let mut card = self
            .card([0., 0., width, h])
            .children(replay::watch("tree-origin"));
        let start = m.band;
        let bottom = h - m.band;
        let height = bottom - start;
        let marker = 2. * m.control + m.small;
        let length = (width - m.margin * 2. - marker).max(1.);
        let camera = self.canvas.displayed();
        let pitch = height / rows.max(1) as f32 * camera.zoom;
        let largest = sessions.iter().map(|s| s.tokens).max().unwrap_or(1);
        let end = largest.max(1).div_ceil(1000) * 1000;
        let x = |pos: u64| {
            m.margin + length * (camera.offset[0] + pos as f32 / end as f32 * camera.zoom)
        };
        let y = |i: usize| height * camera.offset[1] + pitch * (i as f32 + 0.5);
        let mut body = widgets::group();
        let step = 2_u64.pow(camera.zoom.log2().floor() as u32);
        let ticks = 4 * step;
        for tick in 0..=ticks {
            let at = end * tick / ticks;
            let left = x(at);
            if left < m.margin - m.unit || left > width - marker {
                continue;
            }
            let label = if at > 0 && at.is_multiple_of(1000) {
                format!("{}k", at / 1000)
            } else {
                at.to_string()
            };
            body = body.child(place(left, 0., 1., height).bg(rgb(self.colors.rule_color)));
            card = card.child(text(
                [left - m.small, bottom + m.small, m.band, m.line],
                label,
                m.meta,
                self.colors.faint,
            ));
        }
        card = card.child(right(
            [width - marker - m.margin, bottom + m.small, marker, m.line],
            "tokens",
            m.caption,
            self.colors.sub,
        ));
        let fit = m.corner(width, m.row + m.small);
        let mut left = fit[0] + fit[2] + m.gap;
        for (id, (label, key, span)) in [
            ("Fit", "0", fit[2]),
            ("+", "+", m.control),
            ("−", "-", m.control),
        ]
        .into_iter()
        .enumerate()
        {
            left -= m.gap + span;
            let action = if id == 0 {
                ("canvas", model.unwrap_or_default())
            } else {
                ("magnify", id)
            };
            card = card.child(self.button(
                [left, fit[1], span, fit[3]],
                action,
                label,
                false,
                move |s, _| {
                    s.canvas.key(key);
                },
                cx,
            ));
        }
        let (wide, show_scale) = m.tree_labels(width);
        let title = if wide {
            format!("KV cache ({})", sessions.len())
        } else {
            "KV cache".to_owned()
        };
        card = card.child(strong(
            [m.margin, fit[1], left - m.margin - m.gap, m.control],
            title,
            m.heading,
            self.colors.ink,
        ));
        let percent = format!("{:.0}%", camera.zoom * 100.);
        if show_scale {
            let value_w = 2. * m.control;
            left -= value_w + m.gap;
            card = card.child(right(
                [left, fit[1], value_w - m.gap, m.control],
                percent,
                m.caption,
                self.colors.sub,
            ));
        }
        if wide {
            let selected = leaves.get(self.session).unwrap_or(&leaves[0]);
            let info = nodes
                .iter()
                .enumerate()
                .find_map(|(i, n)| {
                    let key = if n.children.is_empty() {
                        ("session", indices[n.sessions.start])
                    } else {
                        ("fork", i)
                    };
                    self.cues.hot(key).then(|| {
                        format!("{}–{} tokens, {} paths", n.start, n.end, n.sessions.len())
                    })
                })
                .unwrap_or_else(|| {
                    if self.canvas.reader_open {
                        format!("Session {} ({} tokens)", selected.number, selected.tokens)
                    } else if model.is_some() {
                        "Select a session".into()
                    } else {
                        "Select a saved state".into()
                    }
                });
            card = card.child(right(
                [m.model_label(), fit[1], left - m.model_label(), m.control],
                info,
                m.caption,
                self.colors.sub,
            ));
        }
        for (node_id, node) in nodes.iter().enumerate() {
            let origin = node.parent.map_or(node.row, |p| nodes[p].row);
            let selected = self.canvas.reader_open
                && node.sessions.clone().any(|j| indices[j] == self.session);
            let ssd = node.sessions.clone().all(|j| stored(indices[j]));
            let ink = if selected {
                self.colors.ink
            } else if node.sessions.len() > 1 {
                self.colors.sub
            } else {
                self.colors.middle
            };
            let key = if node.children.is_empty() {
                ("session", indices[node.sessions.start])
            } else {
                ("fork", node_id)
            };
            let ink = blend(ink, self.colors.ink, self.cues.values(key).0);
            let weight = if node.sessions.len() > 1 {
                m.unit
            } else {
                m.unit / 2.
            };
            body = body.child(run(
                [x(node.start), y(origin)],
                [x(node.end), y(node.row)],
                weight,
                ink,
                ssd,
            ));
            if !node.children.is_empty() {
                body = body.child(
                    dot(x(node.end), y(node.row), m.small + 2., ink)
                        .children(replay::watch("branch"))
                        .child(dot(
                            (m.small + 2.) / 2.,
                            (m.small + 2.) / 2.,
                            m.unit,
                            self.colors.surface,
                        )),
                );
            }
            if !node.children.is_empty() {
                let left = x(node.start);
                let span = x(node.end) - left;
                let center = y(node.row);
                if span > m.band && wide {
                    body = body.child(right(
                        [left, center - m.line - m.unit, span, m.line],
                        node.end.to_string(),
                        m.meta,
                        self.colors.sub,
                    ));
                }
                let run = place(left, center - m.control / 2., span, m.control).id(key);
                body = body.child(eremite_gpui::motion::feedback(
                    run,
                    key,
                    |s| &mut s.cues,
                    cx,
                ));
            }
            for &j in &node.ending {
                let s = &sessions[j];
                let center = y(j);
                if j != node.row {
                    body = body.child(run(
                        [x(node.end), y(node.row)],
                        [x(node.end), center],
                        weight,
                        ink,
                        ssd,
                    ));
                }
                let index = indices[j];
                let label_x = x(node.end) + m.gap;
                if center < 0. || center > height || x(node.end) < 0. || x(node.start) > width {
                    continue;
                }
                let item_height = pitch.min(m.band);
                let top = center - item_height / 2.;
                let key = ("session", index);
                let active = self.canvas.reader_open && index == self.session;
                for snap in s
                    .snapshots
                    .iter()
                    .filter(|snap| snap.position > node.start && snap.position < node.end)
                {
                    body = body
                        .child(place(x(snap.position), center - m.unit, 1., m.small).bg(rgb(ink)));
                }
                body = body.child(dot(
                    x(node.end),
                    center,
                    m.gap,
                    if s.busy { self.colors.on } else { ink },
                ));
                let mut label = place(label_x, top, marker, item_height);
                let amount = self.motion.selection(("leaf", index), f32::from(active));
                label = label
                    .child(self.paint.wash(
                        [0., 0., marker, item_height],
                        self.d.radius(m.control),
                        self.colors.rule_color,
                        amount.max(self.cues.values(key).0 * 0.5),
                    ))
                    .child(strong(
                        [m.small, 0., marker - m.small, item_height / 2. + m.unit],
                        format!("#{}", s.number),
                        m.body,
                        self.colors.ink,
                    ))
                    .child(text(
                        [
                            m.small,
                            item_height / 2. - m.unit,
                            marker - m.small,
                            item_height / 2. + m.unit,
                        ],
                        if model.is_none() {
                            format!("{} tok", s.tokens)
                        } else if stored(index) {
                            "On SSD".into()
                        } else {
                            format_tile_gib(s.bytes)
                        },
                        m.meta,
                        self.colors.sub,
                    ));
                body = body.child(label).child(
                    self.hit(
                        {
                            let left = x(node.start).max(m.gap);
                            place(left, top, (label_x + marker - left).max(0.), item_height)
                        },
                        key,
                        format!(
                            "{} {}",
                            if model.is_none() {
                                "Saved state"
                            } else {
                                "Session"
                            },
                            s.number
                        ),
                        move |state, _| {
                            if state.canvas.moved {
                                return;
                            }
                            state.saved.cancel();
                            state.invalidate_session();
                            state.canvas.reader_open = true;
                            state.session = index;
                            state.copied_until = None;
                            state.confirm = false
                        },
                        cx,
                    )
                    .aria_selected(active),
                );
            }
        }
        let mut plot = place(0., start, width, height)
            .id("cache-plot")
            .overflow_hidden()
            .child(body);
        {
            let bounds = self.canvas.plot.clone();
            plot = plot
                .child(
                    canvas(
                        |_, _, _| (),
                        move |b, _, _, _| {
                            bounds.set([
                                b.left().as_f32() + m.margin,
                                b.top().as_f32(),
                                length,
                                height,
                            ])
                        },
                    )
                    .absolute()
                    .inset_0(),
                )
                .cursor(gpui::CursorStyle::OpenHand)
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|s, e: &MouseDownEvent, _, _| {
                        s.canvas.interrupt();
                        s.canvas.drag = Some(e.position);
                        s.canvas.moved = false;
                    }),
                )
                .on_pinch(cx.listener(|s, e: &gpui::PinchEvent, _, cx| {
                    s.canvas.zoom_at(e.position, 1. + e.delta);
                    cx.stop_propagation();
                    cx.notify()
                }))
                .on_scroll(cx.listener(|s, e: &ScrollEvent, _, cx| {
                    s.canvas.scroll(e);
                    cx.stop_propagation();
                    cx.notify()
                }));
        }
        card.child(plot)
    }
    /// Closing the transcript leaves the camera and active branch untouched.
    pub(super) fn close_reader(&mut self) {
        self.saved.cancel();
        self.canvas.reader_open = false;
        if matches!(self.widths.dragging, Some(Resize::Reader(_))) {
            self.widths.dragging = None;
        }
        self.reader.release();
        self.copied_until = None;
        self.confirm = false;
    }
    /// Use the live session reader or the local metadata panel with the same canvas.
    pub(super) fn session_split(
        &self,
        w: f32,
        h: f32,
        model: Option<usize>,
        slot: usize,
        cx: &Context<Self>,
    ) -> Div {
        let m = ui();
        let reader = self
            .motion
            .disclosure(("session-reader", slot), self.canvas.reader_open);
        let gap = super::data().space;
        let width = w - self.widths.split(w) - gap;
        let (plot, side) = reader.trailing([0., 0., w, h], width, gap, true);
        let saved;
        let leaves = if let Some(i) = model {
            self.leaves(i)
        } else {
            saved = self.saved.sessions(slot);
            &saved
        };
        let tree = self.tree(plot[2], h, model, leaves, cx);
        let Some(session) = leaves.get(self.session).filter(|_| reader.fraction > 0.) else {
            return tree;
        };
        let panel = self.session_panel(side, w, model, session, cx);
        let boundary = plot[2];
        let mut both = widgets::group()
            .child(tree)
            .child(panel.opacity(reader.fraction));
        if reader.fraction == 1. && self.canvas.reader_open {
            let grip = place(
                boundary + (gap - m.unit) / 2.,
                (h - m.band) / 2.,
                m.unit,
                m.band,
            )
            .rounded_full()
            .bg(rgb(self.colors.rule_color));
            both = both.child(grip).child(Divider::handle(
                [boundary, 0., gap, h],
                "Resize session viewer",
                move |s, x| s.widths.dragging = Some(Resize::Reader(Divider::grab(x, boundary))),
                cx,
            ));
        }
        both
    }

    /// Storage actions vary by source. Both sources share the transcript and its controls.
    fn session_panel(
        &self,
        side: Rect,
        w: f32,
        model: Option<usize>,
        session: &Session,
        cx: &Context<Self>,
    ) -> Div {
        let m = ui();
        let [_, _, width, h] = side;
        let pad = m.margin;
        let n = self.session;
        let local = model.is_none();
        let capacity = model.map_or_else(
            || self.saved.capacity(self.model, n),
            |i| {
                self.served(i)
                    .map_or_else(|| data().context, |m| m.context_length as u64)
            },
        );
        let model = model.unwrap_or(self.model);
        let number = session.number;
        let close = m.corner(width, m.control);
        let choices = m.long_action().min(width - 2. * m.margin - m.wide_action());
        let choice_left = close[0] - m.gap - choices;
        let mut panel = self
            .card(side)
            .child(self.hit(
                widgets::close(
                    &self.paint,
                    close,
                    self.d,
                    self.cues.feel(("close-session", model)),
                ),
                ("close-session", model),
                "Close session",
                |s, _| s.close_reader(),
                cx,
            ))
            .child(strong(
                [pad, m.margin, choice_left - pad - m.gap, m.control],
                format!("Session {}", session.number),
                m.heading,
                self.colors.ink,
            ))
            .child(self.options(
                [choice_left, m.margin, choices, m.control],
                ("raw", 0),
                &["Formatted", "Raw"],
                usize::from(self.raw),
                |s, i| s.raw = i == 1,
                cx,
            ))
            .child(text(
                [pad, m.band, width - 2. * pad, m.line],
                if capacity > 0 {
                    format!("{} of {} tokens", session.tokens, capacity)
                } else {
                    format!("{} tokens", session.tokens)
                },
                m.caption,
                self.colors.sub,
            ))
            .child(right(
                [pad, m.band, width - 2. * pad, m.line],
                format_tile_gib(session.bytes),
                m.caption,
                self.colors.sub,
            ))
            .when(capacity > 0, |panel| {
                panel.child(
                    self.bar(
                        [pad, m.band + m.line + m.unit, width - 2. * pad, m.gap],
                        &[(
                            (session.tokens as f32 / capacity.max(session.tokens).max(1) as f32)
                                .min(1.),
                            self.colors.ink,
                        )],
                    )
                    .children(replay::watch("context-meter")),
                )
            });
        let rect = self.widths.text_rect(w, h);
        let panels = self.motion.panels(
            ("transcript", model),
            Axis::Horizontal,
            usize::from(self.raw),
        );
        panel = panel.child(panels.paint(rect, |index| {
            if !self.text_ready() {
                let status = self
                    .session_data
                    .error
                    .clone()
                    .unwrap_or_else(|| "Reading session…".into());
                return widgets::group().child(
                    text(
                        [0., 0., rect[2], m.row],
                        status.clone(),
                        m.body,
                        self.colors.sub,
                    )
                    .id("reader-status")
                    .role(gpui::Role::Label)
                    .aria_label(status),
                );
            }
            self.reader.view(self.colors, index, rect[2], rect[3], cx)
        }));
        let pad = m.margin;
        let bottom = h - m.control - pad;
        let remove = m.wide_action();
        let copy_width = 2. * m.control + m.gap;
        let copy_x = width - pad - copy_width - if session.busy { 0. } else { remove + m.gap };
        panel = panel.child(self.button(
            [copy_x, bottom, copy_width, m.control],
            ("copy", n),
            if self.copied_until.is_some() {
                "Copied"
            } else {
                "Copy"
            },
            false,
            |s, cx| s.copy_session(true, cx),
            cx,
        ));
        panel = panel.child(
            self.colors
                .rule(pad, h - m.action_band(), width - 2. * pad)
                .children(replay::watch("reader-divider")),
        );
        if session.busy {
            panel = panel
                .child(dot(
                    pad + m.unit,
                    bottom + m.control / 2.,
                    m.gap,
                    self.colors.on,
                ))
                .child(text(
                    [2. * pad, bottom, width - 2. * pad - m.margin, m.control],
                    "Decoding",
                    m.body,
                    self.colors.ink,
                ));
        } else {
            if local || self.on_disk(model, n) {
                let r = [
                    pad,
                    bottom,
                    (copy_x - pad - m.gap).min(m.short_action()),
                    m.control,
                ];
                panel = if local {
                    panel.child(self.button(
                        r,
                        ("storage-info", n),
                        "Details",
                        false,
                        |s, _| s.message = Some(s.storage_caption()),
                        cx,
                    ))
                } else {
                    panel.child(text(r, "On SSD", m.body, self.colors.sub))
                };
            } else {
                panel = panel.child(self.button(
                    [
                        pad,
                        bottom,
                        (copy_x - pad - m.gap).min(m.short_action()),
                        m.control,
                    ],
                    ("unload", n),
                    "Unload",
                    false,
                    move |s, cx| s.change_state(model, number, false, cx),
                    cx,
                ));
            }

            let confirm = if local {
                self.removal_pending(number)
            } else {
                self.confirm
            };
            panel = panel.child(self.button(
                [width - pad - remove, bottom, remove, m.control],
                ("delete", n),
                if confirm {
                    "Confirm delete"
                } else {
                    "Delete state"
                },
                confirm,
                move |s, cx| {
                    if local {
                        s.remove_saved(number, cx);
                        return;
                    }
                    if s.confirm {
                        s.change_state(model, number, true, cx)
                    } else {
                        s.confirm = true;
                    }
                },
                cx,
            ))
        }
        panel
    }
}

/// Branches survive deleting an intermediate session.
#[cfg(test)]
mod tests {
    use super::*;
    /// A pointer stays over the same token and row through zoom, pan and fit.
    #[test]
    fn resize_keeps_reader_text_inside_card() {
        let m = ui();
        for width in [532., 708., 1050.] {
            let mut prior = 0.;
            for step in 0..=100 {
                let sizes = Widths {
                    tree: Some(step as f32 / 100.),
                    ..Default::default()
                };
                let x = sizes.split(width);
                let rect = sizes.text_rect(width, 460.);
                assert!(x >= prior && x >= 8. * m.control);
                assert!(width - x - m.margin >= 10. * m.control);
                assert!((width - (x + m.margin + rect[0] + rect[2] + m.margin)).abs() < 0.001);
                prior = x;
            }
        }
    }
    /// At rest, neither end of the reader should expose clipped glyphs.
    #[test]
    fn geometry_reader_starts_and_ends_on_whole_lines() {
        let m = ui();
        for [w, h] in [
            super::super::data().window,
            super::super::data().compact,
            super::super::data().minimum,
        ] {
            let f = Frame::new(w, h, false);
            let room = m.model_room(f.h) - m.band;
            let [_, top, _, height] = Widths::default().text_rect(f.w, room);
            let step = m.caption + m.gap;
            let gap = room - m.action_band() - top - height;
            assert_eq!(height % step, 0.);
            assert!(gap >= m.margin && gap < m.margin + step);
        }
    }
    /// Camera transforms preserve the point under the cursor.
    #[test]
    fn camera_holds_its_focus_and_stops_at_edges() {
        let mut c = Camera::default();
        c.magnify(2., [0.25, 0.75]);
        assert_eq!(c.offset, [-0.25, -0.75]);
        c.pan([-2., 4.]);
        assert_eq!(c.offset, [-1., 0.]);
        c.magnify(0.25, [0.5, 0.5]);
        assert_eq!(c, Camera::default());
    }
    /// Distinct saved sessions can end at the same prefix or inside a continuation.
    #[test]
    fn every_terminal_session_gets_a_selectable_row() {
        let sessions = [(10, 10), (10, 10), (30, 0)]
            .into_iter()
            .enumerate()
            .map(|(i, (tokens, shared_with_next))| Session {
                number: i as u64,
                tokens,
                shared_with_next,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let (nodes, rows) = canvas_tree(&sessions);
        assert_eq!(rows, 3);
        assert_eq!(nodes.iter().map(|n| n.ending.len()).sum::<usize>(), 3);
        assert_eq!(nodes.iter().find(|n| n.end == 30).unwrap().row, 2);
    }
    /// The shared portion of newly adjacent branches is the minimum across skipped leaves.
    #[test]
    fn removing_a_leaf_preserves_the_fork() {
        let sessions = remaining(&data().sessions, &[0, 2, 4, 5]);
        assert_eq!(sessions[0].shared_with_next, 6300);
        assert_eq!(sessions[1].shared_with_next, 2900);
        assert_eq!(sessions[3].shared_with_next, 0);
        let (tree, rows) = build_session_tree(&sessions);
        assert_eq!(rows, sessions.len());
        assert_eq!(tree.iter().flat_map(|n| &n.ending).count(), rows);
        assert!(tree.iter().any(|n| n.children.len() > 1));
    }
}

/// A server-side identity survives reordering of session rows.
#[derive(Default)]
pub(super) struct Selection {
    /// Model ID and session number used for the visible request.
    key: Option<(String, u64)>,
    /// Tokens represented by the pending or displayed response.
    tokens: u64,
    /// A replaced selection drops its outstanding UI callback.
    pending: Option<gpui::Task<()>>,
    /// Fetch result for the transcript pane.
    error: Option<String>,
    /// Whether copy and text selection have real content.
    pub ready: bool,
}
impl Selection {
    /// An invalid or missing vocabulary allows choosing a different local decoder.
    pub(super) fn failed(&self) -> bool {
        self.error.is_some()
    }
    /// Do not dispatch repeated reads on redraw or on a persistent error.
    pub(super) fn started(&self) -> bool {
        self.key.is_some() || self.error.is_some() || self.ready
    }
    /// Keep a failed decode visible until the token source or state changes.
    pub(super) fn failure(&mut self, message: &str) {
        self.error = Some(message.into());
    }
}
impl Desktop {
    /// A transcript is available only after the selected source supplied it.
    pub(super) fn text_ready(&self) -> bool {
        self.session_data.ready
    }
    /// Resolve the leaf set for this panel, including outgoing panels.
    fn leaves(&self, model: usize) -> &[Session] {
        if self.live.is_some() {
            return self
                .served(model)
                .map_or(&[], |m| m.status.sessions.as_slice());
        }
        &data().sessions
    }
    /// Clear stale response handlers and prevent copying the previous transcript.
    pub(super) fn invalidate_session(&mut self) {
        self.session_data = Selection::default();
        self.reader.clear();
        self.confirm = false;
    }
    /// Match selection by ID and refetch a changed session only after the prior request.
    pub(super) fn sync_reader(&mut self, cx: &mut Context<Self>) {
        if !self.canvas.reader_open || self.page != 3 || !self.running {
            return;
        }
        let Some(l) = &self.live else {
            #[cfg(any(test, feature = "snapshots"))]
            if !self.session_data.ready {
                self.reader
                    .set_transcript(simulation::transcript(self.session));
                self.session_data.ready = true;
            }
            return;
        };
        let Some(model) = l.monitor.status.models.get(self.model) else {
            return;
        };
        let list = &model.status.sessions;
        if let Some((id, n)) = &self.session_data.key {
            let Some(index) = list.iter().position(|s| s.number == *n && model.id == *id) else {
                self.close_reader();
                self.invalidate_session();
                return;
            };
            self.session = index;
        }
        let Some(leaf) = list.get(self.session) else {
            self.close_reader();
            return;
        };
        let number = leaf.number;
        if self.session_data.pending.is_some()
            || (self.session_data.key.is_some() && self.session_data.tokens == leaf.tokens)
        {
            return;
        }
        let Some(settings) = l.settings.clone() else {
            return;
        };
        let id = model.id.clone();
        let tokens = leaf.tokens;
        let key = (id.clone(), number);
        let job = cx.background_spawn(async move {
            eremite_app::feed::ask_session_text(&settings, &id, number)
        });
        self.fetch_text(key, tokens, job, cx);
    }
    /// Deliver either source through one cancellable, selection-bound request.
    pub(super) fn fetch_text(
        &mut self,
        key: (String, u64),
        tokens: u64,
        job: gpui::Task<Result<eremite_core::view::session::SessionText, String>>,
        cx: &mut Context<Self>,
    ) {
        let number = key.1;
        self.session_data.tokens = tokens;
        self.session_data.key = Some(key.clone());
        self.session_data.pending = Some(cx.spawn(async move |weak, cx| {
            let result = job.await;
            let _ = weak.update(cx, |s, cx| {
                if s.session_data.key.as_ref() != Some(&key) {
                    return;
                }
                s.session_data.pending = None;
                s.session_data.ready = false;
                match result {
                    Ok(t) if t.session == number => {
                        s.reader.set_transcript(t);
                        s.session_data.ready = true;
                        s.session_data.error = None
                    }
                    Ok(_) => {
                        s.session_data.error = Some("Session changed. Select it again.".into())
                    }
                    Err(e) => s.session_data.error = Some(e),
                }
                cx.notify()
            });
        }));
    }
    /// Send the ID of the painted row, and wait for the server to confirm the change.
    fn change_state(&mut self, model: usize, number: u64, delete: bool, cx: &mut Context<Self>) {
        self.confirm = false;
        #[cfg(any(test, feature = "snapshots"))]
        if self.live.is_none() {
            let key = (self.library.entries[model].dir.clone(), self.session);
            if delete {
                self.deleted.insert(key);
                self.session = 0;
            } else {
                self.unloaded.insert(key);
            }
            return;
        }
        let Some(id) = self.served(model).map(|m| m.id.clone()) else {
            return;
        };
        if !self.running || self.session_data.key.as_ref() != Some(&(id.clone(), number)) {
            return;
        }
        let Some(settings) = self.live.as_ref().and_then(|l| l.settings.clone()) else {
            return;
        };
        let job = cx.background_spawn(async move {
            if delete {
                eremite_app::feed::ask_to_delete_session(&settings, &id, number)
            } else {
                eremite_app::feed::ask_to_unload_session(&settings, &id, number)
            }
        });
        cx.spawn(async move |weak, cx| {
            let result = job.await;
            let _ = weak.update(cx, |s, cx| {
                s.message = Some(match result {
                    Ok(()) if delete => "Deletion requested".into(),
                    Ok(()) => "Unload requested".into(),
                    Err(reason) => format!("State unchanged. {reason}"),
                });
                cx.notify()
            });
        })
        .detach()
    }
}
