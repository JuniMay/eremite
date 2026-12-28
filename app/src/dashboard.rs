//! Tiled overview and its contextual detail pane.
use super::*;

/// Chart range labels on the historical axis.
pub fn axis(colors: Colors, x: f32, y: f32, w: f32, period: usize, seconds: Option<f64>) -> Div {
    let labels = [
        ["60s", "45s", "30s", "15s", "Now"],
        ["5m", "3m 45s", "2m 30s", "1m 15s", "Now"],
        ["1h", "45m", "30m", "15m", "Now"],
    ][period];
    let m = ui();
    let span = m.part_row;
    let mut out = place(x, y, w, m.line);
    for (i, t) in labels.into_iter().enumerate() {
        if w < labels.len() as f32 * (span + m.margin) && i % 2 == 1 {
            continue;
        }
        let left = (w - span) * i as f32 / (labels.len() - 1) as f32;
        let t = match seconds {
            Some(n) if i < 4 => {
                monitor::interval_label((n * (4 - i) as f64 / 4. * 10.).round() / 10.)
            }
            _ => t.to_owned(),
        };
        let n = text([left, 0., span, m.line], t, ui().meta, colors.faint);
        out = out.child(match i {
            0 => n,
            4 => n.justify_end(),
            _ => n.justify_center(),
        });
    }
    out
}
impl Desktop {
    /// One current reading shared by the overview and its detail pane.
    fn reading(&self, id: usize) -> (String, &'static str) {
        if let Some(l) = &self.live
            && !matches!(id, MEMORY | STATES)
        {
            let now = l
                .monitor
                .history
                .as_ref()
                .map(|h| h.rates(h.windows.now, None));
            let (idx, unit) = match id {
                BUSY => (1, "%"),
                DISK => (2, "GB/s"),
                DRAFT => (3, "%"),
                _ => (0, "tok/s"),
            };
            return (
                monitor::value(now.and_then(|rates| monitor::metrics(rates)[idx])),
                unit,
            );
        }
        match id {
            MEMORY => (format!("{:.1}", self.usage().used()), "GiB"),
            STATES => (format!("{:.1}", self.usage().parts[3]), "GiB"),
            BUSY => ("76".into(), "%"),
            DISK => ("2.42".into(), "GB/s"),
            DRAFT => ("68.2".into(), "%"),
            _ => ("58.4".into(), "tok/s"),
        }
    }
    /// Show additional context rather than repeating the current reading.
    fn breakdown(&self, id: usize) -> Vec<(&'static str, String)> {
        if id != MEMORY
            && let Some(l) = &self.live
        {
            let m = &l.monitor;
            let Some(h) = &m.history else { return vec![] };
            let recent = h.rates(h.windows.recent, None);
            let lifetime: Vec<_> = m.status.models.iter().map(|s| s.status.clone()).collect();
            let run = eremite_core::view::samples::Measurements::for_models(&lifetime).rates();
            let rate = |v: Option<f64>| format!("{} tok/s", monitor::value(v));
            let pc = |v: Option<f64>| format!("{}%", monitor::value(v.map(|n| n * 100.)));
            return match id {
                STATES => vec![
                    (
                        "Sessions",
                        lifetime
                            .iter()
                            .map(|m| m.sessions.len())
                            .sum::<usize>()
                            .to_string(),
                    ),
                    (
                        "Snapshots",
                        lifetime
                            .iter()
                            .flat_map(|m| &m.sessions)
                            .map(|s| s.snapshots.len())
                            .sum::<usize>()
                            .to_string(),
                    ),
                ],
                THROUGHPUT => vec![
                    ("Recent", rate(recent.decode_tokens_per_second)),
                    ("This run", rate(run.decode_tokens_per_second)),
                ],
                BUSY => vec![
                    ("Recent", pc(recent.target_gpu_fraction)),
                    ("This run", pc(run.target_gpu_fraction)),
                ],
                DISK => vec![
                    (
                        "Read wait",
                        format!("{} ms/tok", monitor::value(recent.read_wait_ms_per_token)),
                    ),
                    ("Expert hits", pc(recent.expert_hit_fraction)),
                    ("Expert ready", pc(recent.expert_ready_fraction)),
                ],
                DRAFT => {
                    let (passes, offered, accepted) = h
                        .measurements(h.windows.recent, None)
                        .speculation
                        .draft_counts();
                    vec![
                        ("Accepted", accepted.to_string()),
                        ("Proposed", offered.to_string()),
                        ("Passes", passes.to_string()),
                        ("Lookup", pc(recent.lookup_acceptance)),
                    ]
                }
                _ => vec![],
            };
        }
        let rows = match id {
            MEMORY => {
                let u = self.usage();
                return [
                    "Model weights",
                    "Experts",
                    "Workspace",
                    "States",
                    "Server",
                    "System",
                    "Free",
                ]
                .into_iter()
                .zip(u.parts.into_iter().chain([u.server, u.system, u.free()]))
                .map(|(name, n)| (name, format!("{n:.1} GiB")))
                .collect();
            }
            STATES => {
                let sessions = &states::data().sessions;
                return vec![
                    ("Sessions", sessions.len().to_string()),
                    (
                        "Snapshots",
                        sessions
                            .iter()
                            .map(|s| s.snapshots.len())
                            .sum::<usize>()
                            .to_string(),
                    ),
                ];
            }
            THROUGHPUT => vec![("30s average", "56.7 tok/s"), ("This run", "49.8 tok/s")],
            BUSY => vec![("Recent", "71%"), ("This run", "66%")],
            DISK => vec![("Read wait", "4.2 ms/tok"), ("Expert hits", "89.5%")],
            DRAFT => vec![
                ("Accepted", "682"),
                ("Proposed", "1,000"),
                ("Kept per pass", "2.73"),
                ("Lookup", "42%"),
            ],
            _ => vec![],
        };
        rows.into_iter()
            .map(|(label, value)| (label, value.into()))
            .collect()
    }
    /// Show just the current value in the strip. The full trace lives in the detail pane.
    fn value(&self, id: usize, rect: Rect) -> Div {
        let m = ui();
        let (number, unit) = self.reading(id);
        let [x, y, w, h] = rect;
        place(x, y, w, h)
            .flex()
            .items_center()
            .gap(px(m.gap))
            .child(
                div()
                    .text_size(px(m.number))
                    .line_height(px(h))
                    .font_weight(FontWeight::SEMIBOLD)
                    .children(replay::watch("dashboard-number"))
                    .child(if self.running { number } else { "—".into() }),
            )
            .when(self.running, |d| {
                d.child(
                    div()
                        .pt(px(m.gap))
                        .text_color(rgb(self.colors.sub))
                        .text_size(px(m.caption))
                        .child(unit),
                )
            })
    }
    /// Plot generated tokens per second on a single scale.
    fn speed(&self, w: f32, h: f32) -> Div {
        let m = ui();
        let left = m.margin;
        let width = w - 2. * left;
        let value_y = m.group_header - m.unit;
        let top = value_y + m.control + m.gap;
        let height = h - top - m.line - m.small;
        let mut node =
            widgets::group().child(self.value(THROUGHPUT, [left, value_y, width, m.control]));
        node = node.child(right(
            [left, value_y, width, m.control],
            "Decode",
            m.caption,
            self.colors.sub,
        ));
        for f in [0., 0.5, 1.] {
            node = node.child(self.colors.rule(left, top + height * f, width));
        }
        if self.running {
            node = node.child(self.plot(
                [left, top, width, height],
                0,
                self.period,
                self.colors.ink,
                true,
            ));
        }
        node.child(axis(
            self.colors,
            left,
            h - m.line - m.unit,
            width,
            self.period,
            self.history_seconds(self.period),
        ))
    }
    /// Fit the allocation ring to the plot height, leaving a column for the legend.
    fn memory_tile(&self, w: f32, h: f32, travel: f32) -> Div {
        let m = ui();
        let RingLayout {
            x,
            center,
            side,
            stack,
            label_h,
        } = ring_layout(w, h, travel);
        let usage = self.usage();
        let shares = usage.shares(self.colors);
        let mut node = widgets::group()
            .child(ring(x, center - side / 2., side, shares).children(replay::watch("circle")))
            .child(
                strong(
                    [x, center - m.line, side, m.line],
                    if self.running {
                        format!("{:.1}", usage.used())
                    } else {
                        "—".into()
                    },
                    m.title,
                    self.colors.ink,
                )
                .justify_center(),
            )
            .child(
                text(
                    [x, center, side, m.line],
                    format!("of {:.0} GiB", usage.capacity),
                    m.meta,
                    self.colors.sub,
                )
                .justify_center(),
            );
        let start = x + side + data().space;
        let count = usage.legend().len() as f32;
        let column = (w - 2. * m.small) / count;
        let pitch = m.control.min((h - m.group_header - m.small) / count);
        let y = h - 2. * label_h - m.small;
        // Crossfade only the legend as it turns a corner. Keep its two
        // arrangements outside the moving circle and inside the card.
        let mut below = widgets::group();
        let mut beside = widgets::group();
        for (i, ((label, amount), (_, ink))) in usage
            .legend()
            .into_iter()
            .zip(usage.shares(self.colors))
            .enumerate()
        {
            let value = if self.running {
                format!("{amount:.1}")
            } else {
                "—".into()
            };
            let left = m.small + i as f32 * column;
            below = below
                .child(
                    text([left, y, column, label_h], label, m.meta, self.colors.sub)
                        .justify_center(),
                )
                .child(
                    strong(
                        [left, y + label_h, column, label_h],
                        value.clone(),
                        m.body,
                        self.colors.ink,
                    )
                    .justify_center(),
                );
            let cy = center + (i as f32 - (count - 1.) / 2.) * pitch;
            let row = [
                start + m.small,
                cy - m.line / 2.,
                w - start - m.small - m.margin,
                m.line,
            ];
            beside = beside
                .child(dot(start, cy, m.gap, ink))
                .child(text(row, label, m.caption, self.colors.sub))
                .child(right(row, value, m.body, self.colors.ink).font_weight(FontWeight::MEDIUM));
        }
        node = node
            .child(beside.opacity(1. - stack))
            .child(below.opacity(stack));
        node
    }
    /// Request table reused by the full History view.
    pub fn requests(&self, [x, y, w, h]: Rect, rows: usize) -> Div {
        let mut node = place(x, y, w, h).overflow_hidden();
        let m = ui();
        if !self.running || self.request_rows(self.page == 2).is_empty() {
            return node.child(text(
                [0., 0., w, m.control],
                "No active requests",
                m.body,
                self.colors.sub,
            ));
        }
        let RequestColumns {
            model: x1,
            stage: x2,
            progress: right_space,
        } = m.request_columns(w);
        let full = right_space > 0.;
        let start = m.line;
        if full {
            node = node
                .child(text(
                    [0., 0., x1 - m.gap, start],
                    "ID",
                    m.caption,
                    self.colors.faint,
                ))
                .child(right(
                    [w - right_space, 0., right_space, start],
                    "Progress",
                    m.caption,
                    self.colors.faint,
                ))
        }
        node = node
            .child(text(
                [x1, 0., x2 - x1, start],
                "Model",
                m.caption,
                self.colors.faint,
            ))
            .child(text(
                [x2, 0., w - x2 - right_space, start],
                "Stage",
                m.caption,
                self.colors.faint,
            ));
        for (i, request) in self
            .request_rows(self.page == 2)
            .iter()
            .take(rows)
            .enumerate()
        {
            let top = start + i as f32 * m.row;
            node = node.child(place(0., top, w, m.row).children(replay::watch("request-line")));
            let stage = &request.stage;
            let color = match stage.as_str() {
                "Waiting" => self.colors.wait,
                "Done" => self.colors.sub,
                _ => self.colors.on,
            };
            let label_x = x2 + m.margin;
            let label_w = w - label_x - right_space;
            node = node.child(self.colors.rule(0., top, w)).child(text(
                [x1, top, x2 - x1 - m.gap, m.row],
                request.model.clone(),
                m.body,
                self.colors.ink,
            ));
            if let Some(portion) = request.prefill {
                let bar_w = (if full { label_w } else { w - x2 }).max(0.);
                let [label, bar] = m.prefill(x2, top, bar_w);
                node = node
                    .child(readings(
                        label,
                        [
                            caption("Prefill", self.colors.sub),
                            caption(format!("{:.0}%", portion * 100.), self.colors.ink),
                        ],
                    ))
                    .child(self.bar(bar, &[(portion, color)]));
            } else {
                node = node
                    .child(dot(x2 + m.gap / 2., top + m.row / 2., m.gap, color))
                    .child(text(
                        [label_x, top, label_w, m.row],
                        stage.clone(),
                        m.caption,
                        self.colors.sub,
                    ));
            }
            if full {
                node = node
                    .child(note(
                        [0., top, x1 - m.gap, m.row],
                        format!("#{}", request.id),
                        self.colors.sub,
                    ))
                    .child(
                        note(
                            [w - right_space, top, right_space, m.row],
                            request.detail.clone(),
                            self.colors.ink,
                        )
                        .justify_end(),
                    )
            }
        }
        node
    }
    /// Filtered log rows with independent time, source and event columns.
    pub fn log(&self, [x, y, w, h]: Rect, query: &str) -> Div {
        let mut node = place(x, y, w, h).overflow_hidden();
        let m = ui();
        let clock = self.typography.digit * "00:00:00".len() as f32 + m.margin;
        let source = m.log_source(w, clock);
        let left = clock + source;
        let lower = query.to_lowercase();
        let mut count = 0;
        for [time, src, msg] in self.log_rows() {
            if ![time, src, msg]
                .iter()
                .any(|s| s.to_lowercase().contains(&lower))
            {
                continue;
            }
            let top = count as f32 * ui().control;
            if top + ui().control > h {
                break;
            }
            if count > 0 {
                node = node.child(self.colors.rule(0., top, w))
            }
            node = node.child(note(
                [0., top, clock - m.small, m.control],
                time.clone(),
                self.colors.faint,
            ));
            if source > 0. {
                node = node.child(note(
                    [clock, top, source - m.small, m.control],
                    src.clone(),
                    self.colors.sub,
                ))
            }
            node = node.child(note(
                [left, top, w - left, m.control],
                msg.clone(),
                self.colors.ink,
            ));
            count += 1;
        }
        if count == 0 {
            node = node.child(text(
                [0., 0., w, m.control],
                "No matches. Clear the filter.",
                ui().body,
                self.colors.sub,
            ))
        }
        node
    }
    /// A tile never changes its hit box on hover.
    fn tile(&self, id: usize, r: Rect, reflow: f32, cx: &Context<Self>) -> Div {
        let [x, y, w, h] = r;
        let key = ("tile", id);
        let title = &data().tiles[id];
        let fx = self.cues.feel(key);
        let selected = self.detail == Some(id);
        let m = ui();
        let metric = (BUSY..=STATES).contains(&id);
        let pad = m.margin;
        let mut node = place(x, y, w, h);
        if id == MEMORY {
            node = node.children(replay::watch("column"));
        }
        let margin = if metric { m.unit } else { 0. };
        let rect = [margin, margin, w - 2. * margin, h - 2. * margin];
        let edge = if selected {
            SELECTED_EDGE
        } else {
            fx.hover * HOVER_EDGE
        };
        let alpha = if metric { edge.max(fx.pressure) } else { 1. };
        let edges = m.card_corners(self.d);
        node = node.child(
            self.paint
                .card(
                    rect,
                    edges,
                    eremite_gpui::motion::Feel {
                        hover: edge,
                        pressure: fx.pressure,
                    },
                )
                .opacity(alpha),
        );
        let content = [
            pad,
            m.group_header,
            w - 2. * pad,
            h - m.group_header - m.small,
        ];
        if metric {
            let top = (h - m.line - m.control) / 2.;
            node = node
                .child(text(
                    [pad, top, w - 2. * pad, m.line],
                    title.clone(),
                    m.caption,
                    self.colors.sub,
                ))
                .child(self.value(id, [pad, top + m.line, w - 2. * pad, m.control]));
        } else {
            node = node
                .child(strong(
                    [pad, m.small, w - 2. * pad, m.line],
                    title.clone(),
                    m.label,
                    self.colors.ink,
                ))
                .child(match id {
                    THROUGHPUT => self.speed(w, h),
                    MEMORY => self.memory_tile(w, h, reflow),
                    REQUESTS => self.requests(
                        content,
                        ((content[3] - m.line) / m.row).floor().max(0.) as usize,
                    ),
                    LOG => self.log(content, ""),
                    _ => unreachable!(),
                })
                .child(
                    place(
                        w - pad - m.symbol,
                        (m.group_header - m.symbol) / 2.,
                        m.symbol,
                        m.symbol,
                    )
                    .opacity(fx.hover)
                    .child(icon(
                        "Arrow",
                        m.symbol / 2.,
                        m.symbol / 2.,
                        m.symbol,
                        self.colors.sub,
                    )),
                );
        }
        widgets::group().child(self.hit(
            node,
            key,
            title.clone(),
            move |s, _| {
                s.detail = if s.detail == Some(id) { None } else { Some(id) };
                s.scroll = Wheel::default();
            },
            cx,
        ))
    }
    /// The overview always displays the configured tiles in order.
    pub fn overview(&self, f: Frame, cx: &Context<Self>) -> (Div, f32) {
        let board = Dashboard::new(f.w, f.h);
        // Target the final arrangement as soon as the drawer is toggled.
        // A stationary window must not freeze the labels partway through a fade.
        let target = f.with_detail(self.detail.is_some());
        let width = Dashboard::new(target.w, target.h).cells[MEMORY][2];
        let reflow = self
            .motion
            .disclosure("ring-layout", stacked(width))
            .fraction;
        let pad = ui().margin;
        let mut root = widgets::group().child(self.card(board.summary));
        for (id, r) in board.cells.into_iter().enumerate() {
            let [x, y, w, h] = r;
            if (BUSY..=STATES).contains(&id) {
                if x > 0. {
                    root = root
                        .child(place(x, y + pad, 1., h - 2. * pad).bg(rgb(self.colors.rule_color)));
                }
                if y > board.summary[1] {
                    root = root.child(self.colors.rule(x + pad, y, w - 2. * pad));
                }
            }
            root = root.child(self.tile(id, r, reflow, cx));
        }
        (root, board.height)
    }
    /// Navigate from a metric to its corresponding full view.
    fn open_section(&mut self, id: usize) {
        self.go(match id {
            MEMORY => 1,
            STATES => 3,
            _ => 2,
        });
        self.history = match id {
            BUSY => 1,
            DISK => 2,
            DRAFT => 3,
            _ => 0,
        };
        self.logs = id == LOG;
        if id == STATES {
            self.model = self
                .active
                .iter()
                .position(|&i| self.library.entries[i].kind == "Chat")
                .unwrap_or(0);
            self.experts = false;
        }
        if id == REQUESTS {
            self.scroll.seek(ui().chart_height)
        }
    }
    /// Context stays beside the tiles when there is enough space.
    pub fn inspector(&self, f: Frame, id: usize, reveal: f32, cx: &Context<Self>) -> Div {
        let [x, y, w, h] = f.drawer;
        let m = ui();
        let [edge, _, inner, room] = m.inside([0., 0., w, h]);
        let divider = m.part_row;
        let body_top = divider + edge;
        let body = [edge, body_top, inner, room - divider - m.band];
        let mut panel = self
            .card([x, y, w, h])
            .child(strong(
                [edge, edge, inner - m.row, m.control],
                data().tiles[id].clone(),
                m.heading,
                self.colors.ink,
            ))
            .child(self.hit(
                widgets::close(
                    &self.paint,
                    m.corner(w, m.control),
                    self.d,
                    self.cues.feel(("dismiss", 0usize)),
                ),
                ("dismiss", 0),
                "Close detail",
                |s, _| s.detail = None,
                cx,
            ))
            .child(self.colors.rule(edge, divider, inner));
        if id == LOG {
            panel = panel.child(self.log(body, ""))
        } else if id == REQUESTS {
            let rows = ((body[3] - m.line) / m.row).floor().max(0.) as usize;
            panel = panel.child(self.requests(body, rows))
        } else {
            let (value, unit) = self.reading(id);
            panel = panel.child(strong(
                [edge, body_top, inner, m.row],
                if self.running {
                    format!("{value} {unit}")
                } else {
                    "Stopped".to_owned()
                },
                m.title,
                self.colors.ink,
            ));
            if self.running {
                let pos = body_top + m.row + m.small;
                let used = if matches!(id, MEMORY | STATES) {
                    panel = panel.child(self.bar(
                        [edge, pos, inner, m.content],
                        &self.usage().shares(self.colors),
                    ));
                    m.content
                } else {
                    let metric = match id {
                        BUSY => 1,
                        DISK => 2,
                        DRAFT => 3,
                        _ => 0,
                    };
                    panel = panel.child(self.plot(
                        [edge, pos, inner, 2. * m.row],
                        metric,
                        0,
                        self.colors.ink,
                        true,
                    ));
                    2. * m.row
                };
                let start = pos + used + edge;
                let details = self.breakdown(id);
                let pitch = m
                    .row
                    .min((h - start - m.band - edge) / details.len().max(1) as f32);
                for (i, (key, value)) in details.into_iter().enumerate() {
                    panel = panel.child(self.pair(
                        [edge, start + i as f32 * pitch, inner, pitch],
                        key,
                        value,
                    ));
                }
            }
        }
        let label = match id {
            MEMORY => "Open Memory",
            STATES => "Open model states",
            REQUESTS => "Request history",
            LOG => "Search full log",
            _ => "Open History",
        };
        panel = panel.child(self.button(
            m.buttons(w, h - m.band, 1, 0),
            ("jump", id),
            label,
            true,
            move |s, _| s.open_section(id),
            cx,
        ));
        widgets::group().child(
            panel
                .id("inspector")
                .occlude()
                .opacity(reveal.clamp(0., 1.)),
        )
    }
}

/// Each point of drawer travel must give a continuous reading, in either direction.
#[test]
fn ring_travels_with_its_card() {
    for height in [ui().control * 5., ui().control * 7.] {
        for width in 208..350 {
            let at = |width: f32| ring_layout(width, height, ((310. - width) / 102.).clamp(0., 1.));
            let RingLayout {
                x,
                center: y,
                side: d,
                ..
            } = at(width as f32);
            let RingLayout {
                x: u,
                center: v,
                side: e,
                ..
            } = at(width as f32 + 1.);
            assert!(
                (x - u).abs().max((y - v).abs()).max((d - e).abs()) < 3.,
                "{width}: {x},{y},{d} -> {u},{v},{e}"
            );
        }
    }
}

/// A resting window must never show a second, ghosted legend.
#[test]
fn one_legend_in_each_resting_layout() {
    for width in 208..350 {
        let ring = ring_layout(
            width as f32,
            ui().control * 7.,
            f32::from(stacked(width as f32)),
        );
        assert!(
            ring.stack == 0. || ring.stack == 1.,
            "{width}: {}",
            ring.stack
        );
    }
}

/// The memory ring always fits the padded content, even on tall windows in mid-transition.
#[test]
fn ring_never_touches_the_card() {
    let m = ui();
    for width in [208., 230., 320., 440.] {
        for height in [m.control * 5., 314., 550., 1100.] {
            for step in 0..=100 {
                let r = ring_layout(width, height, step as f32 / 100.);
                let right = width - r.x - r.side;
                assert!(
                    r.x >= m.margin - 0.001 && right >= m.margin - 0.001,
                    "{width}x{height} at {step}%: left {}, right {right}",
                    r.x
                );
                assert!(r.center - r.side / 2. >= m.group_header - 0.001);
                assert!(r.center + r.side / 2. <= height - m.small + 0.001);
            }
        }
    }
}
