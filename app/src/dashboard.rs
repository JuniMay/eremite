//! Tiled overview and its contextual detail pane.
use super::*;

/// Chart range labels on the historical axis.
pub fn axis(colors: Colors, x: f32, y: f32, w: f32, period: usize, seconds: Option<f64>) -> Div {
    let labels = [
        ["60s", "45s", "30s", "15s", "Now"],
        ["5m", "3m 45s", "2m 30s", "1m 15s", "Now"],
        ["1h", "45m", "30m", "15m", "Now"],
    ][period];
    let mut out = place(x, y, w, 20.);
    for (i, t) in labels.into_iter().enumerate() {
        if w < 340. && i % 2 == 1 {
            continue;
        }
        let left = (w - 52.) * i as f32 / 4.;
        let t = match seconds {
            Some(n) if i < 4 => {
                eremite_app::text::format_duration((n * (4 - i) as f64 / 4.).round() as u64)
            }
            _ => t.to_owned(),
        };
        let n = text([left, 0., 52., 20.], t, ui().meta, colors.faint);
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
                    ("Prefill", rate(recent.prefill_tokens_per_second)),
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
            THROUGHPUT => vec![
                ("Prefill", "846 tok/s"),
                ("30s average", "56.7 tok/s"),
                ("This run", "49.8 tok/s"),
            ],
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
    /// Plot decoding and prefill in one bounded chart.
    fn speed(&self, w: f32, h: f32) -> Div {
        let m = ui();
        let left = m.inset;
        let width = w - 2. * left;
        let value_y = m.group_header - m.unit;
        let top = value_y + m.control + m.gap;
        let height = h - top - m.line - m.small;
        let mut node =
            widgets::group().child(self.value(THROUGHPUT, [left, value_y, width, m.control]));
        let legend = width >= m.control * 9.;
        if legend {
            let center = value_y + m.control / 2.;
            for (i, (name, c)) in [("Decode", self.colors.ink), ("Prefill", self.colors.middle)]
                .into_iter()
                .enumerate()
            {
                let x = w - left - (2 - i) as f32 * 2. * m.row;
                node = node.child(dot(x, center, m.gap, c)).child(text(
                    [
                        x + m.small,
                        center - m.line / 2.,
                        2. * m.row - m.small,
                        m.line,
                    ],
                    name,
                    m.caption,
                    self.colors.sub,
                ));
            }
        }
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
            if legend {
                node = node.child(self.plot(
                    [left, top + height * 0.53, width, height * 0.47],
                    4,
                    self.period,
                    self.colors.middle,
                    false,
                ));
            }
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
                w - start - m.small - m.inset,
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
        if !self.running || self.request_rows(self.page == 2).is_empty() {
            return node.child(text(
                [0., 8., w, 27.],
                "No active requests",
                ui().body,
                self.colors.sub,
            ));
        }
        let full = w >= 380.;
        let x1 = if full { 62. } else { 0. };
        let x2 = w * if full { 0.52 } else { 0.56 };
        let start = ui().line;
        if start > 0. {
            if full {
                node = node.child(text(
                    [0., 0., 57., 22.],
                    "ID",
                    ui().caption,
                    self.colors.faint,
                ))
            }
            node = node
                .child(text(
                    [x1, 0., x2 - x1, 22.],
                    "Model",
                    ui().caption,
                    self.colors.faint,
                ))
                .child(text(
                    [x2, 0., 87., 22.],
                    "Stage",
                    ui().caption,
                    self.colors.faint,
                ));
            if full {
                node = node.child(right(
                    [w - 90., 0., 90., 22.],
                    "Progress",
                    ui().caption,
                    self.colors.faint,
                ))
            }
        }
        for (i, [id, model, status, progress]) in self
            .request_rows(self.page == 2)
            .iter()
            .take(rows)
            .enumerate()
        {
            let top = start + i as f32 * ui().control;
            let color = match status.as_str() {
                "Waiting" => self.colors.wait,
                "Done" => self.colors.sub,
                _ => self.colors.on,
            };
            node = node
                .child(self.colors.rule(0., top, w))
                .child(text(
                    [x1, top, x2 - x1 - 6., ui().control],
                    model.clone(),
                    ui().body,
                    self.colors.ink,
                ))
                .child(dot(x2 + 3., top + ui().control / 2., 6., color))
                .child(text(
                    [x2 + 13., top, w - x2 - 12., ui().control],
                    status.clone(),
                    ui().caption,
                    self.colors.sub,
                ));
            if full {
                node = node
                    .child(text(
                        [0., top, 57., ui().control],
                        format!("#{id}"),
                        ui().caption,
                        self.colors.sub,
                    ))
                    .child(right(
                        [w - 103., top, 103., ui().control],
                        progress.clone(),
                        ui().body,
                        self.colors.ink,
                    ))
            }
        }
        node
    }
    /// Filtered log rows with independent time, source and event columns.
    pub fn log(&self, [x, y, w, h]: Rect, query: &str) -> Div {
        let mut node = place(x, y, w, h).overflow_hidden();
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
            let long = w >= 295.;
            if count > 0 {
                node = node.child(self.colors.rule(0., top, w))
            }
            node = node.child(text(
                [0., top, 70., ui().control],
                time.clone(),
                ui().caption,
                self.colors.faint,
            ));
            if long {
                node = node.child(text(
                    [71., top, 72., ui().control],
                    src.clone(),
                    ui().caption,
                    self.colors.sub,
                ))
            }
            let left = if long { 145. } else { 70. };
            node = node.child(text(
                [left, top, w - left, ui().control],
                msg.clone(),
                ui().body,
                self.colors.ink,
            ));
            count += 1;
        }
        if count == 0 {
            node = node.child(text(
                [0., 4., w, 30.],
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
        let pad = m.inset;
        let mut node = place(x, y, w, h);
        if id == MEMORY {
            node = node.children(replay::watch("column"));
        }
        let margin = if metric { m.unit } else { 0. };
        let rect = [margin, margin, w - 2. * margin, h - 2. * margin];
        let edge = if selected { 0.7 } else { fx.hover * 0.25 };
        let alpha = if metric { edge.max(fx.pressure) } else { 1. };
        let fill = blend(
            self.colors.surface,
            self.colors.ink,
            fx.pressure * self.d.ratio(eremite_gpui::Param::Hover),
        );
        let border = blend(self.colors.rule_color, self.colors.ink, edge);
        let edges = self.frame_corners(rect, Rim::Plain, Rim::Plain);
        node = node.child(
            self.paint
                .panel(rect, edges, fill, border, 1.)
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
                    REQUESTS => self.requests(content, 4),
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
        let pad = ui().inset;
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
        let mut panel = self
            .card([x, y, w, h])
            .child(strong(
                [
                    ui().inset,
                    ui().small,
                    w - 2. * ui().inset - ui().row,
                    ui().control,
                ],
                data().tiles[id].clone(),
                ui().heading,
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
            .child(self.colors.rule(ui().inset, 61., w - 2. * ui().inset));
        if id == LOG {
            panel = panel.child(self.log([ui().inset, 80., w - 2. * ui().inset, h - 155.], ""))
        } else if id == REQUESTS {
            panel = panel.child(self.requests([ui().inset, 80., w - 2. * ui().inset, h - 155.], 6))
        } else {
            let (v, u) = self.reading(id);
            panel = panel.child(strong(
                [ui().inset, 78., w - 2. * ui().inset, 45.],
                if self.running {
                    format!("{v} {u}")
                } else {
                    "Stopped".to_owned()
                },
                ui().title,
                self.colors.ink,
            ));
            if self.running {
                if id == MEMORY || id == STATES {
                    panel = panel.child(self.bar(
                        [ui().inset, 149., w - 2. * ui().inset, 17.],
                        &self.usage().shares(self.colors),
                    ))
                } else {
                    panel = panel.child(self.plot(
                        [ui().inset, 130., w - 2. * ui().inset, 69.],
                        match id {
                            BUSY => 1,
                            DISK => 2,
                            DRAFT => 3,
                            _ => 0,
                        },
                        0,
                        self.colors.ink,
                        true,
                    ));
                }
                let details = self.breakdown(id);
                let start = m.band * 4. + m.small;
                let pitch = m
                    .row
                    .min((h - start - m.band - m.small) / details.len().max(1) as f32);
                for (i, (key, value)) in details.into_iter().enumerate() {
                    panel = panel.child(self.colors.pair(
                        ui().inset,
                        start + i as f32 * pitch,
                        w - 2. * ui().inset,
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
            [
                m.small,
                h - m.control - m.small,
                w - 2. * m.small,
                ui().control,
            ],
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

/// The ring stays in card coordinates as the drawer or window moves.
struct RingLayout {
    /// Left edge.
    x: f32,
    /// Vertical center of both numeric lines.
    center: f32,
    /// Diameter including its antialiased boundary.
    side: f32,
    /// Legend reflow from a column to a row.
    stack: f32,
    /// A shorter card uses a tighter legend baseline.
    label_h: f32,
}
/// Reserve four line heights for the circle and a label and value column.
fn stacked(width: f32) -> bool {
    let m = ui();
    width < 2. * m.inset + 4. * m.line + 3.5 * m.row
}
/// Interpolate using shared motion. Width only constrains the available space.
fn ring_layout(w: f32, h: f32, travel: f32) -> RingLayout {
    let m = ui();
    let remaining = h - m.group_header - m.small;

    // First make room below. Only then can the ring use the legend column.
    let smooth = |t: f32| {
        let u = t.clamp(0., 1.);
        u * u * (3. - 2. * u)
    };
    let rise = smooth(2. * travel);
    let slide = smooth(2. * travel - 1.);
    let stack = smooth((travel - 0.4) / 0.2);
    let label_h = ((remaining - 3. * m.line - m.gap) / 2.).clamp(m.caption + m.unit, m.line);
    let tall = remaining - 2. * label_h - m.gap;
    let broad = (w - 2. * m.inset - 3.5 * m.row)
        .max(3. * m.line)
        .min(w * 0.44)
        .min(remaining);
    let turn = tall.min(3. * m.control);
    let side = broad + (turn - broad) * rise + (tall - turn) * slide;
    let x = m.inset + ((w - side) / 2. - m.inset) * slide;
    let center = m.group_header + side / 2. + (remaining - broad) * (1. - rise) / 2.;
    RingLayout {
        x,
        center,
        side,
        stack,
        label_h,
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
