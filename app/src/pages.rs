//! History, model views and the on-disk checkpoint inventory.
use super::*;
use library::Model;

/// A demonstration of the download controls, independent of file presence.
#[derive(Default)]
pub struct Transfer {
    /// Progress, ETA or failure reported by the worker.
    pub(super) note: Option<String>,
    /// Simulated progress in unit fractions.
    pub(super) fraction: f32,
    /// Whether to advance at the next frame.
    pub(super) active: bool,
}
impl Transfer {
    /// The replay timer advances only in isolated UI checks.
    pub fn advance(&mut self, dt: f32) -> bool {
        if self.active {
            self.fraction = (self.fraction + dt.min(0.1) / 8.).min(1.);
            self.active = self.fraction < 1.;
        }
        self.active
    }
}
/// Size measured from directory entries.
fn amount(bytes: u64) -> String {
    if bytes == 0 {
        "—".into()
    } else {
        format!("{:.1} GiB", bytes as f64 / 1073741824.)
    }
}
/// The filter tests independent facts instead of inventing a single status.
fn matches(m: &Model, filter: usize, query: &str) -> bool {
    let q = query.to_lowercase();
    let name = m.name.to_lowercase().contains(&q) || m.dir.to_lowercase().contains(&q);
    name && match filter {
        1 => m.supported,
        2 => m.downloadable(),
        3 => m.state == Presence::Present,
        4 => matches!(m.state, Presence::Absent | Presence::Partial),
        _ => true,
    }
}
impl Desktop {
    /// Reconcile by relative directory rather than row number.
    pub(super) fn use_library(&mut self, library: Library) {
        if let Some(error) = &library.error {
            self.message = Some(error.clone());
            return;
        }
        let switched = library.root != self.library.root;
        let current = self
            .configured
            .map(|i| self.library.entries[i].dir.as_str());
        let selected = self.selected.map(|i| &self.library.entries[i].dir);
        let lookup = |path: &String| library.entries.iter().position(|m| &m.dir == path);
        self.selected = if switched {
            None
        } else {
            selected.and_then(lookup)
        };
        self.configured = library.selection(current);
        self.active = self
            .active
            .iter()
            .filter_map(|&i| lookup(&self.library.entries[i].dir))
            .filter(|&i| library.entries[i].ready())
            .collect();
        self.model = 0;
        self.experts = false;
        self.session = 0;
        self.library = library;
        if self.live.is_some() {
            self.sync_active();
            self.load_forms();
        }
        if switched {
            self.transfers.clear();
            self.unloaded.clear();
            self.deleted.clear();
        }
        self.scroll = Wheel::default();
        self.message = Some("Model folder rescanned".into());
    }
    /// A status row makes the difference between available files and serving explicit.
    fn library_item(
        &self,
        i: usize,
        y: f32,
        w: f32,
        expansion: eremite_gpui::Disclosure,
        cx: &Context<Self>,
    ) -> Div {
        let m = &self.library.entries[i];
        let key = ("inventory", i);
        let selected = Some(i) == self.selected;
        let u = ui();
        let pad = u.inset;
        let mut row = place(0., y, w, u.inventory_row)
            .child(self.colors.rule(pad, 0., w - 2. * pad))
            .child(
                self.paint
                    .wash(
                        u.row_face(w, 0.),
                        self.d.radius(u.inventory_row - 2. * u.small),
                        self.colors.side,
                        1.,
                    )
                    .opacity(self.cues.values(key).0 * (1. - expansion.fraction))
                    .children(replay::watch("entry-hover")),
            );
        if i == 1 {
            row = row.children(replay::watch("second"));
        }
        let [left, a, b, c] = u.columns(w);
        row = row
            .child(strong(
                [left, u.unit, a - left - u.gap, u.line],
                m.short().to_owned(),
                ui().body,
                self.colors.ink,
            ))
            .child(text(
                [
                    left,
                    u.inventory_row / 2. - u.unit,
                    a - left - u.gap,
                    u.line,
                ],
                m.kind.clone(),
                ui().caption,
                self.colors.sub,
            ))
            .child(text(
                [a, 0., b - a - u.unit, u.inventory_row],
                if m.supported {
                    "Recognized"
                } else {
                    "Unsupported"
                },
                ui().body,
                if m.supported {
                    self.colors.ink
                } else {
                    self.colors.sub
                },
            ))
            .child(text(
                [b, 0., c - b - u.unit, u.inventory_row],
                if m.downloadable() {
                    "Catalog"
                } else {
                    "Local only"
                },
                ui().body,
                self.colors.sub,
            ))
            .child(text(
                [
                    c,
                    0.,
                    u.disclosure_x(w) - u.symbol / 2. - u.small - c,
                    u.inventory_row,
                ],
                m.state.label(),
                ui().body,
                match m.state {
                    Presence::Present => self.colors.on,
                    Presence::Partial => self.colors.wait,
                    _ => self.colors.sub,
                },
            ))
            .child(widgets::arrow_icon(
                u.disclosure_x(w),
                u.inventory_row / 2.,
                u.label,
                expansion.angle(),
                self.colors.sub,
            ));
        widgets::group().child(self.hit(
            row,
            key,
            m.name.clone(),
            move |s, _| {
                s.selected = if selected { None } else { Some(i) };
            },
            cx,
        ))
    }
    /// Expand required parts in place so missing shards remain attached to the entry.
    fn inventory_details(&self, i: usize, y: f32, w: f32, cx: &Context<Self>) -> (Div, f32) {
        let m = &self.library.entries[i];
        let u = ui();
        // A complete single part already has a status in its parent row.
        let show_parts = m.parts.len() > 1 || m.state != Presence::Present || self.live.is_some();
        let h = if show_parts {
            u.inventory_row + m.parts.len() as f32 * u.part_row
        } else {
            u.inventory_row
        };
        let mut body = place(u.gap, y, w - 2. * u.gap, h);
        let inset = u.inset - u.gap;
        let end = w - u.gap - u.inset;
        let size = if m.bytes == 0 {
            "Not on disk".into()
        } else {
            format!("{} on disk", amount(m.bytes))
        };
        let note = 4. * u.row;
        body = body
            .child(self.colors.rule(inset, 0., end - inset))
            .child(text(
                [inset, 0., end - inset - note - u.gap, u.inventory_row],
                m.dir.clone(),
                u.caption,
                self.colors.sub,
            ))
            .child(right(
                [end - note, 0., note, u.inventory_row],
                size,
                u.caption,
                self.colors.sub,
            ));
        if !show_parts {
            return (body, h);
        }
        // Align the part status with the engine column above. The size reserves
        // its own trailing column, including while the button changes state.
        let [action_x, dy, action_w, action_h] = u.action(end, u.part_row, 3. * u.row);
        let size_w = 3. * u.control;
        let size_x = action_x - u.inset - size_w;
        let detail_x = u.columns(w)[1] - u.gap;
        let detail_w = size_x - detail_x - u.small;
        for (k, part) in m.parts.iter().enumerate() {
            let top = u.inventory_row + k as f32 * u.part_row;
            let download = part.download.clone();
            let key = match (&download, &self.live) {
                (Some((family, id)), Some(_)) => {
                    format!("{}/{family}/{id}", self.library.root.display())
                }
                _ => format!("{}/{}", m.dir, part.name),
            };
            let status = self.transfers.get(&key);
            let amount = if part.bytes > 0 {
                amount(part.bytes)
            } else {
                "—".to_string()
            };
            let heading = strong(
                [inset, top, detail_x - inset - u.small, u.part_row],
                part.name.clone(),
                u.body,
                self.colors.ink,
            );
            body = body.child(self.colors.rule(inset, top, end - inset));
            if let Some(repo) = part.sources.first().filter(|_| self.live.is_some()) {
                let url = format!("https://huggingface.co/{repo}");
                body = body.child(self.hit(
                    heading,
                    ("repository", k),
                    format!("Open {repo}"),
                    move |_, cx| cx.open_url(&url),
                    cx,
                ));
            } else {
                body = body.child(heading)
            }
            body = body.child(right(
                [size_x, top, size_w, u.part_row],
                amount,
                u.caption,
                self.colors.sub,
            ));
            let center = top + u.part_row / 2.;
            if let Some(transfer) = status {
                let fraction = transfer.fraction;
                let state = if transfer.active {
                    "Downloading"
                } else if fraction >= 1. {
                    "Complete"
                } else {
                    "Paused"
                };
                let block = u.line + u.unit + u.gap;
                let label = [detail_x, center - block / 2., detail_w, u.line];
                body = body
                    .child(text(
                        label,
                        transfer.note.as_deref().unwrap_or(state).to_owned(),
                        u.caption,
                        self.colors.sub,
                    ))
                    .child(right(
                        label,
                        format!("{:.0}%", fraction * 100.),
                        u.caption,
                        self.colors.ink,
                    ))
                    .child(
                        self.bar(
                            [detail_x, center + block / 2. - u.unit, detail_w, u.unit],
                            &[(fraction, self.colors.ink)],
                        )
                        .children(replay::watch("transfer-progress")),
                    );
            } else if let Some(first) = part.missing.first() {
                let count = part.missing.len();
                let headline = if count == 1 {
                    "1 missing file".into()
                } else {
                    format!("{count} missing files")
                };
                let filename = first.rsplit('/').next().unwrap_or(first);
                body = body
                    .child(text(
                        [detail_x, center - u.inset, detail_w, u.inset],
                        headline,
                        u.caption,
                        self.colors.wait,
                    ))
                    .child(
                        text(
                            [detail_x, center, detail_w, u.inset],
                            filename.to_owned(),
                            u.caption,
                            self.colors.sub,
                        )
                        .id(("missing-files", k))
                        .aria_description(part.missing.join(", ")),
                    );
            } else {
                let source = if part.sources.is_empty() {
                    "Local files".into()
                } else {
                    part.sources.join(", ")
                };
                body = body.child(text(
                    [detail_x, top, detail_w, u.part_row],
                    source,
                    u.caption,
                    self.colors.sub,
                ));
            }
            if !part.sources.is_empty() && part.state != Presence::Present {
                let caption = match status {
                    Some(p) if p.active => "Pause",
                    Some(_) if self.live.is_some() => "Resume",
                    Some(p) if p.fraction >= 1. => "Replay",
                    Some(_) => "Resume",
                    None if part.state == Presence::Partial => "Resume",
                    _ => "Download",
                };
                let row_end = if k + 1 == m.parts.len() {
                    h
                } else {
                    top + u.part_row
                };
                body = body.child(
                    place(inset, top, end - inset, row_end - top)
                        .children(replay::watch("transfer-row")),
                );
                body = body.child(
                    self.button(
                        [action_x, top + dy, action_w, action_h],
                        ("download", k),
                        caption,
                        false,
                        move |s, cx| s.transfer(key.clone(), download.clone(), cx),
                        cx,
                    )
                    .children(replay::watch("transfer-button")),
                );
            } else {
                body = body.child(right(
                    [action_x, top, action_w, u.part_row],
                    part.state.label(),
                    u.caption,
                    self.colors.sub,
                ));
            }
        }
        (body, h)
    }
    /// A read-only scan reports all catalog models and extra local checkpoints.
    pub fn catalog(&self, w: f32, win: &Window, cx: &mut Context<Self>) -> (Div, f32) {
        let u = ui();
        let query = self.search.read(cx).edit.text.clone();
        let filters = ["All", "Supported", "Downloads", "On disk", "Missing"];
        let controls = (w * 0.61).min(526.);
        let mut page = widgets::group()
            .child(self.input(
                [0., 0., w - controls - data().space, u.control],
                self.search.clone(),
                true,
                None,
                win,
                cx,
            ))
            .child(self.options(
                [w - controls, 0., controls, u.control],
                ("filter", 0),
                &filters,
                self.filter,
                |s, i| {
                    s.filter = i;
                    s.selected = None;
                    s.scroll = Wheel::default()
                },
                cx,
            ));
        let path = self
            .library
            .root
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();
        let count = self
            .library
            .entries
            .iter()
            .filter(|m| matches(m, self.filter, &query))
            .count();
        let source =
            self.library.error.clone().unwrap_or_else(|| {
                format!("{path}   /   {count} entries    ·    File presence only")
            });
        page = page
            .child(text(
                [1., u.control + u.gap, w - 205., u.line],
                source,
                ui().body,
                if self.library.error.is_some() {
                    self.colors.error
                } else {
                    self.colors.sub
                },
            ))
            .child(right(
                [w - 204., u.control + u.gap, 204., u.line],
                if self.live.is_some() {
                    "Hugging Face"
                } else {
                    "Downloads are simulated"
                },
                ui().caption,
                self.colors.sub,
            ));
        let pages = self
            .motion
            .panels("library-filters", Axis::Horizontal, self.filter);
        let mut height = 0.;
        let maximum = self
            .library
            .entries
            .iter()
            .map(|m| u.inventory_row * 2. + m.parts.len() as f32 * u.part_row)
            .sum::<f32>()
            + u.group_header
            + u.small;
        let list = pages.paint([0., u.band + u.line, w, maximum], |filter| {
            let mut list = widgets::group();
            let mut y = ui().group_header;
            for (i, model) in self.library.entries.iter().enumerate() {
                if !matches(model, filter, &query) {
                    continue;
                }
                let exp = self
                    .motion
                    .disclosure(("inventory-expand", i), self.selected == Some(i));
                list = list.child(self.library_item(i, y, w, exp, cx));
                y += ui().inventory_row;
                if exp.fraction > 0. {
                    let (details, full) = self.inventory_details(i, 0., w, cx);
                    list = list.child(exp.clip([0., y, w, full], details).id(("expanded", i)));
                    y += exp.height(full);
                }
            }
            if y == ui().group_header {
                list = list.child(text(
                    [ui().inset, y, w - 44., 58.],
                    "No models match. Clear the search or choose All.",
                    ui().body,
                    self.colors.sub,
                ));
                y += 68.;
            }
            let starts = u.columns(w);
            let mut card = self
                .list_card([0., 0., w, y])
                .children(replay::watch("library-edge"));
            for (j, heading) in ["Model", "Engine", "Download", "Files"]
                .into_iter()
                .enumerate()
            {
                let next = starts.get(j + 1).copied().unwrap_or(w - u.inset);
                card = card.child(strong(
                    [starts[j], 0., next - starts[j], u.group_header],
                    heading,
                    u.caption,
                    self.colors.sub,
                ))
            }
            card = card.child(list);
            if filter == self.filter {
                height = y + u.band + u.line;
            }
            card
        });
        (page.child(list), height)
    }
    /// Show running model details, initially selecting its state tree.
    pub fn show_model(&mut self, i: usize) {
        self.canvas = Default::default();
        self.model = i;
        self.experts = false;
        self.session = 0;
        self.invalidate_session();
        self.go(3);
    }
    /// Historical charts and request rows share the dashboard's data source.
    pub fn history_page(&self, w: f32, win: &Window, cx: &mut Context<Self>) -> (Div, f32) {
        let mut root = widgets::group().child(self.options(
            [0., 0., 240., ui().control],
            ("history", 0),
            &["Activity", "Server log"],
            usize::from(self.logs),
            |s, i| {
                s.logs = i == 1;
                s.scroll = Wheel::default()
            },
            cx,
        ));
        let m = ui();
        let edge = m.inset;
        let panels = self
            .motion
            .panels("history-tabs", Axis::Horizontal, usize::from(self.logs));
        let controls =
            self.motion
                .panels("history-tools", Axis::Horizontal, usize::from(self.logs));
        let tool_width = 295.;
        root = root.child(
            controls.paint([w - tool_width, 0., tool_width, m.control], |tab| {
                if tab == 1 {
                    self.input(
                        [0., 0., tool_width, m.control],
                        self.query.clone(),
                        true,
                        None,
                        win,
                        cx,
                    )
                } else {
                    self.options(
                        [tool_width - 203., 0., 203., m.control],
                        ("period", 0),
                        if self.live.is_some() {
                            &["Now", "Recent", "History"]
                        } else {
                            &["1 min", "5 min", "1 hr"]
                        },
                        self.period,
                        |s, i| s.period = i,
                        cx,
                    )
                }
            }),
        );
        let rows = ui()
            .request_height
            .max(m.band + m.line + self.request_rows(true).len() as f32 * m.control + m.small);
        let chart_h = m.chart_height;
        let history_h = chart_h + data().space + rows;
        let log_h = m.group_header + m.control * self.log_rows().len() as f32 + m.small;
        root = root.child(panels.paint([0., m.band, w, history_h.max(log_h)], |tab| {
            if tab == 1 {
                let query = self.query.read(cx).edit.text.clone();
                return self
                    .card([0., 0., w, log_h])
                    .children(replay::watch("log"))
                    .child(strong(
                        [edge, m.small, w - 2. * edge, m.control],
                        "Server log",
                        m.heading,
                        self.colors.ink,
                    ))
                    .child(self.log(
                        [edge, m.group_header, w - 2. * edge, log_h - m.group_header],
                        &query,
                    ));
            }
            let names = [
                "Decode", "GPU busy", "SSD read", "Draft", "Prefill", "Lookup",
            ];
            let values = [
                "58.4 tok/s",
                "76%",
                "2.42 GB/s",
                "68.2%",
                "846 tok/s",
                "42%",
            ];
            let width = w - 2. * edge;
            let period_count = 3;
            let charts = self.motion.panels(
                "history-chart",
                Axis::Horizontal,
                self.history * period_count + self.period,
            );
            let chart = self
                .framed([0., 0., w, chart_h], Rim::Tabs(names.len()), Rim::Plain)
                .child(self.options(
                    [m.small, m.small, (w - 2. * m.small).min(572.), m.control],
                    ("metric", 0),
                    &names,
                    self.history,
                    |s, i| s.history = i,
                    cx,
                ))
                .child(
                    charts.paint([edge, m.band, width, chart_h - m.band], |choice| {
                        let (metric, period) = (choice / period_count, choice % period_count);
                        let mut plot_view = widgets::group()
                            .children(replay::watch(if metric == 0 { "decode" } else { "busy" }))
                            .child(strong(
                                [0., m.small, width, m.line],
                                format!(
                                    "{}    {}",
                                    names[metric],
                                    if let Some(l) = &self.live {
                                        let number =
                                            monitor::metrics(l.monitor.rates(period))[metric];
                                        format!(
                                            "{} {}",
                                            monitor::value(number),
                                            ["tok/s", "%", "GB/s", "%", "tok/s", "%"][metric]
                                        )
                                    } else {
                                        values[metric].to_owned()
                                    }
                                ),
                                m.title,
                                self.colors.ink,
                            ));
                        let graph_h = chart_h - 2. * m.band - m.row;
                        for i in 0..=3 {
                            plot_view = plot_view.child(self.colors.rule(
                                0.,
                                m.band + graph_h * i as f32 / 3.,
                                width,
                            ));
                        }
                        plot_view
                            .child(self.plot(
                                [0., m.band, width, graph_h],
                                metric,
                                period,
                                self.colors.ink,
                                true,
                            ))
                            .child(dashboard::axis(
                                self.colors,
                                0.,
                                m.band + graph_h + m.small,
                                width,
                                period,
                                self.history_seconds(period),
                            ))
                    }),
                );
            widgets::group().child(chart).child(
                self.card([0., chart_h + data().space, w, rows])
                    .child(strong(
                        [edge, m.small, width, m.control],
                        "Request history",
                        m.heading,
                        self.colors.ink,
                    ))
                    .child(self.requests(
                        [edge, m.band, width, rows - m.band],
                        self.request_rows(true).len(),
                    )),
            )
        }));
        (root, m.band + if self.logs { log_h } else { history_h })
    }
}

impl Desktop {
    /// Model tabs lead to sessions, expert routes and media jobs.
    pub fn models(&self, w: f32, available: f32, cx: &Context<Self>) -> (Div, f32) {
        if !self.running || self.active.is_empty() {
            return (
                text(
                    [0., 4., w, 32.],
                    "No active models. Enable a model in Settings and restart the server.",
                    ui().body,
                    self.colors.sub,
                ),
                56.,
            );
        }
        let mut body = self.model_tabs(w, cx);
        let panes = self
            .motion
            .panels("models-body", Axis::Horizontal, self.model);
        let top = ui().band;
        let mut height = 0.;
        let room = ui().model_room(available);
        body = body.child(panes.paint([0., top, w, room], |model| {
            let Some(idx) = self.model_source(model) else {
                return widgets::group();
            };
            let (view, h) = self.model_view(w, room, idx, cx);
            if model == self.model {
                height = h
            }
            view
        }));
        (body, top + height)
    }
    /// Keep the model strip stationary while its content moves.
    fn model_view(&self, w: f32, room: f32, i: usize, cx: &Context<Self>) -> (Div, f32) {
        let chosen = &self.library.entries[i];
        let mut content = widgets::group();
        if chosen.kind != "Chat" {
            if let Some(served) = self.served(i) {
                return self.jobs(served, w, room);
            }
            #[cfg(feature = "snapshots")]
            {
                use eremite_app::feed::{Kind, ServedModel};
                let kind = match chosen.kind.as_str() {
                    "Video" => Kind::Video,
                    "Image" => Kind::Image,
                    "Decision" => Kind::Decision,
                    _ => Kind::Transcription,
                };
                let model = ServedModel {
                    id: chosen.name.clone(),
                    kind,
                    ..Default::default()
                };
                return self.jobs(&model, w, room);
            }
            #[cfg(not(feature = "snapshots"))]
            return (content, room);
        }
        {
            content = content.child(self.options(
                [0., 0., 213., ui().control],
                ("mode", 0),
                &["States", "Experts"],
                usize::from(self.experts),
                |s, i| {
                    s.canvas = Default::default();
                    s.experts = i == 1
                },
                cx,
            ));
        }
        let top = ui().band;
        let mode = usize::from(self.experts);
        let panes = self
            .motion
            .panels(("model-mode", i), Axis::Horizontal, mode);
        let height = room - top;
        content = content.child(panes.paint([0., top, w, height], |kind| {
            if kind == 1 {
                self.expert_view(w, height, i, cx)
            } else {
                self.sessions(w, height, i, cx)
            }
        }));
        (content, room)
    }
}

impl Desktop {
    /// Decision and media models have job counters instead of chat sessions.
    fn jobs(&self, served: &eremite_app::feed::ServedModel, w: f32, room: f32) -> (Div, f32) {
        let s = &served.status;
        let c = &s.engine_counters;
        let m = ui();
        let label = monitor::kind(served.kind);
        let mut rows = vec![
            ("Phase", format!("{:?} · {:.1} s", s.phase, s.phase_seconds)),
            ("Requests", s.totals.requests.to_string()),
            ("Prompt tokens", s.totals.prompt_tokens.to_string()),
        ];
        let steps = match served.kind {
            eremite_app::feed::Kind::Image => {
                rows.push(("Completed images", s.totals.generated_images.to_string()));
                Some((c.image_step, c.image_steps_total, c.image_seconds))
            }
            eremite_app::feed::Kind::Video => {
                rows.push(("Completed videos", s.totals.generated_videos.to_string()));
                Some((c.video_step, c.video_steps_total, c.video_seconds))
            }
            _ => None,
        };
        if let Some((step, total, elapsed)) = steps {
            rows.push((
                "Generation",
                format!("{step} of {total} steps · {elapsed:.1} s"),
            ));
        }
        if let Some(e) = &s.load_error {
            rows.push(("Load failed", e.clone()))
        }
        let height = 2. * m.band + (rows.len() + s.requests.len()) as f32 * m.row;
        let pad = m.inset;
        let inner = w - 2. * pad;
        let mut panel = self
            .card([0., 0., w, height])
            .children(replay::watch(if label == "Decision" {
                "decision"
            } else {
                "jobs"
            }))
            .child(strong(
                [pad, m.small, inner, m.control],
                format!("{label} · {}", served.id),
                m.heading,
                self.colors.ink,
            ));
        let mut y = m.band;
        for (key, value) in rows {
            panel = panel
                .child(self.colors.rule(pad, y, inner))
                .child(self.colors.pair(pad, y, inner, key, value));
            y += m.row;
        }
        if let Some((step, total, _)) = steps
            && total > 0
        {
            panel = panel.child(self.bar(
                [pad, y, inner, m.gap],
                &[(step as f32 / total as f32, self.colors.ink)],
            ));
            y += m.line;
        }
        for job in &s.requests {
            panel = panel.child(text(
                [pad, y, inner, m.row],
                format!(
                    "#{}    {:?}    {} prompt tokens    {} output tokens",
                    job.id, job.status, job.prompt_tokens, job.generated_tokens
                ),
                m.body,
                self.colors.ink,
            ));
            y += m.row;
        }
        (panel, room.max(height))
    }
}
