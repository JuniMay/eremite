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
        format!("{:.1} GiB", bytes as f64 / memory::GIB)
    }
}
/// The filter tests independent facts instead of inventing a single status.
fn matches(m: &Model, filter: usize, query: &str) -> bool {
    let q = query.to_lowercase();
    let name = m.name.to_lowercase().contains(&q)
        || m.dir.to_lowercase().contains(&q)
        || m.family().to_lowercase().contains(&q)
        || m.parts.iter().any(|p| p.name.to_lowercase().contains(&q));
    name && match filter {
        1 => m.supported,
        2 => m.downloadable(),
        3 => m.state == Presence::Present || m.kind == "Auxiliary",
        4 => matches!(m.state, Presence::Absent | Presence::Partial),
        _ => true,
    }
}
/// Filter labels apply to the entire inventory. Model options stay with their checkpoint.
const FILTERS: [&str; 5] = ["All", "Supported", "Downloads", "On disk", "Missing"];

impl Desktop {
    /// Commit a filter without discarding a still-visible model or its edits.
    fn filter_action(&mut self, action: eremite_gpui::menu::PickerAction, cx: &mut Context<Self>) {
        use eremite_gpui::menu::PickerAction::*;
        match action {
            Hover(i) if self.filter_cursor == Some(i) => return,
            Hover(i) => self.filter_cursor = Some(i),
            Select(i) => {
                self.filter_cursor = None;
                if i != self.filter {
                    self.filter = i;
                    self.inventory = Pane::default();
                    self.folders_open = false;
                }
            }
            Close => self.filter_cursor = None,
        }
        cx.notify()
    }
    /// Keyboard navigation is local to the open filter. Escape leaves the query untouched.
    pub(super) fn filter_key(&mut self, key: &str, cx: &mut Context<Self>) -> bool {
        use eremite_gpui::menu::PickerAction::*;
        let Some(i) = self.filter_cursor else {
            return false;
        };
        let last = FILTERS.len() - 1;
        let action = match key {
            "escape" | "tab" => Close,
            "up" => Hover(i.saturating_sub(1)),
            "down" => Hover((i + 1).min(last)),
            "home" => Hover(0),
            "end" => Hover(last),
            "enter" | "space" => Select(i),
            _ => return false,
        };
        self.filter_action(action, cx);
        true
    }
    /// Anchor the picker to the trailing edge of the left column.
    fn filter_controls(
        &self,
        left: f32,
        h: f32,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> (Div, Div) {
        let m = ui();
        let d = self.d.scaled(m.control / self.d.outer());
        let items = FILTERS.map(|name| (name.to_owned(), None));
        let selected = FILTERS[self.filter];
        let width = (self
            .typography
            .width(win, selected, m.caption, FontWeight::MEDIUM)
            + 2. * m.line)
            .min(left - m.row * 2. - m.small);
        let trigger = [left - width, 0., width, m.control];
        let popup = eremite_gpui::menu::Picker {
            id: "model-filter-item",
            items: &items,
            trigger,
            width: left.min(m.filter_width()),
            selected: self.filter,
            highlight: self.motion.selection(
                "filter-hover",
                self.filter_cursor.unwrap_or(self.filter) as f32,
            ),
            opacity: self
                .motion
                .disclosure("filter-open", self.filter_cursor.is_some())
                .fraction,
            open: self.filter_cursor.is_some(),
            paint: &self.paint,
            design: d,
        };
        let key = ("library-filter", 0);
        let button = popup
            .button("", self.cues.feel(key))
            .text_size(px(m.caption))
            .children(replay::watch("filter-button"));
        let tools = widgets::group()
            .child(self.input(
                [0., 0., trigger[0] - m.small, m.control],
                self.search.clone(),
                true,
                None,
                win,
                cx,
            ))
            .child(
                self.hit(
                    button,
                    key,
                    format!("Filter models, {selected}"),
                    |s, _| s.filter_cursor = Some(s.filter),
                    cx,
                )
                .aria_expanded(popup.open),
            );
        (
            tools,
            popup.popup([left, h], |s| &mut s.cues, Self::filter_action, cx),
        )
    }
    /// Reconcile by checkpoint path without replacing pending edits or active transfers.
    pub(super) fn use_library(&mut self, library: Library) {
        if let Some(error) = &library.error
            && library.folders.iter().any(|p| {
                !self.library.folders.contains(p)
                    && library.index.get(p).is_some_and(Result::is_err)
            })
        {
            self.message = Some(error.clone());
            return;
        }
        let changed = library.root != self.library.root || library.folders != self.library.folders;
        let added = library.folders.len() > self.library.folders.len();
        let current = self
            .configured
            .map(|i| self.library.entries[i].dir.as_str());
        let selected = self.selected.map(|i| &self.library.entries[i].dir);
        let lookup = |path: &String| library.entries.iter().position(|m| &m.dir == path);
        self.selected = selected.and_then(lookup);
        self.configured = library.selection(current);
        let focused = self
            .active
            .get(self.model)
            .and_then(|&i| lookup(&self.library.entries[i].dir));
        if self.live.is_none() {
            self.active = self
                .active
                .iter()
                .filter_map(|&i| lookup(&self.library.entries[i].dir))
                .filter(|&i| library.entries[i].ready())
                .collect();
        }
        self.detail_offsets.clear();
        self.library = library;
        if self.live.is_some() {
            self.map_active();
        } else if let Some(slot) = self.active.iter().position(|&i| Some(i) == focused) {
            self.model = slot;
        } else {
            self.reset_activity();
        }
        self.extend_forms();
        self.tabs.open = false;
        self.message = None;
        if changed {
            self.save_folders();
        }
        if added && destination(self.page) == LIBRARY {
            self.library_tab(1);
        }
    }
    /// Change one selection without moving the neighboring column.
    pub(super) fn choose_entry(&mut self, index: usize) {
        self.tabs.open = false;
        let ready = self.library.entries[index].ready();
        self.selected = Some(index);
        self.folders_open = false;
        if ready {
            self.configured = Some(index);
        } else if self.page == MODEL_FORM {
            self.go(LIBRARY);
        }
        self.restore_detail(self.page);
    }
    /// A revisited detail and an outgoing one start from the same visible position.
    pub(super) fn restore_detail(&mut self, page: usize) {
        self.model_form = Pane::default();
        if let Some(offset) = self.selected.and_then(|index| {
            self.detail_offsets
                .get(&(index, usize::from(page == MODEL_FORM)))
        }) {
            self.model_form.scroll.max = *offset;
            self.model_form.scroll.axis = eremite_gpui::motion::Spring::at(*offset);
        }
    }
    /// Match the pending override to this exact file, never to a quantization nickname.
    fn set_experts(&mut self, index: usize, file: Option<&str>) {
        let Some(model) = self.library.entries.get(index) else {
            return;
        };
        if !model.ready() || !model.supports_setting("experts") {
            return;
        }
        let key = format!("models/{}/experts", model.dir);
        self.forms.fields.remove(&key);
        self.forms.reset.remove(&key);
        self.forms
            .values
            .insert(key, file.unwrap_or("Checkpoint").into());
        self.choose_entry(index);
        self.go(MODEL_FORM);
    }
    /// Family headers and checkpoint rows share the left scroll viewport.
    fn checkpoint_list(
        &self,
        filter: usize,
        query: &str,
        selected: Option<usize>,
        w: f32,
        cx: &Context<Self>,
    ) -> (Div, f32, Vec<usize>) {
        let m = ui();
        let mut families = std::collections::BTreeMap::<&str, Vec<usize>>::new();
        for (i, model) in self.library.entries.iter().enumerate() {
            if matches(model, filter, query) {
                families.entry(model.family()).or_default().push(i);
            }
        }
        let mut list = widgets::group();
        let mut y = 0.;
        let order = families.values().flatten().copied().collect();
        let mut target = None;
        let row_h = m.choice_height();
        let pitch = row_h + m.unit;
        let row_width = w - 2. * m.margin;
        for (group, (family, items)) in families.into_iter().enumerate() {
            if group > 0 {
                y += m.small;
            }
            let name = family.to_owned();
            let expanded = !self.folded_families.contains(family);
            let phase = self.motion.disclosure(
                SharedString::from(format!("family-{filter}-{name}")),
                expanded,
            );
            let key = ("family", group);
            let feel = self.cues.feel(key);
            let hover = feel.pressure.max(feel.hover);
            let [x, top, span, h] = m.family_row(y, w);
            let face =
                eremite_gpui::list::disclosure_face(&self.paint, self.d, [x, top, span, h], feel);
            list = list.child(
                face.children(replay::watch("family-background"))
                    .when(hover > 0., |n| n.children(replay::watch("family-hover"))),
            );
            let header = place(x, top, span, h)
                .when(group == 1, |node| node.children(replay::watch("second")))
                .child(widgets::arrow_icon(
                    span - m.margin - m.symbol / 2.,
                    m.row / 2.,
                    m.caption,
                    phase.angle(),
                    self.colors.sub,
                ))
                .child(
                    strong(
                        [m.margin, 0., span - 2. * m.margin - m.symbol - m.gap, h],
                        name.clone(),
                        m.caption,
                        self.colors.sub,
                    )
                    .children(replay::watch("family-label")),
                );
            list = list.child(
                self.hit(
                    header,
                    key,
                    family.to_string(),
                    move |s, _| {
                        if !s.folded_families.remove(&name) {
                            s.folded_families.insert(name.clone());
                        }
                    },
                    cx,
                )
                .aria_expanded(expanded),
            );
            y += m.row;
            let natural = items.len() as f32 * pitch - m.unit;
            let mut rows = widgets::group();
            if phase.fraction > 0. {
                if let Some(at) = items.iter().position(|&i| Some(i) == selected) {
                    let row = at as f32 * pitch;
                    let shown = (phase.height(natural) - row).clamp(0., row_h);
                    if shown > 0. {
                        target = Some((y + row, shown / row_h));
                    }
                }
                for (slot, index) in items.into_iter().enumerate() {
                    let model = &self.library.entries[index];
                    let active = Some(index) == selected;
                    let key = ("inventory", index);
                    let status = if self.forms.served(model) {
                        "Enabled"
                    } else {
                        model.state.label()
                    };
                    let detail = &model.kind;
                    let title = model.short();
                    let row = eremite_gpui::list::Row {
                        bounds: [m.margin, slot as f32 * pitch, row_width, row_h],
                        title,
                        detail: Some(detail),
                        trailing: Some(status),
                        inset: m.margin,
                        selected: active,
                    }
                    .paint(&self.paint, self.d, self.cues.feel(key))
                    .children(replay::watch(if model.ready() {
                        "installed"
                    } else {
                        "absent"
                    }))
                    .child(
                        place(m.margin, 0., m.line, row_h).children(replay::watch("model-label")),
                    )
                    .children(replay::watch("entry-hover"));
                    rows = rows.child(
                        self.hit(
                            row,
                            key,
                            format!("{title}, {detail}, {status}"),
                            move |s, _| s.choose_entry(index),
                            cx,
                        )
                        .aria_selected(active),
                    );
                }
                list = list.child(phase.clip([0., y, w, natural], rows));
            }
            y += phase.height(natural);
        }
        if y == 0. {
            list = list.child(text(
                [m.margin, 0., w - 2. * m.margin, m.row],
                "No matches",
                m.body,
                self.colors.sub,
            ));
            y = m.row;
        }
        // One indicator travels in list coordinates. Family clips apply only to their rows.
        let mut layers = widgets::group();
        if let Some((to, opacity)) = target {
            let position = self.motion.selection(("inventory-selection", filter), to);
            let rect = [m.margin, position, row_width, row_h];
            layers = layers.child(
                eremite_gpui::list::selection(&self.paint, self.d, rect)
                    .opacity(opacity)
                    .children(replay::watch("model-highlight")),
            );
        }
        (layers.child(list), y, order)
    }
    /// One summary for the checkpoint. A single complete part needs no duplicate row.
    fn checkpoint_summary(&self, model: &Model, w: f32, cx: &Context<Self>) -> Div {
        let m = ui();
        let c = self.colors;
        let edge = m.margin;
        let inner = w - 2. * edge;
        let line = m.line;
        let height = m.summary_height();
        let mut card = self.card([0., 0., w, height]);
        let status = if model.ready() {
            c.on
        } else if model.state == Presence::Partial {
            c.wait
        } else {
            c.sub
        };
        let title = strong(
            [edge, m.margin, inner / 2., line],
            "Checkpoint",
            m.heading,
            c.ink,
        );
        let single = model.parts.iter().find(|p| p.experts.is_none());
        if let Some(repo) = single
            .and_then(|part| part.sources.first())
            .filter(|_| model.ready() && self.live.is_some())
        {
            let url = format!("https://huggingface.co/{repo}");
            card = card.child(self.hit(
                title,
                ("checkpoint-source", 0),
                format!("Open {repo}"),
                move |_, cx| cx.open_url(&url),
                cx,
            ));
        } else {
            card = card.child(title);
        }
        let divider = m.margin + line * 2. + m.small;
        card = card
            .child(right(
                [w - edge - inner / 2., m.margin, inner / 2., line],
                model.state.label(),
                m.caption,
                status,
            ))
            .child(
                self.typography
                    .literal(
                        [edge, m.margin + line, inner, line],
                        model.dir.clone(),
                        c.sub,
                    )
                    .children(replay::watch("path-value"))
                    .id("checkpoint-location")
                    .aria_label(model.dir.clone()),
            )
            .child(c.rule(edge, divider, inner));
        let facts = [
            ("Type", caption(model.kind.clone(), c.ink)),
            (
                "Engine",
                caption(
                    if model.supported {
                        "Recognized"
                    } else {
                        "Unsupported"
                    },
                    c.ink,
                ),
            ),
            ("Size on disk", caption(amount(model.bytes), c.ink)),
        ];
        let stride = (inner + m.small) / facts.len() as f32;
        for (slot, (label, value)) in facts.into_iter().enumerate() {
            let x = edge + stride * slot as f32;
            let y = divider + m.small;
            card = card
                .child(text(
                    [x, y, stride - m.small, line],
                    label,
                    m.caption,
                    c.sub,
                ))
                .child(
                    place(x, y + line, stride - m.small, line)
                        .flex()
                        .items_center()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(m.body))
                        .child(value),
                );
        }
        card
    }

    /// Keep all parts of a checkpoint in one group and all expert sets in another.
    fn inventory_details(&self, i: usize, w: f32, cx: &Context<Self>) -> (Div, f32) {
        let u = ui();
        let model = &self.library.entries[i];
        let mut body = widgets::group();
        let mut y = 0.;
        let aux_only = model.kind == "Auxiliary";
        if !aux_only {
            body = body.child(self.checkpoint_summary(model, w, cx));
            y = u.summary_height() + u.margin;
        }
        let current = self
            .forms
            .get(&format!("models/{}/experts", model.dir), "Checkpoint");
        for auxiliary in [false, true] {
            let parts = model
                .parts
                .iter()
                .enumerate()
                .filter(|(_, p)| p.experts.is_some() == auxiliary)
                .collect::<Vec<_>>();
            if parts.is_empty()
                || (!auxiliary && parts.len() == 1 && parts[0].1.state == Presence::Present)
            {
                continue;
            }
            let height = u.part_row * (parts.len() + 1) as f32;
            let action_width = u.file_action();
            let mut group = self.card([0., y, w, height]).child(strong(
                [u.margin, 0., w - 2. * u.margin - action_width, u.part_row],
                if auxiliary {
                    "GGUF experts"
                } else {
                    "Required files"
                },
                u.heading,
                self.colors.ink,
            ));
            if auxiliary && model.ready() && !matches!(current, "" | "Checkpoint") {
                group = group.child(self.button(
                    u.part_action(w, action_width),
                    ("native", i),
                    "Use native",
                    false,
                    move |s, _| s.set_experts(i, None),
                    cx,
                ));
            }
            for (row, (part, _)) in parts.into_iter().enumerate() {
                let top = u.part_row * (row + 1) as f32;
                group = group
                    .child(self.colors.rule(u.margin, top, w - 2. * u.margin))
                    .child(self.part_row(i, part, [0., top, w, u.part_row], current, cx));
            }
            body = body.child(group);
            y += height + u.margin;
        }
        (body, (y - u.margin).max(0.))
    }

    /// Draw each file action beside its status, preserving the row center during a transfer.
    fn part_row(
        &self,
        i: usize,
        k: usize,
        [x, y, w, h]: Rect,
        override_path: &str,
        cx: &Context<Self>,
    ) -> Div {
        let model = &self.library.entries[i];
        let part = &model.parts[k];
        let u = ui();
        let edge = u.margin;
        let auxiliary = part.experts.is_some();
        let transfer = match (&part.download, &self.live) {
            (Some((family, id)), Some(_)) => {
                format!("{}/{family}/{id}", self.library.source(model).display())
            }
            _ => format!("{}/{}", model.dir, part.name),
        };
        let progress = self.transfers.get(&transfer);
        let action = u.part_action(w, u.file_action());
        let mut row = place(x, y, w, h)
            .children(replay::watch("part-card"))
            .children(replay::watch("transfer-row"));
        let title_width = action[0] - edge - u.file_gap();
        row = row.child(place(edge, 0., title_width, h).children(replay::watch("part-content")));
        let [mut first, mut second] = u.part_lines(title_width, progress.is_some());
        if progress.is_none() && (auxiliary || !part.missing.is_empty()) {
            let amount_w = u.size_column(title_width);
            let compact = title_width < u.model_label();
            let block = if compact { first[3] } else { h };
            let y = if compact { first[1] } else { 0. };
            row = row.child(right(
                [edge + title_width - amount_w, y, amount_w, block],
                amount(part.bytes),
                u.caption,
                self.colors.sub,
            ));
            first[2] -= amount_w + u.small;
            if !compact {
                second[2] = first[2];
            }
        }
        let mut title = part.name.clone();
        let mut subtitle = text(second, part.state.label(), u.caption, self.colors.sub);
        if let Some(set) = &part.experts {
            title = std::path::Path::new(&part.name)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            // Keep the quantization visible even in a compact file list.
            if let Some((_, tag)) = title.rsplit_once("-UD-") {
                title = format!("UD-{tag}");
            }
            let tone = if set.found == set.total {
                self.colors.sub
            } else {
                self.colors.wait
            };
            subtitle = readings(
                second,
                [
                    caption(format!("{} / {} files", set.found, set.total), tone),
                    caption("Check revision", self.colors.sub),
                ],
            )
            .justify_start()
            .gap(px(u.margin));
            if let Some(file) = part.expert_entry().filter(|_| model.ready()) {
                let name = file.display().to_string();
                if name == override_path {
                    row = row.child(right(action, "Selected", u.caption, self.colors.on));
                } else {
                    row = row.child(self.button(
                        action,
                        ("use-gguf", k),
                        "Use experts",
                        false,
                        move |s, _| s.set_experts(i, Some(&name)),
                        cx,
                    ));
                }
            } else if set.first.is_none() {
                row = row.child(right(
                    action,
                    "Missing first file",
                    u.caption,
                    self.colors.wait,
                ));
            }
        } else if !part.sources.is_empty() && part.state != Presence::Present {
            let other = self.library.source(model) != self.library.root;
            let target = part.download.clone();
            let action_label = if other {
                "Set destination"
            } else {
                match progress {
                    Some(p) if p.active => "Pause",
                    Some(p) if p.fraction >= 1. && self.live.is_none() => "Replay",
                    Some(_) => "Resume",
                    None if part.state == Presence::Partial => "Resume",
                    _ => "Download",
                }
            };
            let folder = self.library.source(model).to_owned();
            row = row.child(
                self.button(
                    action,
                    ("download", k),
                    action_label,
                    false,
                    move |s, cx| {
                        if other {
                            s.select_destination(folder.clone(), cx)
                        } else {
                            s.transfer(transfer.clone(), target.clone(), cx)
                        }
                    },
                    cx,
                )
                .children(replay::watch("transfer-button")),
            );
            if let Some(state) = progress {
                let description = state.note.as_deref().unwrap_or(if state.active {
                    "Downloading"
                } else {
                    "Paused"
                });
                subtitle = readings(
                    second,
                    [
                        caption(description.to_owned(), self.colors.sub),
                        caption(format!("{:.0}%", state.fraction * 100.), self.colors.ink),
                    ],
                );
                row = row.child(
                    self.bar(
                        [edge, u.part_row - u.small, title_width, u.unit],
                        &[(state.fraction, self.colors.ink)],
                    )
                    .children(replay::watch("transfer-progress")),
                );
            } else if let Some(first) = part.missing.first() {
                subtitle = readings(
                    second,
                    [
                        caption(format!("{} missing", part.missing.len()), self.colors.wait),
                        self.typography.technical(caption(
                            first.rsplit('/').next().unwrap_or(first).to_owned(),
                            self.colors.sub,
                        )),
                    ],
                )
                .justify_start()
                .gap(px(u.margin));
            }
        } else {
            row = row.child(right(
                action,
                part.state.label(),
                u.caption,
                self.colors.sub,
            ));
            let sources = if part.sources.is_empty() {
                amount(model.bytes)
            } else {
                part.sources.join(", ")
            };
            subtitle = self.typography.literal(second, sources, self.colors.sub);
        }
        let label = strong(first, title, u.body, self.colors.ink)
            .when(auxiliary, |title| self.typography.technical(title));
        if let Some(repo) = part.sources.first().filter(|_| self.live.is_some()) {
            let url = format!("https://huggingface.co/{repo}");
            row = row.child(self.hit(
                label,
                ("repository", k),
                format!("Open {repo}"),
                move |_, cx| cx.open_url(&url),
                cx,
            ))
        } else {
            row = row.child(label)
        }
        row = row.child(
            subtitle
                .id(("part-description", k))
                .aria_description(if auxiliary {
                    part.name.clone()
                } else {
                    part.missing.join(", ")
                }),
        );
        row
    }
    /// Switch between models and their folders without losing the current checkpoint.
    pub(super) fn library_tab(&mut self, index: usize) {
        self.filter_cursor = None;
        if self.page == MODEL_FORM {
            self.go(LIBRARY);
        }
        self.folders_open = index == 1;
        self.tabs.open = false;
        self.scroll = Wheel::default();
    }
    /// Directory membership and the default for new downloads are separate settings.
    fn sources(&self, w: f32, cx: &Context<Self>) -> (Div, f32) {
        let m = ui();
        let pad = m.margin;
        let inner = w - 2. * pad;
        let trigger = [w - pad - inner / 2., pad, inner / 2., m.control];
        let current = self.library.root.to_string_lossy();
        let open = self.tabs.open && self.folders_open;
        let key = ("download-folder", 0);
        let button = self
            .typography
            .technical(self.picker_button(key, trigger, &current, open))
            .children(replay::watch("destination-picker"))
            .child(self.tabs.measure_anchor());
        let target = self
            .card([0., 0., w, m.part_row])
            .child(text(
                [pad, pad, inner / 2. - m.small, m.control],
                "Download new models to",
                m.body,
                self.colors.ink,
            ))
            .child(
                self.hit(
                    button,
                    key,
                    format!("Download new models to {current}"),
                    |s, _| s.open_destinations(),
                    cx,
                )
                .aria_expanded(open),
            );
        let y = m.part_row + pad;
        let top = m.group_header;
        let height = top + m.part_row * self.library.folders.len() as f32;
        let mut card = self.card([0., y, w, height]).child(strong(
            [pad, pad, inner, m.line],
            "Model folders",
            m.heading,
            self.colors.ink,
        ));
        for (i, path) in self.library.folders.iter().enumerate() {
            let at = top + i as f32 * m.part_row;
            let full = path.to_string_lossy();
            let name = if path.is_relative() && self.live.is_none() {
                "Sample models"
            } else {
                path.file_name().and_then(|s| s.to_str()).unwrap_or(&full)
            };
            let mut action = m.part_action(w, m.short_action());
            action[1] += at;
            if i > 0 {
                card = card.child(self.colors.rule(pad, at, inner))
            }
            let label = eremite_gpui::list::Row {
                bounds: [pad, at, action[0] - pad - m.margin, m.part_row],
                title: name,
                detail: Some(&full),
                trailing: None,
                inset: 0.,
                selected: false,
            }
            .styled(&self.paint, self.d, Default::default(), 0., |line| {
                self.typography
                    .technical(line)
                    .children(replay::watch("model-folder-path"))
            });
            card = card.child(label);
            if *path == self.library.root {
                card = card.child(right(action, "Destination", m.caption, self.colors.sub));
            } else {
                let folder = path.clone();
                card = card.child(
                    self.button(
                        action,
                        ("remove-folder", i),
                        "Remove",
                        false,
                        move |s, cx| s.forget_folder(&folder, cx),
                        cx,
                    )
                    .children(replay::watch("remove-folder")),
                );
            }
        }
        let mut body = widgets::group().child(target).child(card);
        let mut height = y + height;
        if let Some(reason) = &self.library.error {
            height += m.small;
            body = body.child(note(
                [pad, height, inner, m.line],
                reason.clone(),
                self.colors.error,
            ));
            height += m.line;
        }
        (body, height)
    }
    /// Each tab has one bounded page. The model and file lists scroll independently.
    pub fn catalog(&mut self, w: f32, h: f32, win: &Window, cx: &mut Context<Self>) -> (Div, f32) {
        let folders = self.folders_open;
        let mut source = folders.then(|| self.sources(w, cx));
        let extent = source.as_ref().map_or(h, |(_, height)| height.max(h));
        let pages = self.motion.panels(
            "library-tabs-content",
            Axis::Horizontal,
            usize::from(folders),
        );
        let body = pages.paint([0., 0., w, extent], |tab| {
            if tab == 0 {
                self.checkpoints(w, h, win, cx)
            } else {
                source.take().unwrap_or_else(|| self.sources(w, cx)).0
            }
        });
        (body, extent)
    }
    /// Checkpoints and the current model have independent scroll positions.
    fn checkpoints(&mut self, w: f32, h: f32, win: &Window, cx: &mut Context<Self>) -> Div {
        let m = ui();
        let query = self.search.read(cx).edit.text.trim().to_lowercase();
        let left = m.library_width(w);
        let right = left + m.margin;
        let width = w - right;
        let body_h = h - m.band;
        let selected = self
            .selected
            .or(self.configured)
            .filter(|&i| {
                self.library
                    .entries
                    .get(i)
                    .is_some_and(|model| matches(model, self.filter, &query))
            })
            .or_else(|| {
                self.library
                    .entries
                    .iter()
                    .position(|model| matches(model, self.filter, &query))
            });
        if !self.folders_open
            && matches!(self.page, LIBRARY | MODEL_FORM)
            && selected != self.selected
        {
            if let Some(i) = selected {
                self.choose_entry(i)
            } else {
                self.selected = None;
                self.go(LIBRARY);
            }
        }
        let (mut page, popup) = self.filter_controls(left, h, win, cx);
        let slides = self
            .motion
            .panels("library-filters", Axis::Horizontal, self.filter);
        // Measure the active list before clipping it to the inset card.
        let (active, total, order) = self.checkpoint_list(self.filter, &query, selected, left, cx);
        let mut current = Some(active);
        let extent = total + 2. * m.margin;
        let view_h = body_h.min(extent);
        let column = [0., m.band, left, view_h];
        self.inventory.layout(view_h, extent);
        let list = slides.paint([0., 0., left, total.max(view_h)], |filter| {
            if filter == self.filter {
                current.take().expect("current list painted once")
            } else {
                self.checkpoint_list(filter, &query, selected, left, cx).0
            }
        });
        let side = self
            .card(column)
            .children(replay::watch("library-edge"))
            .child(self.inventory.render(
                [0., 0., left, view_h],
                "library-list",
                self.d,
                place(0., m.margin, left, total).child(list),
                |s| &mut s.inventory,
                cx,
            ));
        page = page.child(side.when(self.inventory.scroll.position() > 0., |view| {
            view.child(self.appearance.edge.paint(
                [m.margin, 0., left - 2. * m.margin, m.edge_depth()],
                self.colors.surface,
                self.colors.rule_color,
                win.scale_factor(),
            ))
        }));
        let ready = selected.is_some_and(|i| self.library.entries[i].ready());
        let mode = usize::from(self.page == MODEL_FORM && ready);
        let tabs = m.model_tabs(w);
        let label_w = if ready {
            tabs[0] - right - m.margin
        } else {
            width
        };
        if ready {
            page = page.child(
                self.options(
                    tabs,
                    ("library-view", 0),
                    &["Files", "Settings"],
                    mode,
                    |s, tab| {
                        if let Some(i) = s.selected {
                            s.choose_entry(i);
                            s.go(if tab == 1 { MODEL_FORM } else { LIBRARY });
                        }
                    },
                    cx,
                )
                .child(
                    place(tabs[0], tabs[1], tabs[2], tabs[3])
                        .children(replay::watch("library-mode")),
                ),
            );
        }
        // A checkpoint slides vertically in list order. Its own tabs travel horizontally.
        let rank = selected
            .and_then(|i| order.iter().position(|v| *v == i))
            .unwrap_or(order.len());
        let slides = self
            .motion
            .panels(("checkpoint", self.filter), Axis::Vertical, rank);
        let details = slides.paint([right, 0., width, h], |slot| {
            let model = order.get(slot).copied();
            let title = model
                .map_or("Files", |i| self.library.entries[i].name.as_str())
                .to_owned();
            let heading = strong(
                [0., 0., label_w, m.control],
                title.clone(),
                m.heading,
                self.colors.ink,
            )
            .children(replay::watch("checkpoint-heading"))
            .id("current-model")
            .aria_label(title);
            let panels = self.motion.panels(
                ("checkpoint-view", model.unwrap_or(usize::MAX)),
                Axis::Horizontal,
                mode,
            );
            let surface = panels.paint([0., m.band, width, body_h], |tab| {
                let (content, full) = match model {
                    Some(i) if tab == 1 && self.library.entries[i].ready() => {
                        self.settings(MODEL_FORM, Some(i), width, win, cx)
                    }
                    Some(i) => self.inventory_details(i, width, cx),
                    None => (
                        text(
                            [0., 0., width, m.row],
                            "Try another search or choose All.",
                            m.body,
                            self.colors.sub,
                        ),
                        m.row,
                    ),
                };
                let key = model.map(|i| (i, tab));
                if tab != mode || slot != rank {
                    let offset = key
                        .and_then(|k| self.detail_offsets.get(&k))
                        .copied()
                        .unwrap_or_default();
                    return place(0., -offset, width, full).child(content);
                }
                self.model_form.layout(body_h, full);
                if let Some(key) = key {
                    self.detail_offsets
                        .insert(key, self.model_form.scroll.position());
                }
                self.model_form
                    .render(
                        [0., 0., width, body_h],
                        "library-detail",
                        self.d,
                        content,
                        |s| &mut s.model_form,
                        cx,
                    )
                    .when(self.model_form.scroll.position() > 0., |pane| {
                        pane.child(
                            self.appearance
                                .edge
                                .paint(
                                    [0., 0., width, m.edge_depth()],
                                    self.d.paper(),
                                    self.colors.rule_color,
                                    win.scale_factor(),
                                )
                                .children(replay::watch("form-edge")),
                        )
                    })
            });
            widgets::group().child(heading).child(surface)
        });
        page = page.child(details);
        page.child(popup)
    }
    /// Show running model details, initially selecting its state tree.
    pub fn show_model(&mut self, i: usize) {
        self.canvas = Default::default();
        self.model = i;
        self.experts = false;
        self.session = 0;
        self.invalidate_session();
        if self.page == SAVED {
            self.go(SAVED)
        } else {
            self.go(MODELS)
        }
    }
    /// Historical charts and request rows share the dashboard's data source.
    pub fn history_page(&self, w: f32, win: &Window, cx: &mut Context<Self>) -> (Div, f32) {
        let mut root = widgets::group().child(self.options(
            [
                0.,
                0.,
                (w - ui().margin).min(ui().dashboard_min()) / 2.,
                ui().control,
            ],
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
        let edge = m.margin;
        let panels = self
            .motion
            .panels("history-tabs", Axis::Horizontal, usize::from(self.logs));
        let controls =
            self.motion
                .panels("history-tools", Axis::Horizontal, usize::from(self.logs));
        let tool_width = ((w - m.margin) / 2.).min(m.editor_max());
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
                    let intervals = self
                        .live
                        .as_ref()
                        .and_then(|l| l.monitor.history.as_ref())
                        .map(|h| monitor::periods(h.windows))
                        .unwrap_or_else(|| vec![60., 300., 3600.]);
                    let labels = intervals
                        .into_iter()
                        .map(monitor::interval_label)
                        .collect::<Vec<_>>();
                    let width = (labels.len() as f32 * 2. * m.row).min(tool_width);
                    if labels.len() == 1 {
                        return right(
                            [0., 0., tool_width, m.control],
                            labels[0].clone(),
                            m.caption,
                            self.colors.sub,
                        );
                    }
                    self.options(
                        [tool_width - width, 0., width, m.control],
                        ("period", 0),
                        &labels.iter().map(String::as_str).collect::<Vec<_>>(),
                        self.period.min(labels.len() - 1),
                        |s, i| s.period = i,
                        cx,
                    )
                }
            }),
        );
        let rows = ui()
            .request_height
            .max(m.band + m.line + self.request_rows(true).len() as f32 * m.row + m.small);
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
                        [edge, m.margin, w - 2. * edge, m.control],
                        "Server log",
                        m.heading,
                        self.colors.ink,
                    ))
                    .child(self.log(
                        [edge, m.group_header, w - 2. * edge, log_h - m.group_header],
                        &query,
                    ));
            }
            let names = ["Decode", "GPU busy", "SSD read", "Draft", "Lookup"];
            let values = ["58.4 tok/s", "76%", "2.42 GB/s", "68.2%", "42%"];
            let width = w - 2. * edge;
            let period_count = 3;
            let charts = self.motion.panels(
                "history-chart",
                Axis::Horizontal,
                self.history * period_count + self.period,
            );
            let chart = self
                .card([0., 0., w, chart_h])
                .child(self.options(
                    [m.margin, m.margin, w - 2. * m.margin, m.control],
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
                                            ["tok/s", "%", "GB/s", "%", "%"][metric]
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
                        [edge, m.margin, width, m.control],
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
    pub fn models(
        &self,
        w: f32,
        available: f32,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> (Div, f32) {
        let offline = self.page == SAVED;
        if offline && self.saved.count() == 0 {
            return self.saved_status(w);
        }
        if !offline && (!self.running || self.active.is_empty()) {
            return (
                text(
                    [0., 0., w, ui().row],
                    "No active models. Enable a checkpoint in Library and restart the server.",
                    ui().body,
                    self.colors.sub,
                ),
                ui().inventory_row,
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
            if model >= self.tab_count() {
                return widgets::group();
            }
            let (view, h) = self.model_view(w, room, model, win, cx);
            if model == self.model {
                height = h
            }
            view
        }));
        (body, top + height)
    }
    /// Keep the model strip stationary while its content moves.
    fn model_view(
        &self,
        w: f32,
        room: f32,
        slot: usize,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> (Div, f32) {
        let model = self.model_source(slot);
        let mut content = widgets::group();
        if let Some(i) = model
            && self.library.entries[i].kind != "Chat"
        {
            #[cfg(feature = "snapshots")]
            let chosen = &self.library.entries[i];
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
        let m = ui();
        if model.is_some() {
            content = content.child(self.options(
                [0., 0., m.section_tabs(), m.control],
                ("mode", 0),
                &["States", "Experts"],
                usize::from(self.experts),
                |s, i| {
                    s.close_reader();
                    s.canvas = Default::default();
                    s.experts = i == 1
                },
                cx,
            ));
        } else if self.saved.needs_tokenizer(slot) || self.session_data.failed() {
            content = content.child(self.button(
                [0., 0., m.section_tabs(), m.control],
                ("read-with", slot),
                "Choose tokenizer…",
                false,
                Self::open_tokenizers,
                cx,
            ));
        } else {
            content = content.child(self.options(
                [0., 0., m.wide_action(), m.control],
                ("mode", 0),
                &["States"],
                0,
                |_, _| {},
                cx,
            ));
        }
        if self.canvas.reader_open && !self.experts && slot == self.model {
            let next = m.short_action();
            let field = (w - m.section_tabs() - 2. * m.gap - next).min(m.section_tabs());
            content = content
                .child(self.input(
                    [w - next - m.gap - field, 0., field, m.control],
                    self.find_text.clone(),
                    true,
                    None,
                    win,
                    cx,
                ))
                .child(self.button(
                    [w - next, 0., next, m.control],
                    ("find-next", slot),
                    "Find next",
                    false,
                    Self::find_next,
                    cx,
                ));
        }
        let top = m.band;
        let mode = usize::from(self.experts && model.is_some());
        let panes = self
            .motion
            .panels(("model-mode", slot), Axis::Horizontal, mode);
        let height = room - top;
        content = content.child(panes.paint([0., top, w, height], |kind| {
            if let Some(i) = model
                && kind == 1
            {
                self.expert_view(w, height, i, cx)
            } else {
                self.session_split(w, height, model, slot, cx)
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
            ("Phase", format!("{:?}", s.phase)),
            ("Time in phase", format!("{:.1} s", s.phase_seconds)),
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
            rows.push(("Generation", format!("{step} of {total} steps")));
            rows.push(("Generation time", format!("{elapsed:.1} s")));
        }
        if let Some(e) = &s.load_error {
            rows.push(("Load failed", e.clone()))
        }
        let height = 2. * m.band + (rows.len() + s.requests.len()) as f32 * m.row;
        let pad = m.margin;
        let inner = w - 2. * pad;
        let title_width = m.model_label().min(inner / 2.);
        let mut panel = self
            .card([0., 0., w, height])
            .children(replay::watch(if label == "Decision" {
                "decision"
            } else {
                "jobs"
            }))
            .child(strong(
                [pad, m.margin, title_width, m.control],
                label,
                m.heading,
                self.colors.ink,
            ))
            .child(
                self.typography
                    .literal(
                        [
                            pad + title_width + m.gap,
                            m.margin,
                            inner - title_width - m.gap,
                            m.control,
                        ],
                        served.id.clone(),
                        self.colors.sub,
                    )
                    .justify_end(),
            );
        let mut y = m.band;
        for (key, value) in rows {
            panel = panel
                .child(self.colors.rule(pad, y, inner))
                .child(self.pair([pad, y, inner, m.row], key, value));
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
            if matches!(job.status, eremite_core::view::status::Activity::Prefill) {
                let (done, total, progress) = monitor::prompt_progress(job);
                panel = panel
                    .child(readings(
                        [pad, y, inner, m.line],
                        [
                            caption(format!("#{}", job.id), self.colors.ink),
                            caption("Prefill", self.colors.sub),
                            caption(format!("{done} / {total} tokens"), self.colors.ink),
                        ],
                    ))
                    .child(self.bar(
                        [pad, y + m.line, inner, m.unit],
                        &[(progress, self.colors.ink)],
                    ));
            } else {
                panel = panel.child(readings(
                    [pad, y, inner, m.row],
                    [
                        caption(format!("#{}", job.id), self.colors.ink),
                        caption(format!("{:?}", job.status), self.colors.sub),
                        caption(
                            format!("{} prompt tokens", job.prompt_tokens),
                            self.colors.ink,
                        ),
                        caption(
                            format!("{} output tokens", job.generated_tokens),
                            self.colors.ink,
                        ),
                    ],
                ));
            }
            y += m.row;
        }
        (panel, room.max(height))
    }
}
