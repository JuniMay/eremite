//! One scrollable model strip and a searchable list of the same active models.
use super::*;
use eremite_gpui::list::{SelectList, scroll_thumb};

/// Keep a readable slot for each name. The controls at the end are only for overflow.
#[derive(Clone, Copy)]
pub(super) struct Rail {
    /// Visible strip width.
    pub width: f32,
    /// Distance between collapsed choices.
    pub pitch: f32,
    /// Extra space for the active name.
    extra: f32,
    /// Hidden width.
    pub max: f32,
    /// Previous, next and all-model controls.
    pub actions: [Rect; 3],
}
impl Rail {
    /// A single model name gets five row widths, the rest have compact icons.
    pub fn new(width: f32, count: usize, d: Design) -> Self {
        let m = ui();
        let preferred = d.outer() + m.content + m.gap;
        let label = m.model_label();
        let icons = count.saturating_sub(1) as f32;
        let needed = preferred * icons + label;
        let all = m.short_action();
        let all_left = width - all;
        let next = all_left - m.gap - m.control;
        let prev = next - m.gap - m.control;
        let width = if needed <= width {
            needed
        } else {
            prev - m.gap
        };
        // Distribute leftover space across complete pills at both endpoints.
        let available = width - label;
        let pitch = if needed > width {
            available / (available / preferred).floor().max(1.)
        } else {
            preferred
        };
        let extra = label + m.gap - pitch;
        let slot = |x| [x, 0., m.control, m.control];
        Self {
            width,
            pitch,
            extra,
            max: if needed > width {
                pitch * icons - available
            } else {
                0.
            },
            actions: [slot(prev), slot(next), [all_left, 0., all, m.control]],
        }
    }
    /// Bounds of the selected model after a transition.
    pub fn selected(self, index: usize) -> [f32; 2] {
        let x = self.pitch * index as f32;
        [x, x + self.pitch + self.extra - ui().gap]
    }
    /// Scroll just enough to reveal the expanded choice.
    fn reveal(self, index: usize, offset: f32) -> f32 {
        let [left, right] = self.selected(index);
        offset
            .clamp((right - self.width).max(0.).min(left), left)
            .min(self.max)
    }
    /// Keep the grip at least as wide as one action.
    pub fn thumb(self, position: f32) -> [f32; 2] {
        let length =
            (self.width * self.width / (self.width + self.max)).clamp(ui().control, self.width);
        [
            (self.width - length) * position / self.max.max(f32::EPSILON),
            length,
        ]
    }
}
/// The strip and picker share the active model index, with separate scrolling.
pub(super) struct ModelTabs {
    /// The optional stress preview adds named aliases only on the Models page.
    #[cfg(any(test, feature = "snapshots"))]
    pub samples: bool,
    /// Visible horizontal section.
    pub scroll: Wheel,
    /// Last selection, list length and available width, used to reveal a new choice once.
    previous: Option<(usize, usize, f32)>,
    /// True while the picker receives input.
    pub open: bool,
    /// Actual window bounds of the ranking control, including page scrolling.
    pub anchor: std::rc::Rc<std::cell::Cell<Rect>>,
    /// Local query, independent of the Library filter.
    pub query: Entity<TextField>,
    /// Filtered actions of the model settings tag picker.
    tags: Vec<cache_tag::TagChoice>,
    /// Return focus to the editable field when starting a new tag.
    edit_tag: Option<FocusHandle>,
    /// Indexes into the current list of models, folders or fonts.
    rows: Vec<usize>,
    /// Highlighted result for keyboard input.
    cursor: usize,
    /// Window position of the track.
    origin: f32,
    /// Current track and grip geometry.
    rail: Option<Rail>,
    /// Hovered choice and its center for the name tooltip.
    tip: std::cell::Cell<Option<(usize, f32)>>,
    /// Results viewport.
    pub results: Wheel,
    /// Number of complete visible result rows.
    visible: usize,
    /// Whether the search input needs initial focus.
    focus: bool,
}
impl ModelTabs {
    /// Filter the list in response to text edits.
    pub fn new(cx: &mut Context<Desktop>) -> Self {
        let query = cx.new(|cx| TextField::new("", "Search", cx));
        cx.observe(&query, |s, field, cx| {
            if s.tabs.open && matches!(s.page, MODELS | SAVED | APPEARANCE | MODEL_FORM) {
                s.filter_choices(&field.read(cx).edit.text);
                cx.notify();
            }
        })
        .detach();
        Self {
            query,
            tags: Vec::new(),
            edit_tag: None,
            #[cfg(any(test, feature = "snapshots"))]
            samples: false,
            open: false,
            rows: vec![],
            cursor: 0,
            scroll: Wheel::default(),
            results: Wheel::default(),
            visible: 0,
            focus: false,
            previous: None,
            anchor: Default::default(),
            origin: 0.,
            rail: None,
            tip: Default::default(),
        }
    }
    /// Center the current choice in a refreshed list, even after filtering.
    fn set_rows(&mut self, rows: Vec<usize>, selected: Option<usize>, row_height: f32) {
        self.cursor = rows
            .iter()
            .position(|&slot| Some(slot) == selected)
            .unwrap_or(0);
        self.rows = rows;
        self.results = Wheel::default();
        self.results
            .reveal(self.cursor.saturating_sub(self.visible / 2) as f32 * row_height);
    }
    /// Record the trigger in window coordinates, including any scrolling offset.
    pub(super) fn measure_anchor(&self) -> impl IntoElement + use<> {
        let anchor = self.anchor.clone();
        gpui::canvas(
            |_, _, _| (),
            move |b, _, _, _| {
                anchor.set([
                    b.left().as_f32(),
                    b.top().as_f32(),
                    b.size.width.as_f32(),
                    b.size.height.as_f32(),
                ])
            },
        )
        .absolute()
        .inset_0()
    }
    /// Reposition the highlight on selection without pulling back a manual scroll.
    pub fn advance(
        &mut self,
        frame: Frame,
        count: usize,
        model: usize,
        d: Design,
        dt: f32,
        now: Instant,
    ) -> bool {
        let rail = Rail::new(frame.w, count, d);
        self.origin = frame.x;
        if rail.max == 0. && self.rail.is_some_and(|previous| previous.max > 0.) {
            self.open = false
        }
        self.rail = Some(rail);
        let key = (model, count, frame.w);
        if self.previous != Some(key) {
            self.scroll
                .reveal(rail.reveal(model, self.scroll.position()));
            self.previous = Some(key);
        }

        self.scroll.advance((0., rail.max), dt, d, now) | self.advance_results(frame, d, dt, now)
    }
    /// Apply the same reveal, scrolling and clipping to both model lists.
    pub fn advance_results(&mut self, frame: Frame, d: Design, dt: f32, now: Instant) -> bool {
        // Leave room for search and one page row below the list.
        self.visible = ui().visible_choices(frame.h, d.list_row());
        let max = self.rows.len().saturating_sub(self.visible) as f32 * d.list_row();
        self.results.advance((0., max), dt, d, now)
    }
    /// Start a drag. A click outside the grip centers it on the pointer.
    fn grab(&mut self, x: f32) {
        let Some(rail) = self.rail else { return };
        let [left, length] = rail.thumb(self.scroll.position());
        let local = x - self.origin;
        self.scroll.drag = Some(if (left..=left + length).contains(&local) {
            local - left
        } else {
            length / 2.
        });
        self.pan(x);
    }
    /// Map grip travel to the full horizontal range.
    pub fn pan(&mut self, x: f32) -> bool {
        let (Some(rail), Some(anchor)) = (self.rail, self.scroll.drag) else {
            return false;
        };
        let travel = rail.width - rail.thumb(0.)[1];
        if travel <= 0. {
            return false;
        }
        self.scroll.axis = eremite_gpui::motion::Spring::at(
            ((x - self.origin - anchor) / travel).clamp(0., 1.) * rail.max,
        );
        true
    }
    /// Move the captured scrollbar with the pointer.
    pub fn drag(&mut self, y: f32, d: Design) -> bool {
        let Some(anchor) = self.results.drag else {
            return false;
        };
        let h = self.visible as f32 * d.list_row();
        let (travel, _) = scroll_thumb(h, d.list_row(), self.rows.len());
        if travel > 0. {
            self.results.axis = eremite_gpui::motion::Spring::at(
                ((y - anchor) / travel).clamp(0., 1.) * self.results.max,
            );
        }
        true
    }
}
impl Desktop {
    /// The stress preview shares the first active workload without changing the inventory.
    pub fn tab_count(&self) -> usize {
        if self.page == SAVED {
            return self.saved.count();
        }
        #[cfg(any(test, feature = "snapshots"))]
        if self.tabs.samples && !self.active.is_empty() {
            return self.active.len() + simulation::samples().sample_tabs;
        }
        self.active.len()
    }
    /// Keep every simulated tab bound to a real active example.
    pub fn model_source(&self, slot: usize) -> Option<usize> {
        if self.page == SAVED || slot >= self.tab_count() {
            return None;
        }
        self.active
            .get(slot)
            .or_else(|| self.active.first())
            .copied()
    }
    /// A simulated alias stays distinct in the strip and in search results.
    fn tab_name(&self, slot: usize) -> String {
        if self.page == SAVED {
            return self.saved.label(slot);
        }
        match self.active.get(slot) {
            Some(&i) => self.runtime_name(i),
            None => format!("Sample model {:02}", slot + 1 - self.active.len()),
        }
    }
    /// Match the displayed alias and the original checkpoint name.
    fn filter_choices(&mut self, query: &str) {
        if self.page == MODEL_FORM {
            let (tags, selected) = self.tag_options(query);
            self.tabs.tags = tags;
            self.tabs.set_rows(
                (0..self.tabs.tags.len()).collect(),
                selected,
                self.d.list_row(),
            );
            return;
        }
        let query = query.trim().to_lowercase();
        let (rows, selected) = if self.page == SAVED && self.saved.choosing {
            let rows = self
                .library
                .installed()
                .filter_map(|(i, m)| {
                    (m.kind == "Chat" && m.name.to_lowercase().contains(&query)).then_some(i)
                })
                .collect();
            let selected = self.saved.chosen_folder(self.model).and_then(|path| {
                self.library
                    .installed()
                    .find(|(_, m)| self.library.root.join(&m.dir) == path)
                    .map(|(index, _)| index)
            });
            (rows, selected)
        } else if self.page == APPEARANCE {
            let names = self.typography.names();
            let selected = self.typography.name(self.typography.role);
            let rows = names
                .iter()
                .enumerate()
                .filter_map(|(i, name)| name.to_lowercase().contains(&query).then_some(i))
                .collect();
            (rows, names.iter().position(|name| name == selected))
        } else {
            let rows = (0..self.tab_count())
                .filter(|&i| {
                    self.tab_name(i).to_lowercase().contains(&query)
                        || self.page != SAVED
                            && self.active.get(i).is_some_and(|&id| {
                                self.library.entries[id]
                                    .name
                                    .to_lowercase()
                                    .contains(&query)
                            })
                })
                .collect();
            (rows, Some(self.model))
        };
        self.tabs.set_rows(rows, selected, self.d.list_row());
    }
    /// Open a tag menu only for the visible checkpoint, never for a departing pane.
    pub(super) fn open_tags(&mut self, index: usize, cx: &mut Context<Self>) {
        if self.page == MODEL_FORM && self.configured == Some(index) {
            self.open_choices(cx);
        }
    }
    /// Apply a selection to the draft. Only Save persists the change.
    fn choose_tag(&mut self, index: usize, cx: &mut Context<Self>) {
        use cache_tag::TagChoice;
        let Some(model) = self.configured else {
            return;
        };
        let tag = match self.tabs.tags.get(index) {
            Some(TagChoice::Automatic) => String::new(),
            Some(TagChoice::Existing(g)) => g.name.clone(),
            Some(TagChoice::Create(text)) if !text.is_empty() => text.clone(),
            Some(TagChoice::Create(_)) => {
                let key = self.scope(MODEL_FORM) + "state_tag";
                if let Some(field) = self.forms.fields.get(&key) {
                    self.tabs.edit_tag = Some(field.focus_handle(cx));
                    field.update(cx, |v, cx| {
                        v.edit.move_to(0);
                        v.edit.select_to(v.edit.text.len());
                        cx.notify();
                    });
                }
                return;
            }
            None => return,
        };
        self.set_cache_tag(model, &tag);
    }

    /// Clear the last query and focus the search field after it is attached.
    pub fn open_fonts(&mut self, role: FontRole, cx: &mut Context<Self>) {
        self.typography.role = role;
        self.open_choices(cx);
    }
    /// Open a filtered choice list at its current selection.
    pub(super) fn open_tokenizers(&mut self, cx: &mut Context<Self>) {
        self.saved.choosing = true;
        self.open_choices(cx);
    }
    /// Use the same searchable list for model tabs and installed tokenizers.
    fn open_choices(&mut self, cx: &mut Context<Self>) {
        self.tabs.open = true;
        self.tabs.focus = true;
        self.tabs.query.update(cx, |q, cx| q.set("", cx));
        self.filter_choices("");
    }
    /// A download destination is always one of the configured directories.
    pub(super) fn open_destinations(&mut self) {
        let folders = &self.library.folders;
        let selected = folders.iter().position(|p| *p == self.library.root);
        self.open_list((0..folders.len()).collect(), selected);
    }
    /// Ranker rows use inventory indices and the IDs configured for the next start.
    pub fn open_decisions(&mut self) {
        let rows: Vec<_> = (0..self.library.entries.len())
            .filter(|&i| self.eligible_decision(i))
            .collect();
        self.open_list(rows, self.ranking_selection());
    }
    /// Open a bounded choice list with the current item in view.
    fn open_list(&mut self, rows: Vec<usize>, selected: Option<usize>) {
        self.tabs.set_rows(rows, selected, self.d.list_row());
        self.tabs.focus = false;
        self.tabs.open = true;
    }
    /// Number of items after eligibility checks or filtering.
    #[cfg(feature = "snapshots")]
    pub fn result_count(&self) -> usize {
        self.tabs.rows.len()
    }
    /// Commit one filtered choice to its original model, folder or font.
    fn choose_result(&mut self, row: usize, cx: &mut Context<Self>) {
        let Some(&index) = self.tabs.rows.get(row) else {
            return;
        };
        self.tabs.open = false;
        match self.page {
            LIBRARY => {
                if let Some(path) = self.library.folders.get(index) {
                    self.select_destination(path.clone(), cx);
                }
            }
            APPEARANCE => {
                self.typography.select(index);
                self.save_appearance();
            }
            TOOLS => self.rank_with(Some(index)),
            MODEL_FORM => self.choose_tag(index, cx),
            SAVED if self.saved.choosing => self.choose_tokenizer(index, cx),
            _ => self.show_model(index),
        }
    }
    /// The search field retains normal editing keys. Arrow keys move through results.
    pub fn picker_key(&mut self, key: &str, cx: &mut Context<Self>) -> bool {
        match key {
            "escape" => self.tabs.open = false,
            "enter" => self.choose_result(self.tabs.cursor, cx),
            "up" | "down" => {
                let t = &mut self.tabs;
                let last = t.rows.len().saturating_sub(1);
                t.cursor = if key == "down" {
                    (t.cursor + 1).min(last)
                } else {
                    t.cursor.saturating_sub(1)
                };
                let row = self.d.list_row();
                let base = t.cursor.saturating_add(1).saturating_sub(t.visible);
                t.results.reveal(
                    t.results
                        .position()
                        .clamp(base as f32 * row, t.cursor as f32 * row),
                )
            }
            _ => return false,
        }
        true
    }
    /// One clipped track. Previous and next always refer to the selected model.
    pub(super) fn model_tabs(&self, w: f32, cx: &Context<Self>) -> Div {
        let m = ui();
        let count = self.tab_count();
        let rail = Rail::new(w, count, self.d);
        let width = rail.width;
        let offset = self.tabs.scroll.position();
        let mut viewport = place(0., 0., width, m.control)
            .id("model-strip")
            .overflow_hidden()
            .on_key_down(cx.listener(move |s, event: &KeyDownEvent, _, cx| {
                let index = match event.keystroke.key.as_str() {
                    "left" => s.model.saturating_sub(1),
                    "right" => (s.model + 1).min(count - 1),
                    "home" => 0,
                    "end" => count - 1,
                    _ => return,
                };
                s.show_model(index);
                cx.stop_propagation();
                cx.notify()
            }));
        if rail.max > 0. {
            viewport = viewport.on_scroll(cx.listener(move |s, e: &ScrollEvent, _, cx| {
                let delta = e.delta.pixel_delta(px(rail.selected(0)[1] + m.gap));
                let dir = if delta.x.abs() > delta.y.abs() {
                    delta.x
                } else {
                    delta.y
                };
                s.tabs.scroll.bump(
                    -dir.as_f32(),
                    matches!(e.delta, gpui::ScrollDelta::Pixels(_)),
                    s.d,
                );
                cx.stop_propagation();
                cx.notify()
            }));
        }
        // Normalize interrupted transitions so the line never changes length.
        let weights: Vec<_> = (0..count)
            .map(|i| {
                self.motion
                    .disclosure(("tab-width", i), self.model == i)
                    .fraction
            })
            .collect();
        let sum = weights.iter().sum::<f32>().max(f32::EPSILON);
        let mut x = -offset;
        self.tabs.tip.set(None);
        for (i, weight) in weights.into_iter().enumerate() {
            let selected = weight / sum;
            let span = rail.pitch - m.gap + rail.extra * selected;
            let left = x;
            x += span + m.gap;
            if left + span <= 0. || left >= width {
                continue;
            }
            let name = self.tab_name(i);
            let key = ("model-tab", i);
            let feel = self.cues.feel(key);
            let rect = [left, 0., span, m.control];
            let resting = blend(
                self.d.paper(),
                self.colors.ink,
                self.d.ratio(eremite_gpui::Param::Hover) * (1. + feel.hover + feel.pressure),
            );
            let fill = blend(resting, self.colors.ink, selected);
            let ink = blend(self.colors.sub, self.d.paper(), selected);
            let mut face = self.paint.wash(rect, m.control / 2., fill, 1.);
            let center = (rail.pitch - m.gap) / 2. - m.unit * selected;
            let kind = if self.page == SAVED {
                "Chat"
            } else if i >= self.active.len() {
                "Sample"
            } else {
                self.library.entries[self.active[i]].kind.as_str()
            };
            let symbol = match kind {
                "Image" => "Image",
                "Video" => "Video",
                "Audio" => "Audio",
                "Decision" => "Decision",
                _ => "Chat",
            };
            let y = m.control / 2. + self.d.press_offset(m.control, feel.pressure);
            if kind == "Sample" && selected < 1. {
                face = face.child(
                    strong(
                        [0., 0., rail.pitch - m.gap, m.control],
                        format!("{:02}", i + 1 - self.active.len()),
                        m.caption,
                        ink,
                    )
                    .justify_center()
                    .opacity(1. - selected),
                );
            }
            face = face.child(
                icon(symbol, center, y, m.symbol, ink).opacity(if kind == "Sample" {
                    selected
                } else {
                    1.
                }),
            );
            if selected > 0. {
                let start = center + m.symbol / 2. + m.gap;
                face = face.child(
                    strong(
                        [start, 0., span - start - m.small, m.control],
                        name.clone(),
                        m.body,
                        ink,
                    )
                    .opacity(selected),
                );
            }
            if self.cues.hot(key) || (feel.hover > 0. && self.tabs.tip.get().is_none()) {
                self.tabs.tip.set(Some((i, left + span / 2.)))
            }
            viewport = viewport.child(
                self.hit(face, key, name, move |s, _| s.show_model(i), cx)
                    .role(gpui::Role::Tab)
                    .aria_selected(i == self.model),
            );
        }
        let mut out = widgets::group().child(viewport);
        if rail.max > 0. {
            let [grip, length] = rail.thumb(offset);
            // Keep the hit area between the strips, even once its paint has faded.
            let opacity = self
                .tabs
                .scroll
                .thumb
                .value
                .max(self.cues.values("tab-scrollbar").0)
                .clamp(0., 1.);
            let bar = place(0., m.control, width, m.band - m.control)
                .id("tab-scrollbar")
                .aria_label("Scroll models")
                .child(self.paint.wash(
                    [0., m.unit, width, m.unit],
                    m.unit / 2.,
                    self.colors.rule_color,
                    opacity,
                ))
                .child(self.paint.wash(
                    [grip, m.unit, length, m.unit],
                    m.unit / 2.,
                    self.colors.faint,
                    opacity,
                ))
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|s, e: &MouseDownEvent, _, cx| {
                        s.tabs.grab(e.position.x.as_f32());
                        cx.stop_propagation();
                        cx.notify()
                    }),
                );
            out = out.child(eremite_gpui::motion::feedback(
                bar,
                "tab-scrollbar",
                |s| &mut s.cues,
                cx,
            ));
            for (i, label) in ["‹", "›"].into_iter().enumerate() {
                let rect = rail.actions[i];
                let target = if i == 0 {
                    self.model.checked_sub(1)
                } else {
                    (self.model + 1 < count).then_some(self.model + 1)
                };
                let title = if i == 0 {
                    "Previous model"
                } else {
                    "Next model"
                };
                let key = ("step-model", i);
                let face =
                    widgets::button(&self.paint, self.d, rect, label, false, self.cues.feel(key));
                out = if let Some(index) = target {
                    out.child(self.hit(face, key, title, move |s, _| s.show_model(index), cx))
                } else {
                    out.child(
                        face.opacity(SECONDARY_ALPHA)
                            .id(key)
                            .aria_label(title)
                            .aria_description("Unavailable"),
                    )
                };
            }
            out = out.child(self.button(
                rail.actions[2],
                ("choose-model", 0),
                &format!("All ({count})"),
                false,
                |s, cx| {
                    s.saved.choosing = false;
                    s.open_choices(cx)
                },
                cx,
            ));
        }
        out
    }
    /// A searchable overlay anchored to the all-models button.
    pub fn model_picker(&mut self, f: Frame, w: &mut Window, cx: &mut Context<Self>) -> Div {
        if let Some(focus) = self.tabs.edit_tag.take()
            && self.page == MODEL_FORM
        {
            w.focus(&focus, cx);
        }
        let visible = self.motion.disclosure("models-list", self.tabs.open);
        if visible.fraction <= 0. {
            if matches!(self.page, MODELS | SAVED)
                && !self.tabs.open
                && let Some((i, x)) = self.tabs.tip.get()
                && i < self.tab_count()
            {
                let alpha = self.cues.values(("model-tab", i)).0;
                let label = self.tab_name(i);
                let start = x - self.typography.literal_width(w, &label) / 2. - ui().small;
                return self
                    .tooltip(
                        "",
                        &label,
                        [f.x + start, f.y + ui().control + ui().small],
                        alpha,
                        w,
                    )
                    .children(replay::watch("model-name"));
            }
            return widgets::group();
        }
        let m = ui();
        if self.tabs.focus && self.tabs.open {
            self.tabs.focus = false;
            let field = self.tabs.query.clone();
            cx.on_next_frame(w, move |s, w, cx| {
                if s.tabs.open {
                    w.focus(&field.focus_handle(cx), cx)
                }
            });
        }
        let names = self
            .tabs
            .rows
            .iter()
            .map(|&i| match self.page {
                LIBRARY => self
                    .library
                    .folders
                    .get(i)
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                APPEARANCE => self.typography.names().get(i).cloned().unwrap_or_default(),
                MODEL_FORM => self.tabs.tags.get(i).map(|t| t.title()).unwrap_or_default(),
                TOOLS if i < self.library.entries.len() => self.configured_name(i),
                SAVED if self.saved.choosing => self
                    .library
                    .entries
                    .get(i)
                    .map(|m| m.name.clone())
                    .unwrap_or_default(),
                _ => self.tab_name(i),
            })
            .collect::<Vec<_>>();
        let pad = m.margin;
        let searchable = matches!(self.page, MODELS | SAVED | APPEARANCE | MODEL_FORM);
        let chooser = self.page == SAVED && self.saved.choosing;
        let anchored = !matches!(self.page, MODELS | SAVED);
        let [anchor_x, anchor_y, anchor_w, anchor_h] = self.tabs.anchor.get();
        let width = if self.page == MODEL_FORM {
            anchor_w.max(m.popup_width()).min(f.w)
        } else if anchored {
            anchor_w
        } else {
            m.popup_width().min(f.w)
        };
        let left = if chooser {
            f.x
        } else if anchored {
            (anchor_x + anchor_w - width).clamp(f.x, (f.x + f.w - width).max(f.x))
        } else {
            f.x + f.w - width
        };
        let height = self.tabs.visible.min(names.len().max(1)) as f32 * self.d.list_row();
        let body_top = if !searchable {
            pad
        } else {
            pad + m.control + m.small
        };
        let full = height + pad + body_top;
        let top = if chooser {
            f.y + 2. * m.band
        } else if anchored {
            (anchor_y + anchor_h + m.gap).clamp(f.y, (f.content_bottom() - full - pad).max(f.y))
        } else {
            f.y + m.band
        };
        let mut panel = self.card([0., 0., width, full]);
        if searchable {
            panel = panel.child(self.input(
                [pad, pad, width - 2. * pad, m.control],
                self.tabs.query.clone(),
                true,
                None,
                w,
                cx,
            ));
        }
        let bounds = [pad, body_top, width - 2. * pad, height];
        if names.is_empty() {
            panel = panel.child(text(
                bounds,
                match self.page {
                    LIBRARY => "Add a model folder",
                    TOOLS => "Enable a decision model in Library",
                    MODEL_FORM => "Enter a shorter tag",
                    APPEARANCE => "No matching fonts",
                    _ => "No matching models",
                },
                m.body,
                self.colors.sub,
            ));
        } else {
            let list = SelectList {
                id: "model-result",
                bounds,
                window_top: top + body_top,
                items: &names,
                selected: self.tabs.cursor,
                position: self
                    .motion
                    .selection("model-result", self.tabs.cursor as f32),
                design: self.d,
                scroll: &self.tabs.results,
                paint: &self.paint,
                cues: &self.cues,
            };
            panel = panel.child(list.render_with(
                |s| &mut s.tabs.results,
                |s| &mut s.cues,
                |s, i, cx| {
                    s.choose_result(i, cx);
                    cx.notify()
                },
                |row, name, node| {
                    if self.page == MODEL_FORM
                        && let Some(item) = self.tabs.tags.get(self.tabs.rows[row])
                    {
                        return item.row(
                            node,
                            name,
                            &self.typography,
                            self.is_current_tag(item),
                            self.colors.sub,
                        );
                    }
                    let label = div().min_w_0().truncate().child(name.to_owned());
                    node.child(if matches!(self.page, LIBRARY | TOOLS | SAVED | MODELS) {
                        self.typography.technical(label).text_size(px(m.caption))
                    } else {
                        label
                    })
                },
                cx,
            ));
        }
        let panel = panel.when(self.page == MODEL_FORM, |p| {
            p.children(replay::watch("tag-menu"))
        });
        let popup = visible
            .clip([left, top, width, full], panel)
            .id("models-picker")
            .opacity(visible.fraction);
        widgets::group().child(eremite_gpui::menu::dismissible(
            popup,
            self.tabs.open,
            |s, _| s.tabs.open = false,
            cx,
        ))
    }
}
/// The selected tab stays reachable with long lists at both sizes.
#[test]
fn selection_stays_in_one_row() {
    let d = design();
    for [width, height] in [data().minimum, data().compact, data().window] {
        let frame = Frame::new(width, height, false);
        for count in [1, 3, 7, 51, 500] {
            let rail = Rail::new(frame.w, count, d);
            for i in [0, count / 2, count - 1] {
                let pos = rail.reveal(i, rail.max / 2.).clamp(0., rail.max);
                let [x, end] = rail.selected(i);
                assert!(x - pos >= -0.01 && end - pos <= rail.width + 0.01);
            }
        }
    }
}

/// Large tab offsets must settle and let the window go idle.
#[test]
fn far_tab_becomes_idle() {
    let d = design();
    let rail = Rail::new(810., 201, d);
    let mut scroll = Wheel::default();
    let start = Instant::now();
    scroll.seek(rail.reveal(200, 0.));
    for i in 1..=240 {
        scroll.advance(
            (0., rail.max),
            1. / 120.,
            d,
            start + std::time::Duration::from_secs_f32(i as f32 / 120.),
        );
    }
    assert!(
        !scroll.axis.moving(),
        "after two seconds {}/{}",
        scroll.position(),
        rail.max
    );
}
