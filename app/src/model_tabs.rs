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
        let preferred = d.outer() + m.inset + m.gap;
        let label = 5. * m.row;
        let icons = count.saturating_sub(1) as f32;
        let needed = preferred * icons + label;
        let all = 3. * m.control;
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
    /// Model indices in the filtered list, in display order.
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
        let query = cx.new(|cx| TextField::new("", "Find a running model", cx));
        cx.observe(&query, |s, field, cx| {
            if s.tabs.open && s.page == 3 {
                s.filter_models(&field.read(cx).edit.text);
                cx.notify();
            }
        })
        .detach();
        Self {
            query,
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
        self.rail = Some(rail);
        let key = (model, count, frame.w);
        if self.previous != Some(key) {
            self.scroll
                .reveal(rail.reveal(model, self.scroll.position()));
            self.previous = Some(key);
        }
        if rail.max == 0. {
            self.open = false
        }
        self.scroll.advance((0., rail.max), dt, d, now) | self.advance_results(frame, d, dt, now)
    }
    /// Apply the same reveal, scrolling and clipping to both model lists.
    pub fn advance_results(&mut self, frame: Frame, d: Design, dt: f32, now: Instant) -> bool {
        // Leave room for search and one page row below the list.
        let available = (frame.h - 3. * ui().band) / d.list_row();
        self.visible = (available.floor() as usize).clamp(1, 8);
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
        self.active.len()
            + if self.tabs.samples && !self.active.is_empty() {
                data().sample_tabs
            } else {
                0
            }
    }
    /// Keep every simulated tab bound to a real active example.
    pub fn model_source(&self, slot: usize) -> Option<usize> {
        if slot >= self.tab_count() {
            return None;
        }
        self.active
            .get(slot)
            .or_else(|| self.active.first())
            .copied()
    }
    /// A simulated alias stays distinct in the strip and in search results.
    fn tab_name(&self, slot: usize) -> String {
        match self.active.get(slot) {
            Some(&i) => self.runtime_name(i),
            None => format!("Sample model {:02}", slot + 1 - self.active.len()),
        }
    }
    /// Match the displayed alias and the original checkpoint name.
    fn filter_models(&mut self, query: &str) {
        let query = query.trim().to_lowercase();
        let rows = (0..self.tab_count())
            .filter(|&i| {
                self.tab_name(i).to_lowercase().contains(&query)
                    || self.active.get(i).is_some_and(|&id| {
                        self.library.entries[id]
                            .name
                            .to_lowercase()
                            .contains(&query)
                    })
            })
            .collect::<Vec<_>>();
        self.tabs.cursor = rows.iter().position(|&i| i == self.model).unwrap_or(0);
        self.tabs.results = Wheel::default();
        self.tabs.results.reveal(
            self.tabs.cursor.saturating_sub(self.tabs.visible / 2) as f32 * self.d.list_row(),
        );
        self.tabs.rows = rows;
    }
    /// Clear the last query and focus the search field after it is attached.
    fn open_models(&mut self, cx: &mut Context<Self>) {
        self.tabs.open = true;
        self.tabs.focus = true;
        self.tabs.query.update(cx, |q, cx| q.set("", cx));
        self.filter_models("");
    }
    /// The ranking list uses real running entries only, never demonstration aliases.
    pub fn open_decisions(&mut self) {
        let rows: Vec<_> = (0..self.active.len())
            .filter(|&i| self.eligible_decision(i))
            .collect();
        let selected = self.ranking_selection();
        self.tabs.cursor = rows.iter().position(|&i| Some(i) == selected).unwrap_or(0);
        self.tabs.focus = false;
        self.tabs.open = true;
        self.tabs.results = Wheel::default();
        self.tabs.results.reveal(
            self.tabs.cursor.saturating_sub(self.tabs.visible / 2) as f32 * self.d.list_row(),
        );
        self.tabs.rows = rows;
    }
    /// Number of items after eligibility checks or filtering.
    #[cfg(feature = "snapshots")]
    pub fn result_count(&self) -> usize {
        self.tabs.rows.len()
    }
    /// Resolve the visible result back to the model, even after filtering.
    fn choose_result(&mut self, row: usize) {
        if let Some(&model) = self.tabs.rows.get(row) {
            if self.page == 7 {
                self.rank_with(Some(model))
            } else {
                self.show_model(model)
            }
        }
    }
    /// The search field retains normal editing keys. Arrow keys move through results.
    pub fn picker_key(&mut self, key: &str) -> bool {
        match key {
            "escape" => self.tabs.open = false,
            "enter" => self.choose_result(self.tabs.cursor),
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
            let kind = if i >= self.active.len() {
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
                .aria_label("Scroll running models")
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
                        face.opacity(0.4)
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
                |s, cx| s.open_models(cx),
                cx,
            ));
        }
        out
    }
    /// A searchable overlay anchored to the all-models button.
    pub fn model_picker(&mut self, f: Frame, w: &mut Window, cx: &mut Context<Self>) -> Div {
        let visible = self.motion.disclosure("models-list", self.tabs.open);
        if visible.fraction <= 0. {
            if self.page == 3
                && self.running
                && !self.tabs.open
                && let Some((i, x)) = self.tabs.tip.get()
                && i < self.tab_count()
            {
                let alpha = self.cues.values(("model-tab", i)).0;
                let label = self.tab_name(i);
                let start =
                    x - text_width(w, &label, ui().caption, FontWeight::NORMAL) / 2. - ui().small;
                return self
                    .tooltip(
                        label,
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
            .map(|&i| self.tab_name(i))
            .collect::<Vec<_>>();
        let pad = m.small;
        let ranking = self.page == 7;
        let [anchor_x, anchor_y, anchor_w, anchor_h] = self.tabs.anchor.get();
        let width = if ranking {
            anchor_w
        } else {
            (m.row * 10.).min(f.w)
        };
        let left = if ranking { anchor_x } else { f.x + f.w - width };
        let height = self.tabs.visible.min(names.len().max(1)) as f32 * self.d.list_row();
        let body_top = if ranking { pad } else { m.band };
        let full = height + pad + body_top;
        let top = if ranking {
            (anchor_y + anchor_h + m.gap).clamp(f.y, (f.height - full - pad).max(f.y))
        } else {
            f.y + m.band
        };
        let mut panel = self.framed(
            [0., 0., width, full],
            if ranking { Rim::Row } else { Rim::Well },
            Rim::Row,
        );
        if !ranking {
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
                if ranking {
                    "No serving decision model"
                } else {
                    "No matching models"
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
            panel = panel.child(list.render(
                |s| &mut s.tabs.results,
                |s| &mut s.cues,
                |s, i, cx| {
                    s.choose_result(i);
                    cx.notify()
                },
                cx,
            ));
        }
        let backdrop = widgets::group()
            .id("models-dismiss")
            .occlude()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, _, _, cx| {
                    s.tabs.open = false;
                    cx.stop_propagation();
                    cx.notify()
                }),
            );
        widgets::group().child(backdrop).child(
            visible
                .clip([left, top, width, full], panel)
                .id("models-picker")
                .occlude()
                .opacity(visible.fraction),
        )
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
