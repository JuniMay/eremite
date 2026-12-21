//! Navigation rail, window header and persistent actions.
use super::*;
impl Desktop {
    /// All three footer actions use the same positions for drawing and hover hints.
    fn footer(&self, f: Frame, cx: &Context<Self>) -> Div {
        let m = ui();
        let [settings, appearance, status] = f.footer();
        let page = usize::from(self.page >= SETTINGS);
        let transition = self
            .motion
            .panels("rail-footer", Axis::Horizontal, page)
            .with_gap(0.);
        let [x, y, side, _] = settings;
        let center = side / 2.;
        let pad = (self.d.outer() - side) / 2.;
        let mut col = widgets::group().child(transition.paint(
            [x - pad, y - pad, side + 2. * pad, side + 2. * pad],
            |group| {
                let back = group == 1;
                let key = ("settings", 0);
                let r = [pad, pad, side, side];
                let button = self
                    .footer_icon(r, key, if back { "Back" } else { "Settings" }, 1.)
                    .children(replay::watch(if back { "go-back" } else { "go-settings" }));
                widgets::group().child(self.hit(
                    self.shell_target(r, button),
                    key,
                    if back { "Back to server" } else { "Settings" },
                    move |s, _| s.go(if back { s.previous } else { SETTINGS }),
                    cx,
                ))
            },
        ));
        let key = ("appearance-toggle", 0);
        let phase = self.d.dark_mix;
        let icon = self
            .footer_icon(
                appearance,
                key,
                if phase < 0.5 { "Light" } else { "Dark" },
                (2. * phase - 1.).abs(),
            )
            .children(replay::watch("theme-action"));
        col = col.child(
            self.hit(
                self.shell_target(appearance, icon),
                key,
                self.appearance_action(),
                |s, cx| {
                    s.d.backdrop = usize::from(!s.d.dark());
                    sync_appearance(cx, s.d.dark());
                },
                cx,
            )
            .aria_toggled(if self.d.dark() {
                gpui::Toggled::True
            } else {
                gpui::Toggled::False
            }),
        );

        let [x, y, w, h] = status;
        let ink = if self.running {
            self.colors.on
        } else {
            self.colors.faint
        };
        let dot = place(x, y, w, h)
            .child(dot(center, center, m.small, ink))
            .children(replay::watch("status-dot"));
        let key = ("service", 0usize);
        let target = self
            .shell_target(status, dot)
            .id(key)
            .aria_label(self.service_label());
        col.child(eremite_gpui::motion::feedback(
            target,
            key,
            |s| &mut s.cues,
            cx,
        ))
    }
    /// Use a quiet hover surface for both footer buttons.
    fn footer_icon(&self, rect: Rect, key: Id, name: &'static str, visibility: f32) -> Div {
        let [x, y, w, h] = rect;
        let feel = self.cues.feel(key);
        let cy = h / 2. + self.d.press_offset(h, feel.pressure);
        let size = ui().symbol * (0.5 + 0.5 * visibility);
        place(x, y, w, h)
            .child(self.paint.wash(
                [0., 0., w, h],
                self.d.button_radius(h),
                self.colors.ink,
                feel.hover.max(feel.pressure) * self.d.ratio(eremite_gpui::Param::Hover),
            ))
            .child(icon(name, w / 2., cy, size, self.colors.sub).opacity(visibility))
    }
    /// Describe what clicking the appearance button will do.
    fn appearance_action(&self) -> &'static str {
        if self.d.dark() {
            "Switch to light mode"
        } else {
            "Switch to dark mode"
        }
    }
    /// Include both state and endpoint when the status indicator is inspected.
    fn service_label(&self) -> String {
        if let Some(l) = &self.live {
            return format!("{}  {}", l.label(), l.address());
        }
        let state = if self.running { "Serving" } else { "Stopped" };
        format!("{state}  {}", self.forms.address())
    }
    /// Keep the footer compact and display one label at a time.
    pub(super) fn footer_tip(&self, f: Frame, w: &Window) -> Div {
        let targets = ["settings", "appearance-toggle", "service"];
        let alpha = targets.map(|id| self.cues.values((id, 0usize)).0);
        let Some(i) = (0..targets.len())
            .filter(|&i| alpha[i] > 0.)
            .max_by(|&a, &b| alpha[a].total_cmp(&alpha[b]))
        else {
            return widgets::group();
        };
        let label = match targets[i] {
            "settings" if self.page >= SETTINGS => "Back to server".into(),
            "settings" => "Settings".into(),
            "appearance-toggle" => self.appearance_action().into(),
            _ => self.service_label(),
        };
        let [_, y, _, _] = f.footer()[i];
        let origin = if f.compact == 0. && targets[i] != "service" {
            [ui().margin, y - ui().control - ui().gap]
        } else {
            [f.side + ui().gap, y]
        };
        self.tooltip(label, origin, alpha[i], w)
            .children(replay::watch(if targets[i] == "service" {
                "service-address"
            } else {
                "footer-tip"
            }))
    }
    /// Measure the actual text before painting its continuous background.
    pub(super) fn tooltip(
        &self,
        value: String,
        [left, top]: [f32; 2],
        alpha: f32,
        w: &Window,
    ) -> Div {
        let m = ui();
        let screen = w.viewport_size().width.as_f32();
        let width = (text_width(w, &value, m.caption, FontWeight::NORMAL) + 2. * m.small)
            .min(screen - 2. * m.small);
        let left = left.min(screen - width - m.small).max(m.small);
        self.paint
            .wash(
                [left, top, width, m.control],
                self.d.radius(m.control),
                self.colors.ink,
                1.,
            )
            .child(text(
                [m.small, 0., width - 2. * m.small, m.control],
                value,
                m.caption,
                self.colors.surface,
            ))
            .opacity(alpha)
    }
    /// Stable application rail. Settings occupies the full body of the window.
    pub(super) fn rail(&self, f: Frame, cx: &Context<Self>) -> Div {
        let m = ui();
        let expanded = 1. - f.compact;
        let narrow = expanded <= 0.;
        let sw = f.side;
        let left = m.margin;
        let icon_x = m.control / 2.;
        let text_x = m.shell;
        let label_width = (sw - 2. * left - text_x - m.unit).max(0.);
        let page = usize::from(self.page >= SETTINGS);
        let slide = self
            .motion
            .panels("rail-context", Axis::Horizontal, page)
            .with_gap(0.);
        let rows = slide.paint(
            [0., f.y - m.unit, sw, SETTINGS as f32 * m.row + 2. * m.unit],
            |group| {
                let settings = group == 1;
                let offset = if settings { SETTINGS } else { 0 };
                let target = if settings {
                    self.last_settings
                } else if self.page >= SETTINGS {
                    self.previous
                } else {
                    self.page
                };
                let pitch = m.row;
                let y = m.unit;
                let mut col = widgets::group();
                let selection = self
                    .motion
                    .selection(("rail-selection", offset), (target - offset) as f32);
                let row = [left, y + selection * pitch, sw - 2. * left, m.shell];
                col = col.child(self.paint.tinted(
                    row,
                    self.d.button_radius(m.shell),
                    Finish::RaisedRow,
                    self.d.ratio(eremite_gpui::Param::SelectTint),
                ));
                for (i, &name) in PAGES
                    .iter()
                    .enumerate()
                    .take(if settings { PAGES.len() } else { SETTINGS })
                    .skip(offset)
                {
                    let top = y + (i - offset) as f32 * pitch;
                    let key = ("section", i);
                    let ink = if target == i {
                        self.colors.ink
                    } else {
                        blend(self.colors.sub, self.colors.ink, self.cues.values(key).0)
                    };
                    let mut n = place(left, top, sw - 2. * left, m.shell).child(icon(
                        name,
                        icon_x,
                        m.shell / 2.,
                        ui().symbol,
                        ink,
                    ));
                    if !narrow {
                        n = n.child(
                            text([text_x, 0., label_width, m.shell], name, ui().label, ink)
                                .opacity(expanded)
                                .font_weight(if target == i {
                                    FontWeight::SEMIBOLD
                                } else {
                                    FontWeight::MEDIUM
                                }),
                        );
                    }
                    col = col.child(
                        self.hit(
                            self.shell_target([left, top, sw - 2. * left, m.shell], n),
                            key,
                            name,
                            move |s, _| s.go(i),
                            cx,
                        )
                        .aria_selected(target == i),
                    );
                }
                col = col.children(replay::watch(if settings {
                    "settings-rail"
                } else {
                    "server-rail"
                }));

                col
            },
        );
        place(0., 0., sw, f.height)
            .bg(rgb(blend(self.d.paper(), self.colors.side, expanded)))
            .children(replay::watch("rail-origin"))
            .child(rows)
            .child(self.footer(f, cx))
    }
}
impl Desktop {
    /// Keep lifecycle actions in one place for every page.
    pub(super) fn header(&self, f: Frame, cx: &Context<Self>) -> Div {
        let m = ui();
        let [x, y, side, h] = f.sidebar_button();
        let start = f.x.max(x + side + data().space);
        let w = f.width - start - (f.x - f.side);
        let key = ("sidebar-toggle", 0usize);
        let folded = self.collapsed.unwrap_or_else(|| Frame::narrow(f.width));
        let label = if folded {
            "Expand sidebar"
        } else {
            "Collapse sidebar"
        };
        let toggle = place(x, y, side, h)
            .children(replay::watch("toggle-edge"))
            .child(self.paint.wash(
                [0., 0., side, h],
                self.d.button_radius(h),
                self.colors.ink,
                self.cues.values(key).0 * self.d.ratio(eremite_gpui::Param::Hover),
            ))
            .child(icon(
                "Sidebar",
                side / 2.,
                h / 2.,
                m.symbol,
                self.colors.sub,
            ));
        let h = widgets::group().child(
            self.hit(
                self.shell_target([x, y, side, h], toggle),
                key,
                label,
                move |s, _| s.collapsed = Some(!folded),
                cx,
            )
            .aria_expanded(!folded),
        );
        let header = self
            .motion
            .panels("header", Axis::Vertical, self.page.min(SETTINGS));
        h.child(header.paint([start, 0., w, f.y], |page| {
            self.header_content(page, w, f, cx)
        }))
    }
    /// Keep the title and actions together on the incoming and outgoing headers.
    fn header_content(&self, page: usize, w: f32, f: Frame, cx: &Context<Self>) -> Div {
        let m = ui();
        let mut actions_area = widgets::group();
        let title = if page >= SETTINGS {
            "Settings"
        } else {
            PAGES[page]
        };
        let note = if let Some(l) = &self.live {
            if page == 4 { "Local models" } else { l.label() }
        } else if page == 3 && self.tabs.samples {
            "Simulated models"
        } else if page == 4 {
            "Read-only scan"
        } else {
            "Simulation"
        };
        let action_width = (m.row - m.unit) * 3.;
        let save = self.live.is_some() && page >= SETTINGS;
        let actions = if save {
            3. * (action_width + m.gap)
        } else if page >= SETTINGS || page == 4 {
            2. * (action_width + m.gap)
        } else {
            action_width
        };
        let title_area = w - actions - data().space;
        actions_area = actions_area.child(
            place(0., 0., title_area, f.y)
                .flex()
                .items_center()
                .gap(px(data().space))
                .child(
                    div()
                        .text_size(px(m.page_title))
                        .line_height(px(m.control))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(m.caption))
                        .text_color(rgb(self.colors.sub))
                        .child(note),
                )
                .window_control_area(WindowControlArea::Drag)
                .on_mouse_down(MouseButton::Left, |e: &MouseDownEvent, w, _| {
                    if e.click_count == 2 {
                        w.titlebar_double_click()
                    } else {
                        w.start_window_move()
                    }
                }),
        );
        if save {
            actions_area = actions_area.child(self.button(
                m.header_action(w - 2. * (action_width + m.gap) - m.gap, action_width),
                ("save", 0),
                "Save",
                false,
                |s, cx| {
                    s.save_forms(cx);
                },
                cx,
            ));
        }
        if page >= SETTINGS {
            actions_area = actions_area
                .child(self.button(
                    m.header_action(w - action_width - m.gap, action_width + m.gap),
                    ("defaults", 0),
                    "Reset defaults",
                    false,
                    |s, cx| s.reset_settings(cx),
                    cx,
                ))
                .child(self.button(
                    m.header_action(w, action_width),
                    ("restart", 0),
                    "Restart",
                    true,
                    |s, cx| s.restart(cx),
                    cx,
                ));
        } else if page == 4 {
            actions_area = actions_area.child(self.button(
                m.header_action(w - action_width - m.gap, action_width + m.gap),
                ("models-folder", 0),
                "Choose folder",
                false,
                |s, cx| s.choose_path(paths::Target::Library, cx),
                cx,
            ));
            actions_area = actions_area.child(self.button(
                m.header_action(w, action_width),
                ("refresh", 0),
                if self.chooser.busy {
                    "Scanning…"
                } else {
                    "Refresh"
                },
                false,
                |s, cx| s.scan_folder(s.library.root.clone(), cx),
                cx,
            ))
        } else {
            let t = if self.stop_armed {
                "Confirm stop"
            } else if let Some(l) = &self.live {
                l.action()
            } else if self.running {
                "Stop server"
            } else {
                "Start server"
            };
            actions_area = actions_area.child(self.button(
                m.header_action(w, action_width),
                ("power", 0),
                t,
                !self.running || self.stop_armed,
                Self::power,
                cx,
            ));
        }
        actions_area
    }
}
