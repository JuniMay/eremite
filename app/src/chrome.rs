//! Navigation rail, window header and persistent actions.
use super::*;

/// Tint the native blurred surface, with full opacity on a folded or unsupported rail.
fn rail_color(d: Design, colors: Colors, expanded: f32, transparency: f32) -> gpui::Rgba {
    let amount = expanded.clamp(0., 1.);
    let tint = blend(d.paper(), colors.side, amount);
    let opacity = if window_background() == gpui::WindowBackgroundAppearance::Blurred {
        1. - transparency * amount
    } else {
        1.
    };
    rgba((tint << 8) | (opacity * 255.).round() as u32)
}
impl Desktop {
    /// All three footer actions use the same positions for drawing and hover hints.
    fn footer(&self, f: Frame, cx: &Context<Self>) -> Div {
        let m = ui();
        let [settings, appearance, status] = f.footer();
        let center = m.control / 2.;
        let key = ("settings", 0);
        let button = self
            .footer_icon(settings, key, "Settings", 1.)
            .children(replay::watch("go-settings"));
        let mut col = widgets::group().child(
            self.hit(
                self.shell_target(settings, button),
                key,
                "Settings",
                |s, _| s.settings_open = !s.settings_open,
                cx,
            )
            .aria_expanded(self.settings_open),
        );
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
                    s.save_appearance();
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
            "settings" if self.settings_open => "Collapse settings".into(),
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
        let width = (self
            .typography
            .width(w, &value, m.caption, FontWeight::NORMAL)
            + 2. * m.small)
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
        let alpha = 1. - f.compact;
        let top: &[usize] = if self.running {
            &[0, 1, 2, MODELS]
        } else if self.saved_available() {
            &[0, SAVED]
        } else {
            &[0]
        };
        let bottom = &SETTINGS_PAGES;
        let group = self.motion.disclosure("settings-group", self.settings_open);
        let height = bottom.len() as f32 * m.row;
        let end = f.footer()[2][1] - m.small;
        let clip = group.height(height);
        // Animate one highlight in rail coordinates, including the gap between groups.
        let target = destination(self.page);
        let main = top.iter().position(|&i| i == target);
        let detail = bottom.iter().position(|&i| i == target);
        let top_y = f.y - m.unit;
        let settings_y = end - height;
        let selected = main
            .map(|row| top_y + row as f32 * m.row)
            .or_else(|| detail.map(|row| settings_y + row as f32 * m.row));
        let mut body = place(0., 0., f.side, f.height)
            .bg(rail_color(
                self.d,
                self.colors,
                alpha,
                self.appearance.transparency(),
            ))
            .children(replay::watch("rail-origin"));
        if let Some(y) = selected {
            let position = self.motion.selection("rail-selection", y + m.unit);
            let rect = [m.margin, position, f.side - 2. * m.margin, m.shell];
            let opacity = if detail.is_some() && !self.settings_open {
                group.fraction
            } else {
                1.
            };
            body = body.child(
                eremite_gpui::list::selection(&self.paint, self.d, rect)
                    .opacity(opacity)
                    .children(replay::watch("nav-highlight")),
            );
        }
        body = body.child(self.nav_group(f, top, false, cx).top(px(top_y)));
        if clip > 0. {
            body = body.child(
                place(0., end - clip, f.side, clip)
                    .overflow_hidden()
                    .child(self.nav_group(f, bottom, true, cx).opacity(group.fraction)),
            );
        }
        body.child(self.footer(f, cx))
    }

    /// Each group supplies its labels and hit targets above the shared selection.
    fn nav_group(&self, f: Frame, pages: &[usize], settings: bool, cx: &Context<Self>) -> Div {
        let m = ui();
        let w = f.side - 2. * m.margin;
        let target = destination(self.page);
        let mut group = place(0., 0., f.side, m.row * pages.len() as f32).children(replay::watch(
            if settings {
                "settings-rail"
            } else {
                "server-rail"
            },
        ));
        for (slot, &page) in pages.iter().enumerate() {
            let key = ("section", page);
            let active = page == target;
            let label = if page == 0 && !self.running {
                "Startup"
            } else {
                PAGES[page]
            };
            let ink = if active {
                self.colors.ink
            } else {
                blend(self.colors.sub, self.colors.ink, self.cues.values(key).0)
            };
            let y = m.unit + slot as f32 * m.row;
            let r = [m.margin, y, w, m.shell];
            let mut face = place(m.margin, y, w, m.shell).child(icon(
                PAGES[page],
                m.control / 2.,
                m.shell / 2.,
                m.symbol,
                ink,
            ));
            if f.compact < 1. {
                face = face.child(
                    text(
                        [m.shell, 0., w - m.shell - m.unit, m.shell],
                        label,
                        m.label,
                        ink,
                    )
                    .opacity(1. - f.compact)
                    .font_weight(if active {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::MEDIUM
                    }),
                );
            }
            group = group.child(
                self.hit(
                    self.shell_target(r, face),
                    key,
                    label,
                    move |s, cx| {
                        s.go(page);
                        if page == SAVED {
                            s.refresh_saved(cx)
                        }
                    },
                    cx,
                )
                .aria_selected(active),
            );
        }
        group
    }
}
impl Desktop {
    /// Keep lifecycle actions in one place for every page.
    pub(super) fn header(&self, f: Frame, scale: f32, cx: &Context<Self>) -> Div {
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
        let page = self.page;
        let action_width = m.action_width();
        let save = self.live.is_some() && matches!(page, SETTINGS | MODEL_FORM | TOOLS | CLIENTS);
        let actions = if matches!(page, SAVED | APPEARANCE) {
            m.wide_action()
        } else if save {
            3. * (action_width + m.gap)
        } else if page >= LIBRARY {
            2. * (action_width + m.gap)
        } else {
            action_width
        };
        let title_key = destination(page);
        let tabs = if title_key == LIBRARY {
            m.library_tabs()
        } else {
            0.
        };
        let available = w - actions - m.margin - tabs;
        let compact_title = available < m.wide_action();
        let titles = self.motion.panels("header", Axis::Vertical, title_key);
        let title = titles.paint([start, 0., available, m.nav_top], |tab| {
            let title = match tab {
                0 if !self.running => "Startup",
                SETTINGS | TOOLS | CLIENTS => "Settings",
                _ => PAGES[tab],
            };
            let note = if compact_title {
                ""
            } else if tab == APPEARANCE {
                "Desktop"
            } else if self.live.is_none() {
                "Simulation"
            } else if tab == 4 {
                "Local models"
            } else if tab == SAVED {
                "On disk"
            } else {
                self.live.as_ref().map_or("", |l| l.label())
            };
            place(0., 0., available, m.nav_top)
                .flex()
                .items_center()
                .gap(px(m.margin))
                .child(
                    div()
                        .text_size(px(m.page_title))
                        .line_height(px(m.control))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(title),
                )
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .text_size(px(m.caption))
                        .text_color(rgb(self.colors.sub))
                        .child(note),
                )
                .window_control_area(WindowControlArea::Drag)
                .on_mouse_down(MouseButton::Left, |e: &MouseDownEvent, win, _| {
                    if e.click_count == 2 {
                        win.titlebar_double_click()
                    } else {
                        win.start_window_move()
                    }
                })
        });
        let mut actions = self.header_actions(page, w, action_width, save, cx);
        if title_key == LIBRARY {
            let r = [available, m.margin, tabs, m.shell];
            actions = actions
                .child(self.options(
                    r,
                    ("library-tabs", 0),
                    &["Models", "Folders"],
                    usize::from(self.folders_open),
                    Self::library_tab,
                    cx,
                ))
                .child(
                    place(available, m.margin, tabs, m.shell)
                        .children(replay::watch("library-tabs")),
                );
        }
        let hairline = 1. / scale;
        place(0., 0., f.width, m.nav_top)
            .child(h)
            .child(title)
            .child(place(start, 0., w, m.nav_top).child(actions))
            .when(self.appearance.edge == ScrollEdge::Line, |header| {
                header.child(self.appearance.edge.paint(
                    [0., m.nav_top - hairline, f.width, hairline],
                    self.d.paper(),
                    self.colors.rule_color,
                    scale,
                ))
            })
    }
    /// Lifecycle actions stay fixed in the header, outside the moving title viewport.
    fn header_actions(
        &self,
        page: usize,
        w: f32,
        action_width: f32,
        save: bool,
        cx: &Context<Self>,
    ) -> Div {
        let m = ui();
        let mut actions_area = widgets::group();
        if page == APPEARANCE {
            return actions_area.child(self.button(
                m.header_action(w, m.wide_action()),
                ("reset-appearance", 0),
                "Reset defaults",
                false,
                |s, _| {
                    s.appearance.reset();
                    s.typography.reset();
                    s.save_appearance();
                },
                cx,
            ));
        }
        if page == SAVED {
            return actions_area.child(self.button(
                m.header_action(w, m.wide_action()),
                ("saved-refresh", 0),
                "Refresh",
                false,
                Self::refresh_saved,
                cx,
            ));
        }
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
                    if self.running {
                        "Restart"
                    } else {
                        "Start server"
                    },
                    true,
                    |s, cx| s.restart(cx),
                    cx,
                ));
        } else if page == LIBRARY {
            actions_area = actions_area.child(self.button(
                m.header_action(w - action_width - m.gap, action_width + m.gap),
                ("models-folder", 0),
                "Add folder…",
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
