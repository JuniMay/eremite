//! Desktop appearance controls are stored separately from server configuration.
use super::*;
use eremite_gpui::track::{Kind, Track};

/// Slider steps and percentage display use the same range.
const PERCENT: f32 = 100.;

/// Preferences live with the window and are never sent to the server.
pub(super) struct Appearance {
    /// Treatment applied to the leading edge of each scroll viewport.
    pub edge: ScrollEdge,
    /// Opacity adjustment in percentage points.
    pub slider: Track,
    /// Coordinate conversion when the pointer leaves the track during a drag.
    pub origin: f32,
    /// Keyboard focus belongs to the track, independent of the page.
    focus: FocusHandle,
}
impl Appearance {
    /// Read the default from the desktop layout, clamping it to the slider range.
    fn initial() -> f32 {
        (data().sidebar_transparency.clamp(0., 1.) * PERCENT).round()
    }
    /// Each new window starts with the configured tint.
    pub fn new(cx: &App) -> Self {
        Self {
            edge: ScrollEdge::default(),
            slider: Track::new(
                Kind::Slider,
                Self::initial(),
                PERCENT,
                0.,
                1.,
                Instant::now(),
            ),
            origin: 0.,
            focus: cx.focus_handle(),
        }
    }
    /// Follow pointer movement immediately and keyboard movement with the shared track motion.
    pub fn transparency(&self) -> f32 {
        (self.slider.position.value / PERCENT).clamp(0., 1.)
    }
    /// Restore only this window's appearance preferences.
    pub fn reset(&mut self) {
        self.slider.choose(Self::initial());
        self.edge = ScrollEdge::default();
    }
    /// A drag may continue beyond the visual bounds.
    pub fn drag(&mut self, x: f32) -> bool {
        if !self.slider.down() {
            return false;
        }
        self.slider.drag(x - self.origin, Instant::now());
        true
    }
    /// Commit the percentage at release and let the thumb settle.
    pub fn release(&mut self, x: f32) -> bool {
        if !self.slider.down() {
            return false;
        }
        self.slider.end(x - self.origin, Instant::now());
        true
    }
}
impl Desktop {
    /// First set the track geometry, then use it for painting and input.
    fn transparency_slider(
        &mut self,
        origin: f32,
        r: Rect,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let [x, y, width, h] = r;
        let d = self.d;
        let a = &mut self.appearance;
        a.origin = origin + x;
        let track = &mut a.slider;
        track.design = d;
        let half = track.size().0 / 2.;
        track.start = half;
        track.step = (width - 2. * half).max(0.) / PERCENT;
        let key = ("transparency", 0usize);
        let control = widgets::slider(&self.paint, track, h / 2., self.cues.feel(key).hover);
        let node = place(x, y, width, h)
            .id(key)
            .role(gpui::Role::Slider)
            .track_focus(&a.focus)
            .tab_stop(true)
            .cursor_pointer()
            .aria_label("Sidebar transparency, percent")
            .aria_min_numeric_value(0.)
            .aria_max_numeric_value(PERCENT.into())
            .aria_numeric_value(track.position.goal.into())
            .aria_numeric_value_step(1.)
            .child(control)
            .children(replay::watch("transparency"))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, win, cx| {
                    let a = &mut s.appearance;
                    win.focus(&a.focus, cx);
                    a.slider
                        .begin(e.position.x.as_f32() - a.origin, Instant::now());
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .on_key_down(cx.listener(|s, e: &KeyDownEvent, _, cx| {
                let track = &mut s.appearance.slider;
                let step = if e.keystroke.modifiers.shift {
                    COARSE_PERCENT
                } else {
                    1.
                };
                let value = match e.keystroke.key.as_str() {
                    "home" => 0.,
                    "end" => PERCENT,
                    "left" | "down" => track.selected - step,
                    "right" | "up" => track.selected + step,
                    _ => return,
                };
                track.choose(value);
                s.save_appearance();
                cx.stop_propagation();
                cx.notify();
            }));
        eremite_gpui::motion::feedback(node, key, |s| &mut s.cues, cx)
    }
    /// These controls take effect immediately and require no server restart.
    pub(super) fn appearance_page(
        &mut self,
        f: Frame,
        win: &Window,
        cx: &Context<Self>,
    ) -> (Div, f32) {
        let m = ui();
        let w = f.w;
        let edge = m.margin;
        let [_, _, inner, _] = m.inside([0., 0., w, f.h]);
        let height = m.group_header + m.part_row;
        self.typography.prepare_code_fonts(win);
        let top = m.group_header + edge;
        let mut sidebar = self
            .card([0., 0., w, height])
            .child(strong(
                [edge, edge, inner, m.line],
                "Sidebar",
                m.heading,
                self.colors.ink,
            ))
            .child(text(
                [edge, top, inner / 2., m.control],
                "Transparency",
                m.body,
                self.colors.ink,
            ));
        let readout = m.control * 2.;
        let width = (inner / 2. - readout).min(m.editor_max());
        let slider = [w - edge - readout - width, top, width, m.control];
        let percent = format!("{:.0}%", self.appearance.transparency() * PERCENT);
        sidebar = sidebar
            .child(self.transparency_slider(f.x, slider, cx))
            .child(right(
                [w - edge - readout, top, readout, m.control],
                percent,
                m.caption,
                self.colors.ink,
            ));
        let y = height + edge;
        let mut section = self.card([0., y, w, height + m.part_row]).child(strong(
            [edge, edge, inner, m.line],
            "Fonts",
            m.heading,
            self.colors.ink,
        ));
        let labels = [
            (FontRole::Interface, "Interface"),
            (FontRole::Code, "Code and paths"),
        ];
        for (index, (role, title)) in labels.into_iter().enumerate() {
            let line = top + index as f32 * m.part_row;
            if index > 0 {
                section = section.child(self.colors.rule(edge, line - edge, inner));
            }
            let trigger = [edge + inner / 2., line, inner / 2., m.control];
            let name = self.typography.name(role);
            let key = ("font", index);
            let open = self.tabs.open && self.typography.role == role;
            if open {
                self.tabs.anchor.set([
                    f.x + trigger[0],
                    f.y + y + trigger[1],
                    trigger[2],
                    trigger[3],
                ]);
            }
            let button = self
                .picker_button(key, trigger, name, open)
                .children(replay::watch(if index == 0 {
                    "interface-font"
                } else {
                    "code-font"
                }));
            section = section
                .child(text(
                    [edge, line, inner / 2., m.control],
                    title,
                    m.body,
                    self.colors.ink,
                ))
                .child(
                    self.hit(
                        button,
                        key,
                        format!("{title} font, {name}"),
                        move |s, cx| s.open_fonts(role, cx),
                        cx,
                    )
                    .aria_expanded(open),
                );
        }
        let next = y + height + m.part_row + edge;
        let labels = ScrollEdge::ALL.map(|edge| match edge {
            ScrollEdge::Fade => "Fade",
            ScrollEdge::Line => "Line",
        });
        let width = (inner / 2.).max(m.section_tabs()).min(inner);
        let boundary = self
            .card([0., next, w, m.part_row])
            .child(text(
                [edge, edge, inner - width - m.small, m.control],
                "Scroll edge",
                m.body,
                self.colors.ink,
            ))
            .child(self.options(
                [w - edge - width, edge, width, m.control],
                ("scroll-edge-choice", 0),
                &labels,
                self.appearance.edge as usize,
                |s, n| {
                    s.appearance.edge = ScrollEdge::ALL[n];
                    s.save_appearance()
                },
                cx,
            ));
        (
            widgets::group()
                .child(sidebar)
                .child(section)
                .child(boundary),
            next + m.part_row,
        )
    }
}
