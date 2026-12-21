//! Page typography, line icons and plots. Controls use the component library.
use super::*;
use gpui::{PathBuilder, canvas, linear_color_stop, linear_gradient};
use std::f32::consts::TAU;
/// The control at each end of a panel supplies the reference for its outline.
#[derive(Clone, Copy)]
pub enum Rim {
    /// A plain edge beside a heading or plot.
    Plain,
    /// A rectangular button.
    Action,
    /// A segmented control with its own selection clearance.
    Tabs(usize),
    /// A text field with an inset row.
    Well,
    /// Last selectable item of a list.
    Row,
    /// Continuous outside edge of an allocation group.
    Tile,
}
impl Desktop {
    /// Lists and cards share the same contour. Only the border contrast changes.
    pub fn list_card(&self, rect: Rect) -> Div {
        let rule = blend(self.colors.surface, self.colors.rule_color, 0.5);
        self.paint.panel(
            rect,
            self.frame_corners(rect, Rim::Plain, Rim::Plain),
            self.colors.surface,
            rule,
            1.,
        )
    }
    /// A card and its hover layer must use the same outer boundary.
    pub fn frame_corners(
        &self,
        rect: Rect,
        top: Rim,
        bottom: Rim,
    ) -> gpui::Corners<eremite_gpui::surface::Corner> {
        use eremite_gpui::surface::Corner;
        let m = ui();
        let [_, _, w, h] = rect;
        let gap = m.small;
        let width = w - 2. * gap;
        let curve = |role| match role {
            Rim::Plain => {
                Corner::new([width, h - 2. * gap], self.d.radius(m.control), self.d).outset(gap)
            }
            Rim::Action => {
                Corner::new([width, m.control], self.d.button_radius(m.control), self.d).outset(gap)
            }
            Rim::Tabs(count) => Corner::tab([width, m.control], count, self.d).outset(gap),
            Rim::Well => Corner::well([width, m.control], self.d).outset(gap),
            Rim::Row => {
                Corner::new([width, self.d.list_row()], self.d.list_radius(), self.d).outset(gap)
            }
            Rim::Tile => Corner::new(
                [w - 2. * m.gap, h - m.control - m.gap],
                self.d.radius(m.control),
                self.d,
            )
            .outset(m.gap),
        };
        let (top, bottom) = (curve(top), curve(bottom));
        gpui::Corners {
            top_left: top,
            top_right: top,
            bottom_left: bottom,
            bottom_right: bottom,
        }
    }
    /// Use the child's actual contour and gap for both corners of each edge.
    pub fn framed(&self, rect: Rect, top: Rim, bottom: Rim) -> Div {
        let corners = self.frame_corners(rect, top, bottom);
        // Match the one-point rules separating the contents.
        self.paint.panel(
            rect,
            corners,
            self.colors.surface,
            self.colors.rule_color,
            1.,
        )
    }
}
/// Semantic colors for the preview, resolved once per window and frame.
#[derive(Clone, Copy)]
pub struct Colors {
    /// Primary labels and traces.
    pub ink: u32,
    /// Secondary labels.
    pub sub: u32,
    /// Axis values.
    pub faint: u32,
    /// Face behind text and inverse captions.
    pub surface: u32,
    /// Navigation rail.
    pub side: u32,
    /// Boundaries and empty tracks.
    pub rule_color: u32,
    /// Mid-tone series.
    pub middle: u32,
    /// Running or complete.
    pub on: u32,
    /// Pending or held.
    pub wait: u32,
    /// Failed action.
    pub error: u32,
    /// Weight of the dark appearance.
    pub dark: f32,
}
impl Colors {
    /// Use the same theme as the controls and retain contrast for data colors.
    pub fn new(d: Design) -> Self {
        let (a, b) = (d.theme.light, d.theme.dark);
        let dark = d.dark_mix;
        let tone = |light, night| blend(light, night, dark);
        Self {
            ink: d.ink(),
            sub: d.muted(),
            surface: tone(a.surface, b.surface),
            rule_color: tone(a.border, b.border),
            side: tone(a.surface_subtle, b.surface_subtle),
            faint: tone(a.placeholder, b.placeholder),
            middle: tone(a.indicator, b.indicator),
            on: tone(0x227751, 0x7ed8a7),
            wait: tone(0x975420, 0xf3b272),
            error: tone(0xb13d35, 0xff9589),
            dark,
        }
    }
}
/// Measure a single unwrapped label in the actual preview typeface.
pub(super) fn text_width(win: &Window, s: &str, size: f32, weight: FontWeight) -> f32 {
    let mut font = win.text_style().font();
    font.weight = weight;
    let run = gpui::TextRun {
        len: s.len(),
        font,
        color: win.text_style().color,
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    win.text_system()
        .shape_line(s.to_owned().into(), px(size), &[run], None)
        .width
        .as_f32()
        .ceil()
}
/// A line with a fixed baseline box. Clip long text within its allotted column.
pub fn text(rect: Rect, t: impl Into<SharedString>, sz: f32, c: u32) -> Div {
    let [x, y, w, h] = rect;
    place(x, y, w.max(0.), h)
        .flex()
        .items_center()
        .text_size(px(sz))
        .line_height(px(sz * 1.35))
        .text_color(rgb(c))
        .child(div().min_w_0().truncate().child(t.into()))
}
/// A label with medium emphasis.
pub fn strong(r: Rect, t: impl Into<SharedString>, sz: f32, c: u32) -> Div {
    text(r, t, sz, c).font_weight(FontWeight::SEMIBOLD)
}
/// Align numbers and short labels to the trailing edge.
pub fn right(r: Rect, t: impl Into<SharedString>, sz: f32, c: u32) -> Div {
    text(r, t, sz, c).justify_end()
}
impl Colors {
    /// Quiet aligned key and value pair.
    pub fn pair(
        self,
        x: f32,
        y: f32,
        w: f32,
        k: impl Into<SharedString>,
        v: impl Into<SharedString>,
    ) -> Div {
        place(x, y, w, 30.)
            .child(text([0., 0., w * 0.47, 30.], k, ui().body, self.sub))
            .child(
                right([w * 0.47, 0., w * 0.53, 30.], v, ui().body, self.ink)
                    .font_weight(FontWeight::MEDIUM),
            )
    }
    /// Separator within a content group.
    pub fn rule(self, x: f32, y: f32, w: f32) -> Div {
        place(x, y, w, 1.).bg(rgb(self.rule_color))
    }
}
/// Circular status indicator with an adjacent word or number.
pub fn dot(x: f32, y: f32, s: f32, c: u32) -> Div {
    place(x - s / 2., y - s / 2., s, s)
        .rounded_full()
        .bg(rgb(c))
}
/// Map server concepts onto the shared outline symbols.
pub fn icon(name: &'static str, x: f32, y: f32, s: f32, ink: u32) -> Div {
    use widgets::Symbol;
    let glyph = match name {
        "Overview" => Symbol::Grid,
        "Memory" => Symbol::Memory,
        "History" => Symbol::Clock,
        "Models" => Symbol::Box,
        "Library" => Symbol::Archive,
        "Settings" => Symbol::Settings,
        "Server" => Symbol::Server,
        "Tools" => Symbol::Wrench,
        "Clients" => Symbol::People,
        "Sidebar" => Symbol::Sidebar,
        "Folder" => Symbol::Folder,
        "Light" => Symbol::Sun,
        "Dark" => Symbol::Moon,
        "Back" => Symbol::Back,
        "Arrow" => Symbol::Open,
        "Chat" => Symbol::Bubble,
        "Image" => Symbol::Image,
        "Decision" => Symbol::Decision,
        "Video" => Symbol::Video,
        "Audio" => Symbol::Waveform,
        "Download" => Symbol::Download,
        "Edit" => Symbol::Edit,
        "Check" => Symbol::Check,
        "Log" => Symbol::Page,
        "Chart" => Symbol::Chart,
        "Search" => Symbol::Search,
        _ => return widgets::group(),
    };
    place(x - s / 2., y - s / 2., s, s).child(widgets::symbol(glyph, s / 2., s / 2., s, ink))
}
/// Plot a uniformly sampled series with a common baseline and optional fill.
impl Desktop {
    /// Select a time window from the server's retention horizon.
    pub(super) fn history_seconds(&self, period: usize) -> Option<f64> {
        self.live
            .as_ref()?
            .monitor
            .history
            .as_ref()
            .map(|h| monitor::periods(h.windows)[period])
    }
    /// Resolve data before drawing so fixture and server views share one renderer.
    pub(super) fn plot(
        &self,
        [x, y, w, h]: Rect,
        series: usize,
        span: usize,
        ink: u32,
        area: bool,
    ) -> Div {
        let values = if let Some(l) = &self.live {
            l.monitor.series(series, span)
        } else {
            let samples = &data().series[series];
            (0..samples.len())
                .map(|i| {
                    let take = (span * 2 + 1).min(i + 1);
                    samples[i + 1 - take..=i].iter().sum::<f32>() / take as f32
                })
                .collect()
        };
        let n = values.len();
        if n < 2 {
            return widgets::group();
        }
        let peak = if matches!(series, 1 | 3 | 5) {
            100.
        } else {
            (values.iter().copied().fold(1f32, f32::max) * 1.1).ceil()
        };
        let line = canvas(
            |_, _, _| (),
            move |b, _, window, _| {
                let at = |i: usize, v: f32| {
                    point(
                        b.left() + px(i as f32 * w / (n - 1) as f32),
                        b.top() + px(h * (1. - v / peak)),
                    )
                };
                let draw = |p: &mut PathBuilder| {
                    p.move_to(at(0, values[0]));
                    for (i, v) in values.iter().copied().enumerate().skip(1) {
                        let prev = values[i - 1];
                        let mid = point(
                            b.left() + px((i as f32 - 0.5) * w / (n - 1) as f32),
                            b.top() + px(h * (1. - (prev + v) / (2. * peak))),
                        );
                        p.curve_to(mid, at(i - 1, prev));
                    }
                    p.line_to(at(n - 1, values[n - 1]));
                };
                if area {
                    let mut fill = PathBuilder::fill();
                    draw(&mut fill);
                    fill.line_to(at(n - 1, 0.));
                    fill.line_to(at(0, 0.));
                    fill.close();
                    if let Ok(p) = fill.build() {
                        window.paint_path(
                            p,
                            linear_gradient(
                                180.,
                                linear_color_stop(rgba((ink << 8) | 36), 0.),
                                linear_color_stop(rgba(ink << 8), 1.),
                            ),
                        )
                    }
                }
                let mut p = PathBuilder::stroke(px(if area { 2. } else { 1.5 }));
                draw(&mut p);
                if let Ok(p) = p.build() {
                    window.paint_path(p, rgb(ink))
                }
            },
        )
        .absolute()
        .inset_0();
        place(x, y, w, h).child(line)
    }
}
/// Memory allocation in clockwise order. Overpaint one continuous base ring.
pub fn ring(x: f32, y: f32, side: f32, shares: Vec<(f32, u32)>) -> Div {
    place(x, y, side, side).child(
        canvas(
            |_, _, _| (),
            move |b, _, w, _| {
                let mut end = shares.iter().map(|(f, _)| f).sum::<f32>();
                for &(part, ink) in shares.iter().rev() {
                    let sweep = end * TAU;
                    end -= part;
                    if part <= 0. {
                        continue;
                    }
                    let mut path = PathBuilder::stroke(px(side * 0.105));
                    for i in 0..=128 {
                        let a = sweep * i as f32 / 128.;
                        let r = side * 0.435;
                        let pos = point(
                            b.center().x + px(r * a.sin()),
                            b.center().y - px(r * a.cos()),
                        );
                        if i == 0 {
                            path.move_to(pos)
                        } else {
                            path.line_to(pos)
                        }
                    }
                    if let Ok(p) = path.build() {
                        w.paint_path(p, rgb(ink))
                    }
                }
            },
        )
        .absolute()
        .inset_0(),
    )
}
impl Desktop {
    /// An inset horizontal distribution or progress indicator.
    pub fn bar(&self, r: Rect, parts: &[(f32, u32)]) -> Div {
        let [_, _, w, h] = r;
        let radius = self.d.radius(w.min(h));
        let mut b = self.paint.wash(r, radius, self.colors.rule_color, 1.);
        // Clip complete tracks at cumulative boundaries. Only the outer ends are round.
        let mut end = parts.iter().map(|p| p.0.max(0.)).sum::<f32>();
        for &(fraction, color) in parts.iter().rev() {
            if fraction <= 0. {
                continue;
            }
            let width = w * end.min(1.);
            end -= fraction;
            b = b.child(
                place(0., 0., width, h)
                    .overflow_hidden()
                    .child(self.paint.wash([0., 0., w, h], radius, color, 1.)),
            );
        }
        b
    }
}
