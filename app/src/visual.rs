//! Page typography, line icons and plots. Controls use the component library.
use super::*;
use gpui::{PathBuilder, canvas, linear_color_stop, linear_gradient};
use std::f32::consts::TAU;
/// User-facing name of the operating system's font alias.
const DEFAULT_FACE: &str = "System default";
/// Resolve the platform's fixed-width face before trying the portable fallback order.
fn system_code(win: &Window, available: &[String]) -> SharedString {
    #[cfg(all(target_os = "macos", not(test)))]
    {
        let font =
            objc2_app_kit::NSFont::monospacedSystemFontOfSize_weight(ui().caption.into(), 0.);
        if let Some(name) = font.familyName() {
            let family: SharedString = name.to_string().into();
            if fixed_width(win, &family) {
                return family;
            }
        }
    }
    let _ = win;
    data()
        .fonts
        .iter()
        .find(|name| available.contains(name))
        .cloned()
        .unwrap_or_else(|| "monospace".into())
        .into()
}
/// A family is suitable for code only if the renderer resolves the same advance for each sample.
fn fixed_width(win: &Window, name: &str) -> bool {
    let mut font = win.text_style().font();
    font.family = name.to_owned().into();
    let system = win.text_system();
    let id = system.resolve_font(&font);
    let width = |ch| {
        system
            .advance(id, px(ui().caption), ch)
            .ok()
            .map(|s| s.width)
    };
    matches!(width('0'),Some(n) if n>px(0.) && ['i','W',' '].into_iter().all(|ch|width(ch)==Some(n)))
}
/// The interface and verbatim text can use different installed fonts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FontRole {
    /// Labels, values, charts and formatted messages.
    Interface,
    /// File locations, commands and raw session data.
    Code,
}
/// The text engine uses the same family for measurement, drawing and selection.
pub(super) struct Typography {
    /// Current interface family.
    pub interface: SharedString,
    /// Current fixed-width family.
    pub code: SharedString,
    /// Maximum digit advance in the interface font.
    pub digit: f32,
    /// Window defaults used by reset.
    defaults: [SharedString; 2],
    /// Installed family names in search order.
    available: Vec<String>,
    /// Derived once when the fixed-width picker is opened.
    fixed: Option<Vec<String>>,
    /// Target of the shared choice list in Appearance.
    pub role: FontRole,
    /// Font measurement requires the window during the next render.
    dirty: bool,
}
impl Typography {
    /// Start with the system interface face and the configured fallback for verbatim content.
    pub fn new(win: &Window) -> Self {
        let mut available = win.text_system().all_font_names();
        available.retain(|f| !f.starts_with('.') && !f.is_empty());
        available.sort_by_cached_key(|n| n.to_lowercase());
        available.dedup();
        available.insert(0, DEFAULT_FACE.to_owned());
        let interface = win.text_style().font().family;
        let code = system_code(win, &available);
        let defaults = [interface.clone(), code.clone()];
        let mut result = Self {
            interface,
            code,
            defaults,
            digit: ui().caption,
            available,
            fixed: None,
            role: FontRole::Interface,
            dirty: true,
        };
        result.measure(win);
        result
    }
    /// List the actual local families. Match narrow and wide glyphs for the code list.
    pub fn prepare_code_fonts(&mut self, win: &Window) {
        if self.fixed.is_some() {
            return;
        }
        let mut fixed = vec![DEFAULT_FACE.to_string()];
        fixed.extend(
            self.available
                .iter()
                .skip(1)
                .filter(|name| fixed_width(win, name))
                .cloned(),
        );
        self.fixed = Some(fixed);
    }
    /// Recompute advances only after a face changes.
    pub fn measure(&mut self, win: &Window) {
        if !std::mem::take(&mut self.dirty) {
            return;
        }
        let mut font = win.text_style().font();
        font.family = self.interface.clone();
        let id = win.text_system().resolve_font(&font);
        self.digit = ('0'..='9')
            .filter_map(|c| win.text_system().advance(id, px(ui().caption), c).ok())
            .map(|s| s.width.as_f32())
            .reduce(f32::max)
            .unwrap_or(ui().caption);
    }
    /// Picker rows remain valid for the lifetime of this window.
    pub fn names(&self) -> &[String] {
        match self.role {
            FontRole::Interface => &self.available,
            FontRole::Code => self.fixed.as_deref().unwrap_or_default(),
        }
    }
    /// Assign a name only from the measured local list.
    pub fn select(&mut self, index: usize) {
        let Some(name) = self.names().get(index).cloned() else {
            return;
        };
        match self.role {
            FontRole::Interface if index == 0 => self.interface = self.defaults[0].clone(),
            FontRole::Interface => self.interface = name.into(),
            FontRole::Code if index == 0 => self.code = self.defaults[1].clone(),
            FontRole::Code => self.code = name.into(),
        }
        self.dirty = true;
    }
    /// Use a human-readable label for the platform's private system face.
    pub fn name(&self, role: FontRole) -> &str {
        match role {
            FontRole::Interface if self.interface == self.defaults[0] => DEFAULT_FACE,
            FontRole::Interface => &self.interface,
            FontRole::Code if self.code == self.defaults[1] => DEFAULT_FACE,
            FontRole::Code => &self.code,
        }
    }
    /// Deterministic choices for a headless platform with no system font list.
    #[cfg(all(test, feature = "snapshots"))]
    pub fn mock_fonts(&mut self) {
        self.available = vec![
            DEFAULT_FACE.into(),
            "Interface A".into(),
            "Interface B".into(),
        ];
        self.fixed = Some(vec![DEFAULT_FACE.into(), "Fixed B".into()]);
    }
    /// Persist overrides by family name. A missing value follows future system changes.
    pub fn preference(&self, role: FontRole) -> Option<String> {
        let name = self.name(role);
        (name != DEFAULT_FACE).then(|| name.to_owned())
    }
    /// Ignore unavailable font names and keep the platform defaults.
    pub fn restore(&mut self, win: &Window, interface: Option<&str>, code: Option<&str>) {
        if let Some(name) = interface.filter(|n| self.available.iter().skip(1).any(|s| s == n)) {
            self.interface = name.to_owned().into();
        }
        if let Some(name) =
            code.filter(|n| self.available.iter().skip(1).any(|s| s == n) && fixed_width(win, n))
        {
            self.code = name.to_owned().into();
        }
        self.dirty = true;
    }
    /// Reset only the local selection.
    pub fn reset(&mut self) {
        [self.interface, self.code] = self.defaults.clone();
        self.dirty = true;
    }
    /// Set the typeface for technical values without altering the label's alignment.
    pub fn technical(&self, label: Div) -> Div {
        label.font_family(self.code.clone())
    }
    /// Identifiers and technical input use the code face. Human-readable values use the interface face.
    pub fn setting(&self, node: Div, key: &str, kind: &str) -> Div {
        if matches!(kind, "file" | "folder" | "host" | "port")
            || matches!(key, "state_tag" | "id" | "model" | "search_ranking_model")
        {
            self.technical(node)
        } else {
            node
        }
    }
    /// Render a path or a command in the fixed-width face.
    pub fn literal(&self, r: Rect, value: impl Into<SharedString>, ink: u32) -> Div {
        self.technical(text(r, value, ui().caption, ink))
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
impl Typography {
    /// Measure a label with the same typeface that will draw it.
    pub fn width(&self, win: &Window, s: &str, size: f32, weight: FontWeight) -> f32 {
        self.measure_family(win, s, size, weight, &self.interface)
    }
    /// Width of the exact fixed-width face used for an identifier or endpoint.
    pub fn literal_width(&self, win: &Window, s: &str) -> f32 {
        self.measure_family(win, s, ui().caption, FontWeight::NORMAL, &self.code)
    }
    /// Wrap long technical values at character boundaries using the configured code font.
    pub(super) fn literal_lines(&self, win: &Window, value: &str, width: f32) -> Vec<String> {
        if self.literal_width(win, value) <= width {
            return vec![value.to_owned()];
        }
        let mut widths = HashMap::new();
        reader::wrap(value, width, &[], |g, _| {
            *widths
                .entry(g.to_owned())
                .or_insert_with(|| self.literal_width(win, g))
        })
        .into_iter()
        .map(|(range, _)| value[range].to_owned())
        .collect()
    }
    /// Keep drawing and measurement on the same font and scale.
    fn measure_family(
        &self,
        win: &Window,
        s: &str,
        size: f32,
        weight: FontWeight,
        family: &SharedString,
    ) -> f32 {
        let mut font = win.text_style().font();
        font.family = family.clone();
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
}
/// A single ordinary caption at the standard size.
pub(super) fn note(r: Rect, value: impl Into<SharedString>, ink: u32) -> Div {
    text(r, value, ui().caption, ink)
}
/// A line with a fixed baseline box. Clip long text within its allotted column.
pub fn text(rect: Rect, t: impl Into<SharedString>, sz: f32, c: u32) -> Div {
    let [x, y, w, h] = rect;
    place(x, y, w.max(0.), h)
        .flex()
        .items_center()
        .text_size(px(sz))
        .line_height(px(sz * LEADING))
        .text_color(rgb(c))
        .child(div().min_w_0().truncate().child(t.into()))
}
/// Inline text keeps the font and baseline of the surrounding row.
pub(super) fn caption(value: impl Into<SharedString>, ink: u32) -> Div {
    div()
        .min_w_0()
        .truncate()
        .text_color(rgb(ink))
        .child(value.into())
}
/// Independent readings share a baseline and shrink within their column.
pub(super) fn readings<const N: usize>([x, y, w, h]: Rect, fields: [Div; N]) -> Div {
    let m = ui();
    place(x, y, w.max(0.), h)
        .flex()
        .items_center()
        .justify_between()
        .gap(px(m.small))
        .text_size(px(m.caption))
        .line_height(px(m.caption * LEADING))
        .children(fields)
}
/// A label with medium emphasis.
pub fn strong(r: Rect, t: impl Into<SharedString>, sz: f32, c: u32) -> Div {
    text(r, t, sz, c).font_weight(FontWeight::SEMIBOLD)
}
/// Align numbers and short labels to the trailing edge.
pub fn right(r: Rect, t: impl Into<SharedString>, sz: f32, c: u32) -> Div {
    text(r, t, sz, c).justify_end()
}
impl Desktop {
    /// Put each detail value in a stable, trailing column.
    pub fn pair(
        &self,
        [x, y, w, h]: Rect,
        label: impl Into<SharedString>,
        value: impl Into<SharedString>,
    ) -> Div {
        let col = (w - ui().small) / 2.;
        place(x, y, w, h)
            .child(text([0., 0., col, h], label, ui().body, self.colors.sub))
            .child(note([w - col, 0., col, h], value, self.colors.ink).justify_end())
    }
}
impl Colors {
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
        "Saved states" => Symbol::Folder,
        "Appearance" => Symbol::Appearance,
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
            .map(|h| monitor::period_seconds(h.windows, period))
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
        let peak = if matches!(series, 1 | 3 | 4) {
            100.
        } else {
            (values.iter().copied().fold(1f32, f32::max) * CHART_HEADROOM).ceil()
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
                let mut p = PathBuilder::stroke(px(PLOT_STROKES[usize::from(!area)]));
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
                    let mut path = PathBuilder::stroke(px(side * RING_WEIGHT));
                    for i in 0..=RING_SEGMENTS {
                        let a = sweep * i as f32 / RING_SEGMENTS as f32;
                        let r = side * RING_RADIUS;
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
        let [x, y, w, h] = r;
        let parts = parts.to_vec();
        let empty = self.colors.rule_color;
        place(x, y, w, h).child(
            canvas(
                |_, _, _| (),
                move |bounds, _, win, _| {
                    eremite_gpui::meter::paint_distribution(win, bounds, &parts, empty)
                },
            )
            .absolute()
            .inset_0(),
        )
    }
}
