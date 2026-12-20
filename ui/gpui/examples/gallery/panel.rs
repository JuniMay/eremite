//! Gallery-only controls for inspecting style settings.
use super::*;
use crate::field::TextField;
use Param::*;
pub use eremite_gpui::design::{Design, Param, Spec};
use eremite_gpui::surface::paper;
use gpui::{Entity, SharedString};
use serde::Deserialize;
use std::sync::OnceLock;
/// One tab and one inspector hint bit per section.
pub const SECTIONS: usize = u8::BITS as usize;
/// Day, week and month segments.
pub const PERIODS: usize = 3;
/// Sizes and content specific to the example window.
#[derive(Deserialize)]
pub struct Studio {
    /// Mode names used by the example composer.
    pub composer_modes: [String; 3],
    /// Context option names.
    pub composer_actions: [String; 3],

    /// Sample parent categories.
    pub group_names: Vec<String>,
    /// Rows in each submenu.
    pub groups: Vec<Vec<String>>,
    /// Initial width of the sample area.
    pub preview: f32,
    /// Outside padding of the examples.
    pub margin_sheet: f32,
    /// Distance between columns.
    pub column_gap: f32,
    /// Preferred width of the sidebar.
    pub sidebar_width: f32,
    /// Separation between component groups.
    pub section_gap: f32,
    /// Preferred tab strip width.
    pub tab_width: f32,
    /// Proportional font preferences.
    pub ui: Vec<String>,
    /// Monospace font preferences.
    pub mono: Vec<String>,
    /// Inspector width.
    pub width: f32,
    /// Initial window height.
    pub height: f32,
    /// Horizontal inspector inset.
    pub margin: f32,
    /// Caption size.
    caption: f32,
    /// Label size.
    pub font: f32,
    /// Rail height.
    slider: f32,
    /// Handle size.
    thumb: f32,
    /// Single line height.
    pub line: f32,
    /// Standard inspector gap.
    pub gap: f32,
    /// Inspector row pitch.
    pub row: f32,
    /// Height of a settings selector.
    pub nav: f32,
}
/// Controls that only affect the examples.
#[derive(Clone, Copy, Deserialize)]
pub enum Sample {
    /// Width of a sample column.
    Width,
    /// Horizontal sheet offset.
    OffsetX,
    /// Vertical sheet offset.
    OffsetY,
    /// Vertical scale for sidebar rows.
    SidePitch,
    /// Height of the composer in control units.
    ComposerHeight,
    /// Simulated progress duration in seconds.
    Period,
}
/// Route inspector changes to either the public style or the example layout.
#[derive(Clone, Copy, Deserialize)]
#[serde(untagged)]
pub enum Key {
    /// Property of a reusable control.
    Control(Param),
    /// Property of this gallery.
    Example(Sample),
}
/// Layout values used only in the gallery.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Layout([f32; Sample::Period as usize + 1]);
impl std::ops::Index<Sample> for Layout {
    /// Scalar example value.
    type Output = f32;
    /// Read a sample layout measure.
    fn index(&self, key: Sample) -> &f32 {
        &self.0[key as usize]
    }
}
/// Initial or currently displayed inspector values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Control properties loaded for this window.
    pub design: Design,
    /// Placement and playback of the examples.
    pub layout: Layout,
    /// Selected accent in the example picker.
    pub color: usize,
}
impl Settings {
    /// Combine the launch options with example-only defaults.
    pub fn new(design: Design) -> Self {
        Self {
            design,
            layout: config().layout,
            color: 0,
        }
    }
}
impl std::ops::Index<Key> for Settings {
    /// Value of an inspector row.
    type Output = f32;
    /// Read the source of truth for the selected row.
    fn index(&self, key: Key) -> &f32 {
        match key {
            Key::Control(k) => &self.design[k],
            Key::Example(k) => &self.layout[k],
        }
    }
}
impl std::ops::IndexMut<Key> for Settings {
    /// Update one of the independent sets of properties.
    fn index_mut(&mut self, key: Key) -> &mut f32 {
        match key {
            Key::Control(k) => &mut self.design[k],
            Key::Example(k) => &mut self.layout.0[k as usize],
        }
    }
}
/// An inspector label and its adjustment interval.
#[derive(Deserialize)]
pub struct Knob {
    /// Page title.
    pub group: String,
    /// Destination of changes.
    pub key: Key,
    /// Visible label.
    pub label: String,
    /// Display unit.
    pub unit: String,
    /// Initial sample value. Library properties come from the loaded design.
    #[serde(default)]
    pub value: f32,
    /// Slider and keyboard increment.
    pub step: f32,
    /// Lower bound.
    #[serde(default)]
    pub min: f32,
    /// Upper bound.
    #[serde(default)]
    pub max: f32,
}
impl Knob {
    /// Provide one range to the dial and slider.
    pub fn range(&self) -> Spec {
        Spec {
            min: self.min,
            max: self.max,
            step: self.step,
        }
    }
    /// Coordinate on a slider or rotary scale.
    fn fraction(&self, value: f32) -> f32 {
        (value - self.min) / (self.max - self.min)
    }
    /// Adjust either kind of numeric control from the keyboard.
    fn key_value(&self, value: f32, key: &str, increment: f32) -> Option<f32> {
        match key {
            "left" | "down" => Some(value - increment),
            "right" | "up" => Some(value + increment),
            "home" => Some(self.min),
            "end" => Some(self.max),
            _ => None,
        }
    }
}
/// A missing color uses the active theme’s accent at the current appearance.
#[derive(Deserialize)]
pub struct Swatch {
    /// Picker label.
    pub name: String,
    /// Optional fixed RGB override.
    pub color: Option<u32>,
}
/// Embedded inspector content and control specifications.
#[derive(Deserialize)]
pub struct Config {
    /// Names of the component groups.
    pub tabs: [String; SECTIONS],
    /// Sample intervals for the segmented control.
    pub periods: [String; PERIODS],
    /// Choices in the scrollable list.
    pub rows: Vec<String>,
    /// Chart titles.
    pub views: Vec<String>,
    /// Values shared by the chart samples.
    pub metrics: Vec<usize>,
    /// Adjustable parameters in display order.
    pub knobs: Vec<Knob>,
    /// Example geometry.
    pub studio: Studio,
    /// Choices for the tone picker.
    pub swatches: Vec<Swatch>,
    /// Size picker labels.
    pub sizes: Vec<String>,
    /// Starting placement and playback measures shared by all windows.
    #[serde(skip)]
    layout: Layout,
    /// One contiguous range of settings per inspector page.
    #[serde(skip)]
    pub pages: Vec<std::ops::Range<usize>>,
}
impl Config {
    /// The inspector order comes from the sample file, independently of the library enum.
    pub fn index(&self, key: Param) -> usize {
        self.knobs
            .iter()
            .position(|knob| matches!(knob.key, Key::Control(k) if k == key))
            .expect("inspector parameter")
    }

    /// Read a control's bounds and step in display order.
    pub fn knob(&self, key: Param) -> &Knob {
        &self.knobs[self.index(key)]
    }
    /// Supply the same tab labels to layout and painting.
    pub fn labels(&self, navigation: bool) -> &[String] {
        if navigation {
            &self.tabs
        } else {
            &self.periods
        }
    }
}
/// The example supplies its own sizes, labels and sample menu data.
pub fn config() -> &'static Config {
    /// Cached settings for this module.
    static DATA: OnceLock<Config> = OnceLock::new();
    DATA.get_or_init(|| {
        let mut data: Config =
            serde_json::from_str(include_str!("samples.json")).expect("gallery configuration");
        let defaults = Design::default();
        for knob in &mut data.knobs {
            match knob.key {
                Key::Control(k) => {
                    (knob.min, knob.max) = k.bounds();
                    knob.value = defaults[k];
                }
                Key::Example(k) => data.layout.0[k as usize] = knob.value,
            }
            assert!(
                knob.min <= knob.value
                    && knob.value <= knob.max
                    && knob.max > knob.min
                    && knob.step > 0.
            );
        }
        let mut start = 0;
        for group in data.knobs.chunk_by(|a, b| a.group == b.group) {
            assert!(group.len() <= PER_PAGE);
            data.pages.push(start..start + group.len());
            start += group.len();
        }
        data
    })
}

/// Inspector action.
#[derive(Clone, Copy)]
enum Command {
    /// Open a parameter group.
    Page(usize),
    /// Change light or dark appearance.
    Backdrop(usize),
    /// Choose pills or rounded rectangles.
    Round(bool),

    /// Restore the opening values.
    Reset,
    /// Hide the inspector.
    Close,
    /// Toggle reduced motion.
    Reduce,

    /// Expand the numeric controls.
    Tune,
    /// Toggle selection overshoot.
    Bounce,
}
/// View for editing shared appearance parameters.
pub struct Panel {
    /// Untouched launch values used by Reset and double-click.
    pub initial: Settings,
    /// Live parameter values.
    pub current: Settings,
    /// Whether the inspector is open.
    pub shown: bool,
    /// Window position used for drag conversion.
    pub left: f32,
    /// Current hover and press feedback.
    cues: motion::Cues,
    /// Visible adjustment sliders.
    tracks: Vec<track::Track>,
    /// Cached inspector surfaces.
    paint: surface::Paint,
    /// Reduce motion switch.
    switch_handle: track::Track,
    /// Parameter group, theme and shape selectors.
    strips: [track::Track; 3],
    /// Captured selector.
    pressed_strip: Option<usize>,
    /// Focus transitions for active numeric fields.
    editing: [motion::Spring; PER_PAGE],
    /// Visibility of the active parameter group.
    page_fade: motion::Spring,
    /// Destination page.
    requested: usize,
    /// Animated corner selection.
    curve: motion::Spring,

    /// Whether detailed adjustments are visible.
    pub tuning: bool,
    /// Disclosure transition.
    drawer: motion::Spring,
    /// A captured turn, independent of ordinary slider scrubbing.
    dial_drag: Option<crate::meter::DialDrag>,
    /// Animated fraction of the rim light range.
    dial: motion::Spring,
    /// Animated light and dark theme mix.
    night: motion::Spring,
    /// Previous update time.
    last: Instant,
    /// Visible parameter group.
    pub page: usize,
    /// Captured parameter and initial value.
    pub dragging: Option<(usize, f32)>,
    /// Text editors for numeric input.
    pub fields: Vec<Entity<TextField>>,
    /// Inspector keyboard focus.
    focus: FocusHandle,
    /// Rotary control keyboard focus.
    dial_focus: FocusHandle,
}
impl Panel {
    /// Construct the inspector with default settings.
    pub fn new(design: Design, cx: &mut Context<Self>) -> Self {
        let initial = Settings::new(design);
        let fields = config()
            .knobs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let f = cx.new(|cx| TextField::number(&initial[s.key].to_string(), &s.label, cx));
                cx.observe(&f, move |p, f, cx| {
                    if let Some(value) = parse(i, &f.read(cx).edit.text) {
                        p.current[s.key] = value
                    }
                    cx.notify();
                })
                .detach();
                f
            })
            .collect();
        Self {
            fields,
            focus: cx.focus_handle(),
            dial_focus: cx.focus_handle(),
            initial,
            current: initial,
            shown: true,
            left: config().studio.preview,
            cues: Default::default(),
            paint: Default::default(),
            tracks: (0..PER_PAGE)
                .map(|_| track::Track::new(track::Kind::Slider, 0., 1., 0., 1., Instant::now()))
                .collect(),
            switch_handle: track::Track::new(track::Kind::Switch, 0., 1., 0., 1., Instant::now()),
            strips: std::array::from_fn(|i| {
                track::Track::new(
                    track::Kind::Tab,
                    if i == 2 { design.shape_mix } else { 0. },
                    if i == 0 {
                        (config().pages.len() - 1) as f32
                    } else {
                        1.
                    },
                    0.,
                    1.,
                    Instant::now(),
                )
            }),
            pressed_strip: None,
            editing: [motion::Spring::default(); PER_PAGE],
            page_fade: motion::Spring::at(1.),
            requested: 0,
            curve: motion::Spring::at(design.shape_mix),

            tuning: false,
            drawer: motion::Spring::default(),
            dial_drag: None,
            dial: motion::Spring::at(design.ratio(Bevel)),
            night: motion::Spring::at(design.dark_mix),
            last: Instant::now(),
            page: 0,
            dragging: None,
        }
    }
    /// Update the displayed value and editor together.
    fn set(&mut self, i: usize, value: f32, cx: &mut Context<Self>) {
        let s = &config().knobs[i];
        let value = value.clamp(s.min, s.max);
        self.current[s.key] = value;
        let text = value.to_string();
        if self.fields[i].read(cx).edit.text != text {
            self.fields[i].update(cx, |f, cx| f.set(&text, cx))
        }
        cx.notify();
    }
    /// Choose the active tone.
    pub fn choose_color(&mut self, i: usize, cx: &mut Context<Self>) {
        let theme = self.initial.design.theme;
        self.current.design.theme = config().swatches[i]
            .color
            .map_or(theme, |rgb| theme.with_accent(rgb));
        self.current.color = i;
        cx.notify();
    }
    /// Map a row to its parameter index.
    fn setting(&self, j: usize) -> usize {
        config().pages[self.page].start + j
    }
    /// Identify the hovered or captured parameter.
    pub fn target(&self) -> Option<Key> {
        self.dragging
            .map(|(i, _)| config().knobs[i].key)
            .or_else(|| {
                (0..config().pages[self.page].len())
                    .find(|&j| self.cues.hot(("adjust", j)))
                    .map(|j| config().knobs[self.setting(j)].key)
            })
    }
    /// Cancel incomplete gestures and restore their original values.
    pub fn abort(&mut self, cx: &mut Context<Self>) {
        self.cues.clear();
        if let Some(turn) = self.dial_drag.take() {
            self.set(config().index(Bevel), turn.initial, cx)
        }
        if let Some(row) = self.pressed_strip.take() {
            self.strips[row].cancel()
        }
        self.switch_handle.cancel();
        if let Some((i, old)) = self.dragging.take() {
            self.set(i, old, cx)
        }
    }
    /// Toggle inspector visibility.
    pub fn hide(&mut self, cx: &mut Context<Self>) {
        self.abort(cx);
        self.shown = !self.shown;
        cx.notify()
    }
    /// Apply a settings action.
    fn command(&mut self, c: Command, cx: &mut Context<Self>) {
        match c {
            Command::Close => self.hide(cx),
            Command::Round(b) => self.current.design.rounded = b,

            Command::Tune => self.tuning = !self.tuning,
            Command::Bounce => self.current.design.bounce = !self.current.design.bounce,
            Command::Reduce => self.current.design.reduced = !self.current.design.reduced,
            Command::Page(p) => self.requested = p,
            Command::Backdrop(k) => self.current.design.backdrop = k,
            Command::Reset => {
                let reduced = self.current.design.reduced;
                self.current = self.initial;
                self.current.design.reduced = reduced;
                for (i, s) in config().knobs.iter().enumerate() {
                    self.set(i, self.current[s.key], cx)
                }
            }
        }
        cx.notify()
    }
    /// Map a pointer coordinate to the active slider.
    pub fn scrub(&mut self, x: f32, cx: &mut Context<Self>) {
        let Some((i, _)) = self.dragging else { return };
        let s = &config().knobs[i];
        let (left, width) = rail();
        let t = ((x - self.left - left) / width).clamp(0., 1.);
        self.set(i, s.range().quantize(s.min + (s.max - s.min) * t), cx)
    }

    /// Whether a setting owns the drag.
    pub fn captured(&self) -> bool {
        self.dial_drag.is_some()
            || self.dragging.is_some()
            || self.pressed_strip.is_some()
            || self.switch_handle.down()
    }
    /// Apply a segmented selection.
    fn pick(&mut self, row: usize, i: usize, cx: &mut Context<Self>) {
        self.command(
            match row {
                0 => Command::Page(i),
                1 => Command::Backdrop(i),
                _ => Command::Round(i == 1),
            },
            cx,
        )
    }
    /// Process a drag or release within the inspector.
    pub fn moved(&mut self, x: f32, y: f32, end: bool, cx: &mut Context<Self>) {
        let now = Instant::now();
        if let Some(turn) = self.dial_drag.as_mut() {
            let i = config().index(Bevel);
            let spec = &config().knobs[i];
            let value = turn.turn([x - self.left, y], &spec.range());
            self.dial = motion::Spring::at(spec.fraction(value));
            if end {
                self.dial_drag = None
            }
            if self.current.design[Bevel] != value {
                self.set(i, value, cx)
            }
        } else if let Some(i) = self.pressed_strip {
            let t = &mut self.strips[i];
            if end {
                t.end(x - self.left, now);
                let val = t.selected as usize;
                self.pressed_strip = None;
                self.pick(i, val, cx)
            } else {
                t.drag(x - self.left, now)
            }
        } else if self.switch_handle.down() {
            if end {
                self.switch_handle.end(x - self.left, now);
                self.current.design.reduced = self.switch_handle.selected != 0.
            } else {
                self.switch_handle.drag(x - self.left, now)
            }
        } else if self.dragging.is_some() {
            self.scrub(x, cx);
            if end {
                self.dragging = None
            }
        }
        cx.notify()
    }
    /// Bind an inspector command to a button.
    fn press(
        &self,
        node: gpui::Div,
        id: impl Into<gpui::ElementId>,
        title: impl Into<SharedString>,
        c: Command,
        cx: &Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        widgets::action(
            self.current.design,
            node,
            id,
            title,
            |p| &mut p.cues,
            move |p, cx| p.command(c, cx),
            cx,
        )
    }
}
/// Read a finite number within the specified interval.
pub fn parse(i: usize, text: &str) -> Option<f32> {
    let s = &config().knobs[i];
    text.parse::<f32>()
        .ok()
        .filter(|n| n.is_finite() && (s.min..=s.max).contains(n))
}
/// First center and travel of a switch, with equal clearance at both ends.
pub fn switch_track(d: Design, left: f32) -> (f32, f32) {
    let width = d.content() * d[Toggle];
    let travel = (width - d.inset() - d.switch_thumb()).max(d.inset());
    (left + (width - travel) / 2., travel)
}
/// Left edge and usable span of a slider.
pub fn rail() -> (f32, f32) {
    let u = &config().studio;
    let left = u.margin + u.thumb / 2.;
    (left, u.width - left * 2.)
}
/// Maximum rows visible in a parameter group.
pub const PER_PAGE: usize = 8;
/// Position of the theme, corner and adjustment selectors.
pub fn strip_top(i: usize) -> f32 {
    let u = &config().studio;
    let first = u.line + u.nav + u.margin;
    match i {
        1 => first,
        2 => first + u.nav + u.gap,
        _ => first + 3. * u.nav + 4. * u.gap,
    }
}
/// Center of the disclosure between persistent and detailed settings.
pub fn tune_y() -> f32 {
    let u = &config().studio;
    strip_top(2) + u.nav * 1.5 + 2. * u.gap
}
/// Top of an adjustment row.
pub fn row_top(j: usize) -> f32 {
    let u = &config().studio;
    strip_top(0) + u.nav + u.margin + j as f32 * u.row
}
/// Dial center in inspector coordinates.
pub fn dial_center() -> [f32; 2] {
    let u = &config().studio;
    [
        u.width / 2.,
        (strip_top(0) + u.height - u.margin - u.nav) / 2.,
    ]
}
impl Render for Panel {
    /// Lay out the current settings and advance any active transitions.
    fn render(&mut self, win: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let conf = config();
        let u = &conf.studio;
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.last).as_secs_f32();
        self.last = now;
        let (left, width) = rail();
        let pad = u.margin;
        let inner = u.width - 2. * pad;
        let d = self.current.design;
        d.response(&mut self.curve, f32::from(d.rounded), dt);

        d.response(&mut self.night, f32::from(d.dark()), dt);
        d.response(&mut self.drawer, f32::from(self.tuning), dt);
        let dial_index = conf.index(Bevel);
        let spec = &conf.knobs[dial_index];
        let dial_goal = spec.fraction(d[Bevel]);
        d.response(&mut self.dial, dial_goal, dt);
        let reveal = self.drawer.value.clamp(0., 1.);
        // The inspector uses the live theme and lighting in its own fixed-size column.
        let mut skin = d;
        skin.shape_mix = self.curve.value.clamp(0., 1.);
        skin.dark_mix = self.night.value.clamp(0., 1.);
        let defaults = Design::default();
        for k in [Clearance, Pad, Gap, Toggle] {
            skin[k] = defaults[k];
        }
        skin[Icon] = u.nav / (1. + 4. * skin.ratio(Clearance));
        skin[Font] = u.caption;
        skin[Line] = 1.;
        skin[ThumbW] = 1.;
        skin[ThumbH] = 1.;
        skin[Rail] = u.slider;
        let (grey, ink, divider, base) =
            (skin.muted(), skin.ink(), paper::line(skin), skin.paper());
        self.paint.begin(skin);
        let mut running = self.cues.advance(d, now)
            || self.curve.moving()
            || self.night.moving()
            || self.drawer.moving()
            || self.dial.moving();
        if self.page != self.requested {
            if d.reduced || self.page_fade.value <= 0.04 {
                self.page = self.requested;
                self.page_fade = motion::Spring::at(if d.reduced { 1. } else { 0. });
                self.page_fade.goal = 1.;
            } else {
                self.page_fade.goal = 0.;
                d.motion().apply(&mut self.page_fade, dt);
            }
        } else {
            d.response(&mut self.page_fade, 1., dt)
        }
        running |= self.page_fade.moving();
        let nav = u.nav;
        let mut pane = div()
            .id("tuning")
            .track_focus(&self.focus)
            .size_full()
            .relative()
            .bg(rgb(base))
            .border_l_1()
            .border_color(rgb(divider))
            .text_color(rgb(ink))
            .text_size(px(u.font))
            .line_height(px(u.line))
            .on_key_down(cx.listener(|p, e: &KeyDownEvent, _, cx| {
                if e.keystroke.key == "escape" {
                    p.abort(cx);
                    cx.stop_propagation()
                }
            }))
            .child(
                place(pad, u.line, inner / 2., nav)
                    .flex()
                    .items_center()
                    .text_size(px(u.line))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Inspector"),
            )
            .child(self.press(
                widgets::text_action(
                    [u.width - pad - nav * 3., u.line, nav * 2., nav],
                    "Reset",
                    skin,
                    self.cues.values("reset-all"),
                ),
                "reset-all",
                "Reset all",
                Command::Reset,
                cx,
            ))
            .child(self.press(
                widgets::close(
                    &self.paint,
                    [u.width - pad - nav, u.line, nav, nav],
                    skin,
                    self.cues.feel("close"),
                ),
                "close",
                "Hide inspector",
                Command::Close,
                cx,
            ));
        let center = tune_y();
        let toggle = place(pad, center - nav / 2., inner, nav)
            .flex()
            .items_center()
            .font_weight(FontWeight::SEMIBOLD)
            .child("Fine tune")
            .child(widgets::arrow_icon(
                inner - u.gap,
                nav / 2.,
                u.thumb,
                reveal * std::f32::consts::FRAC_PI_2,
                ink,
            ));
        pane = pane
            .child(place(pad, center - nav / 2. - u.gap, inner, 1.).bg(rgb(divider)))
            .child(
                self.press(toggle, "fine", "Fine tune", Command::Tune, cx)
                    .aria_expanded(self.tuning),
            );
        if !self.tuning {
            let [x, y] = dial_center();
            let radius = inner / 3.;
            let id = "bevel-dial";
            let value = d[Bevel];
            let span = radius * 2.;
            let face = crate::meter::knob(
                &self.paint,
                skin,
                [x, y],
                radius,
                self.dial.value,
                self.cues.values(id),
            )
            .id(id)
            .track_focus(&self.dial_focus)
            .tab_stop(true)
            .role(Role::Slider)
            .aria_label(spec.label.clone())
            .aria_min_numeric_value(spec.min as f64)
            .aria_max_numeric_value(spec.max as f64)
            .aria_numeric_value(value as f64)
            .cursor_pointer()
            .focus_visible(|s| {
                s.rounded_full()
                    .border_1()
                    .border_color(rgb(skin.focus_ink()))
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |p, e: &MouseDownEvent, w, cx| {
                    w.focus(&p.dial_focus, cx);
                    let cursor = [e.position.x.as_f32() - p.left, e.position.y.as_f32()];
                    let pivot = u.thumb / 2.;
                    let grab = crate::meter::DialDrag::begin(
                        d,
                        [x, y],
                        cursor,
                        radius,
                        pivot,
                        value,
                        &spec.range(),
                    );
                    if e.click_count == 2 && (cursor[0] - x).hypot(cursor[1] - y) <= radius {
                        p.dial_drag = None;
                        p.set(dial_index, p.initial.design[Bevel], cx)
                    } else {
                        p.dial_drag = grab;
                    }
                    cx.notify()
                }),
            )
            .on_key_down(cx.listener(move |p, e: &KeyDownEvent, _, cx| {
                let Some(v) = spec.key_value(value, &e.keystroke.key, spec.step) else {
                    return;
                };
                p.set(dial_index, v, cx);
                cx.stop_propagation()
            }));
            pane = pane
                .child(motion::feedback(face, id, |p| &mut p.cues, cx))
                .child(
                    place(x - radius, y - span / 2. - nav, span, nav)
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_color(rgb(grey))
                        .font_weight(FontWeight::MEDIUM)
                        .child(spec.label.clone()),
                )
                .child(
                    place(pad, y + radius + u.gap, inner, nav)
                        .flex()
                        .justify_center()
                        .items_center()
                        .text_size(px(u.line))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(format!("{value:.0}%")),
                )
                .child(
                    place(pad, y + radius + u.gap + nav, inner, nav)
                        .flex()
                        .justify_center()
                        .items_center()
                        .text_color(rgb(grey))
                        .text_size(px(u.caption))
                        .child("Drag around the dial"),
                );
        }
        for i in 0..3 {
            if i == 0 && !self.tuning {
                continue;
            }
            let names: Vec<String> = match i {
                0 => conf
                    .pages
                    .iter()
                    .map(|g| conf.knobs[g.start].group.clone())
                    .collect(),
                1 => ["Light", "Dark"].map(String::from).to_vec(),
                _ => ["Pill", "Rounded"].map(String::from).to_vec(),
            };
            let y = strip_top(i);
            let caption = if i != 0 { inner / 3. } else { 0. };
            if i != 0 {
                pane = pane.child(place(pad, y, caption, nav).flex().items_center().child(
                    match i {
                        1 => "Theme",
                        _ => "Corners",
                    },
                ));
            }
            let spec =
                widgets::Strip::new([pad + caption, y, inner - caption, nav], skin, names.len());
            let t = &mut self.strips[i];
            spec.attach(t, skin);
            let next = match i {
                0 => self.requested,
                1 => d.backdrop,
                _ => usize::from(d.rounded),
            };
            if !t.down() && t.selected != next as f32 {
                t.choose(next as f32)
            }
            t.update(now);
            running |= t.moving();
            let view = spec.paint(&self.paint, t, &names, 1., true, |n| {
                self.cues.values(("option", i * PER_PAGE + n)).0
            });
            pane = pane.child(view);
            for (n, name) in names.iter().enumerate() {
                let [x, y, width, h] = spec.cell(n);
                let key = ("option", i * PER_PAGE + n);
                let btn = place(x, y, width, h)
                    .id(key)
                    .aria_label(name.clone())
                    .role(Role::Tab)
                    .aria_selected(n == next)
                    .cursor_pointer()
                    .focusable()
                    .tab_stop(true)
                    .focus_visible(|s| {
                        s.rounded(px(skin.radius(width.min(h))))
                            .border_1()
                            .border_color(rgb(skin.focus_ink()))
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |p, e: &MouseDownEvent, w, cx| {
                            w.focus(&p.focus, cx);
                            p.pressed_strip = Some(i);
                            p.strips[i].begin(e.position.x.as_f32() - p.left, Instant::now());
                            cx.notify()
                        }),
                    )
                    .on_key_down(cx.listener(move |p, e: &KeyDownEvent, _, cx| {
                        let select = match e.keystroke.key.as_str() {
                            "space" | "enter" => n,
                            "left" => n.saturating_sub(1),
                            "right" => (n + 1).min(p.strips[i].end as usize),
                            _ => return,
                        };
                        p.pick(i, select, cx);
                        cx.stop_propagation()
                    }));
                pane = pane.child(motion::feedback(btn, key, |p| &mut p.cues, cx))
            }
        }
        if self.tuning {
            let alpha = self.page_fade.value.clamp(0., 1.) * reveal;
            let mut rows =
                place(0., (1. - alpha) * u.gap, u.width, row_top(PER_PAGE)).opacity(alpha);
            for j in 0..conf.pages[self.page].len() {
                let i = self.setting(j);
                let s = &conf.knobs[i];
                let y = row_top(j);
                let val = self.current[s.key];
                let p = s.fraction(val);
                let valid = parse(i, &self.fields[i].read(cx).edit.text).is_some();
                let box_width = u.nav * 2.;
                let tx = pad + inner - box_width - u.nav;
                let unit = if valid { s.unit.clone() } else { "!".into() };
                let ink = if valid { grey } else { 0x272727 };
                let center = u.row - u.gap * 2.;
                let held = self.dragging.is_some_and(|(k, _)| k == i);
                let handle = &mut self.tracks[j];
                handle.design = skin;
                handle.start = left;
                handle.step = width;
                handle.mirror_slider(p, held, now);
                running |= handle.moving();

                let (hot, _) = self.cues.values(("adjust", j));
                let track = place(0., y + center - u.thumb * 0.75, u.width, u.thumb * 1.5)
                    .id(("adjust", j))
                    .role(Role::Slider)
                    .aria_label(s.label.clone())
                    .aria_numeric_value(val.into())
                    .aria_min_numeric_value(s.min.into())
                    .aria_max_numeric_value(s.max.into())
                    .aria_numeric_value_step(s.step.into())
                    .focusable()
                    .tab_stop(true)
                    .cursor_pointer()
                    .focus_visible(|v| v.border_b_1().border_color(rgb(skin.focus_ink())))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |p, e: &MouseDownEvent, w, cx| {
                            w.focus(&p.focus, cx);
                            if e.click_count == 2 {
                                p.set(i, p.initial[s.key], cx)
                            } else {
                                p.dragging = Some((i, p.current[s.key]));
                                p.scrub(e.position.x.as_f32(), cx)
                            }
                        }),
                    )
                    .on_key_down(cx.listener(move |p, e: &KeyDownEvent, _, cx| {
                        let inc = s.step * if e.keystroke.modifiers.shift { 10. } else { 1. };
                        let Some(n) = s.key_value(val, &e.keystroke.key, inc) else {
                            return;
                        };
                        p.set(i, n, cx);
                        cx.stop_propagation()
                    }));
                rows = rows.child(widgets::slider(&self.paint, handle, y + center, hot));
                let focused =
                    gpui::Focusable::focus_handle(self.fields[i].read(cx), cx).is_focused(win);
                d.response(&mut self.editing[j], if focused { 1. } else { 0. }, dt);
                running |= self.editing[j].moving();
                let track = motion::feedback(track, ("adjust", j), |p| &mut p.cues, cx);
                rows = rows
                    .child(
                        place(pad, y, tx - pad, u.line)
                            .child(if valid {
                                s.label.clone()
                            } else {
                                format!("{}  ({}–{})", s.label, s.min, s.max)
                            })
                            .when(!valid, |v| v.text_size(px(u.caption)).text_color(rgb(ink))),
                    )
                    .child(
                        widgets::Input {
                            prefix: None,
                            suffix: None,
                            field: self.fields[i].clone(),
                            valid,
                            focus: self.editing[j].value,
                        }
                        .paint(
                            &self.paint,
                            skin,
                            [tx, y - u.gap / 2., box_width, u.line + u.gap],
                            cx,
                        )
                        .text_color(rgb(ink)),
                    )
                    .child(
                        place(tx + box_width + u.gap / 2., y, u.nav, u.line)
                            .text_size(px(u.caption))
                            .text_color(rgb(ink))
                            .child(unit),
                    )
                    .child(track);
            }
            pane = pane.child(rows);
            let col = inner / 3.;
            let bottom = row_top(PER_PAGE) + u.gap;
            pane = pane.child(place(pad, bottom, inner, 1.).bg(rgb(divider)));
            for (n, (key, value)) in [
                ("Content", d.content()),
                ("Inset", d.inset()),
                ("Row", d.row()),
            ]
            .into_iter()
            .enumerate()
            {
                let x = pad + n as f32 * col;
                pane = pane
                    .child(
                        place(x, bottom + u.gap, col, u.line)
                            .text_size(px(u.caption))
                            .text_color(rgb(grey))
                            .child(key),
                    )
                    .child(
                        place(x, bottom + u.gap + u.line, col, u.line)
                            .font_weight(FontWeight::MEDIUM)
                            .child(format!("{value:.1} pt")),
                    );
            }
        }
        let cy = u.height - pad - u.nav / 2.;
        let bounce = place(pad, cy - nav / 2., inner / 2., nav)
            .flex()
            .gap(px(u.gap))
            .items_center()
            .child(
                self.paint
                    .face(
                        [0., (nav - u.thumb) / 2., u.thumb, u.thumb],
                        skin.radius(u.thumb),
                        surface::Finish::Accent,
                        if d.bounce { 1. } else { 0. },
                        self.cues.values("bounce"),
                    )
                    .when(d.bounce, |v| {
                        v.child(widgets::check_mark(
                            u.thumb / 2.,
                            u.thumb / 2.,
                            u.thumb,
                            skin.on_accent(),
                            skin,
                        ))
                    }),
            )
            .pl(px(u.thumb + u.gap))
            .child("Tab bounce");
        pane = pane.child(
            self.press(bounce, "bounce", "Tab bounce", Command::Bounce, cx)
                .aria_toggled(if d.bounce {
                    gpui::Toggled::True
                } else {
                    gpui::Toggled::False
                }),
        );
        let t = &mut self.switch_handle;
        t.design = skin;
        let sw = skin.content() * skin[Toggle];
        let x = u.width - pad - sw;
        (t.start, t.step) = switch_track(skin, x);
        let v = f32::from(d.reduced);
        if !t.down() && t.selected != v {
            t.choose(v)
        }
        t.update(now);
        running |= t.moving();
        let key = "reduce";
        let hot = self.cues.values(key).0;
        let button = place(x, cy - nav / 2., sw, nav)
            .id(key)
            .cursor_pointer()
            .focusable()
            .tab_stop(true)
            .aria_label("Reduce motion")
            .role(Role::Switch)
            .aria_toggled(if d.reduced {
                gpui::Toggled::True
            } else {
                gpui::Toggled::False
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|p, e: &MouseDownEvent, w, cx| {
                    w.focus(&p.focus, cx);
                    p.switch_handle
                        .begin(e.position.x.as_f32() - p.left, Instant::now());
                    cx.notify()
                }),
            )
            .on_key_down(cx.listener(|p, e: &KeyDownEvent, _, cx| {
                if matches!(e.keystroke.key.as_str(), "enter" | "space") {
                    p.command(Command::Reduce, cx);
                    cx.stop_propagation()
                }
            }));
        pane = pane
            .child(
                place(pad + inner / 2., cy - nav / 2., inner / 2. - sw, nav)
                    .flex()
                    .items_center()
                    .child("Reduce motion"),
            )
            .child(widgets::switch(&self.paint, t, cy, hot))
            .child(motion::feedback(button, key, |p| &mut p.cues, cx));
        self.paint.end(win);
        if running && win.is_visible() {
            win.request_animation_frame();
        }
        pane
    }
}

/// Regression checks.
#[cfg(test)]
mod tests {
    use super::*;
    /// All settings have valid input ranges and reset values.
    #[test]
    fn all_settings_have_valid_input_ranges_and_reset_values() {
        let d = Settings::new(Design::default());
        for (i, s) in config().knobs.iter().enumerate() {
            assert_eq!(parse(i, &s.value.to_string()), Some(d[s.key]));
            assert_eq!(parse(i, &s.min.to_string()), Some(s.min));
            assert_eq!(parse(i, &s.max.to_string()), Some(s.max));
            assert!(parse(i, "NaN").is_none() && parse(i, "").is_none());
        }
    }
    /// Geometry fits and motion stays finite at extremes.
    #[test]
    fn geometry_fits_and_motion_stays_finite_at_extremes() {
        for upper in [false, true] {
            let mut settings = Settings::new(Design::default());
            for s in &config().knobs {
                settings[s.key] = if upper { s.max } else { s.min }
            }
            let d = settings.design;
            assert!(d.row() >= d.content() && d.outer() > d.row());
            assert!((d.row() + 2. * d.inset() - d.outer()).abs() < 1e-4);
            let mut spring = motion::Spring::at(0.);
            spring.goal = 1.;
            for _ in 0..600 {
                d.motion().apply(&mut spring, 1. / 60.);
                assert!(spring.value.is_finite())
            }
            assert!(!spring.moving());
        }
    }
}
