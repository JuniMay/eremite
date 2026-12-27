//! Control layout, drawing, pointer feedback and accessible actions.
use super::*;
use crate::field::TextField;
use crate::{
    design::{Design, Param::*},
    motion::Cues,
    surface::{Finish, Paint},
    track::Track,
};
use gpui::{AnyElement, ElementId, Entity, PathBuilder, SharedString, canvas, point};
/// Left, top, width and height in logical points.
pub type Rect = [f32; 4];

/// A selection strip reserves one gutter on each side.
#[derive(Clone, Copy)]
pub struct Strip {
    /// Outer bounds.
    pub rect: Rect,
    /// Space allocated to each segment.
    pub step: f32,
    /// Horizontal center of the first segment.
    pub start: f32,
    /// Clearance between the track and selection.
    pub inset: f32,
}
impl Strip {
    /// Divide an inset rectangle into equal hit regions.
    pub fn new(rect: Rect, d: Design, count: usize) -> Self {
        let [x, _, width, h] = rect;
        let inset = d.tab_inset(h).min(width / 2.);
        let step = (width - 2. * inset) / count.max(1) as f32;
        Self {
            rect,
            step,
            start: x + inset + step / 2.,
            inset,
        }
    }
    /// Translate labels, handle and hit boxes while keeping the track stationary.
    pub fn scrolled(mut self, offset: f32) -> Self {
        self.start -= offset;
        self
    }
    /// Horizontal limits that keep a whole tab visible in the viewport.
    pub fn reveal(self, index: usize, offset: f32) -> f32 {
        let view = self.rect[2] - 2. * self.inset;
        let left = index as f32 * self.step;
        offset.clamp((left + self.step - view).max(0.).min(left), left)
    }
    /// Apply this strip’s metrics to the supplied track.
    pub fn attach(self, t: &mut Track, d: Design) {
        t.tab_height = Some(self.rect[3] - 2. * self.inset);
        t.start = self.start;
        t.step = self.step;
        t.design = d;
    }
    /// Bounds of a segment by index.
    pub fn cell(self, index: usize) -> Rect {
        let [_, y, _, h] = self.rect;
        [
            self.start + self.step * (index as f32 - 0.5),
            y + self.inset,
            self.step,
            h - 2. * self.inset,
        ]
    }
    /// Draw the control and its contents.
    pub fn paint(
        self,
        paint: &Paint,
        t: &Track,
        names: &[String],
        active: f32,
        own_well: bool,
        hover: impl Fn(usize) -> f32,
    ) -> gpui::Div {
        let [_, y, _, h] = self.rect;
        let cy = y + h / 2.;
        let mut layer = group();
        if own_well {
            layer = layer.child(paint.bed(self.rect, t, 0.))
        }
        let heat = (0..names.len()).map(hover).collect();
        // A selection scrolling past an end must leave the outer gutter clear.
        let local = t.center() - self.rect[0];
        let visible = local.min(self.rect[2] - local) + self.step / 2. - self.inset;
        let fade = (visible / self.inset.max(f32::EPSILON)).clamp(0., 1.);
        layer
            .child(paint.handle(t, cy, 0.).opacity(active.clamp(0., 1.) * fade))
            .child(track::labels(names, t, cy, heat))
    }
}

/// A positioned container covering its parent.
pub fn group() -> gpui::Div {
    div().absolute().top_0().left_0().size_full()
}
/// Draw a rail and a raised thumb.
pub fn slider(paint: &Paint, t: &Track, y: f32, hover: f32) -> gpui::Div {
    let d = t.design;
    let r = d[Rail] / 2.;
    let half = d.content() * d[ThumbW] / 2.;
    let left = t.start - half;
    let width = t.end * t.step + half * 2.;
    group()
        .child(paint.layer([left, y - r, width, r * 2.], r, Finish::Well))
        .child(paint.layer(
            [left, y - r, t.center() - left, r * 2.],
            r,
            Finish::AccentBar,
        ))
        .child(paint.handle(t, y, hover))
}
/// Draw a two-state track and thumb.
pub fn switch(paint: &Paint, t: &Track, y: f32, hover: f32) -> gpui::Div {
    let d = t.design;
    let h = d.content() + d.inset();
    let w = d.switch_width();
    let x = t.start + t.step / 2. - w / 2.;
    group()
        .child(paint.bed([x, y - h / 2., w, h], t, hover))
        .child(paint.handle(t, y, hover))
}

/// An editable field with optional leading and trailing content.
pub struct Input {
    /// Persistent edit state.
    pub field: Entity<TextField>,
    /// Whether the current text satisfies the host’s validation.
    pub valid: bool,
    /// Displayed focus emphasis.
    pub focus: f32,
    /// Content before the editor.
    pub prefix: Option<AnyElement>,
    /// Content after the editor.
    pub suffix: Option<AnyElement>,
}
impl Input {
    /// Horizontal gutters and accessory spacing shared by measurement and painting.
    fn spacing(d: Design, h: f32) -> (f32, f32) {
        let pad = d.pad().min(h * metrics::MAX_GUTTER);
        (pad + d.inset().min(h / 2.) / 2., pad)
    }
    /// Minimum width for the measured string, caret and optional suffix.
    pub fn measured_width(d: Design, height: f32, text: f32, suffix: f32) -> f32 {
        let (gutter, gap) = Self::spacing(d, height);
        (gutter * 2.
            + text
            + crate::field::CARET_WIDTH
            + if suffix > 0. { suffix + gap } else { 0. })
        .ceil()
    }
    /// Draw the same inset and text gutters for an editable field and a read-only value.
    pub fn surface(paint: &Paint, d: Design, rect: Rect, focus: f32) -> gpui::Div {
        let h = rect[3];
        let inset = d.inset().min(h / 2.);
        let row = h - 2. * inset;
        let (gutter, pad) = Self::spacing(d, h);
        paint
            .well(rect, row, focus)
            .flex()
            .items_center()
            .px(px(gutter))
            .gap(px(pad))
    }
    /// Draw the control and its contents.
    pub fn paint(self, paint: &Paint, d: Design, rect: Rect, cx: &mut gpui::App) -> gpui::Div {
        TextField::apply_design(&self.field, d, cx);
        Self::surface(paint, d, rect, if self.valid { self.focus } else { -1. })
            .children(self.prefix)
            .child(div().flex_1().min_w_0().h_full().child(self.field))
            .children(self.suffix)
    }
}
/// A release in the same frame as the press still produces one complete impulse.
pub fn action<T: 'static>(
    d: Design,
    node: gpui::Div,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    cues: fn(&mut T) -> &mut Cues,
    run: impl Fn(&mut T, &mut Context<T>) + Clone + 'static,
    cx: &Context<T>,
) -> gpui::Stateful<gpui::Div> {
    let key = id.into();
    let click = run.clone();
    let key_press = key.clone();
    let v = node
        .id(key.clone())
        .role(Role::Button)
        .aria_label(label)
        .cursor_pointer()
        .focusable()
        .tab_stop(true)
        .focus_visible(|s| s.border_1().border_color(rgb(d.focus_ink())))
        .on_click(cx.listener(move |p, _, _, cx| {
            cx.stop_propagation();
            click(p, cx)
        }))
        .on_key_down(cx.listener(move |p, e: &KeyDownEvent, _, cx| {
            if matches!(e.keystroke.key.as_str(), "enter" | "space") {
                cx.stop_propagation();
                cues(p).tap(&key_press);
                run(p, cx)
            }
        }));
    motion::feedback(v, key, cues, cx)
}
/// Match the other buttons when the view supplies a common corner reference.
pub fn close(paint: &Paint, rect: Rect, d: Design, fx: impl Into<motion::Feel>) -> gpui::Div {
    let size = rect[3];
    let radius = if d.uniform_corners() {
        d.button_radius(size)
    } else {
        size / 2.
    };
    paint.face(rect, radius, Finish::Close, 1., fx).child(cross(
        size,
        surface::blend(d.control_ink(), d.paper(), d.ratio(Hover)),
    ))
}
/// A text-only action with press travel.
pub fn text_action(rect: Rect, name: &'static str, d: Design, fx: (f32, f32)) -> gpui::Div {
    let [x, y, w, h] = rect;
    let ink = surface::blend(
        d.action_ink(),
        d.ink(),
        fx.0 * d.ratio(Hover) + fx.1 * d.lighting().feedback,
    );
    place(x, y + fx.1 * d.inset() / 2., w, h)
        .flex()
        .items_center()
        .justify_center()
        .font_weight(d.weight())
        .text_color(rgb(ink))
        .child(name)
}
/// A color sample following the current corner choice.
pub fn chip(paint: &Paint, rect: Rect, d: Design, c: u32) -> gpui::Div {
    paint.wash(rect, d.radius(rect[3].min(rect[2])), c, 1.)
}

/// Regression checks.
#[cfg(test)]
mod tests {
    use super::*;
    /// All strip sizes have the same physical clearance.
    #[test]
    fn all_strip_sizes_have_the_same_physical_clearance() {
        for count in [2, 3, 4, 8] {
            let mut d = Design::default();
            for scale in [0.8, 1., 1.7] {
                d[Icon] = 16. * scale;
                d[Font] = 13. * scale;
                let w = 79. * scale * count as f32 + 2. * d.inset();
                let h = d.outer();
                let g = Strip::new([11., 20., w, h], d, count);
                let a = g.cell(0);
                let b = g.cell(count - 1);
                for p in [
                    a[0] - 11.,
                    w + 11. - b[0] - b[2],
                    a[1] - 20.,
                    h + 20. - a[1] - a[3],
                ] {
                    assert!((p - d.inset()).abs() < 0.0002)
                }
            }
        }
    }
    /// Handles render on the shared surface.
    #[test]
    fn handles_render_on_the_shared_surface() {
        let t = Track::new(track::Kind::Slider, 10., 20., 0., 6., Instant::now());
        assert!(surface::handle_image(&t).width() > 0)
    }
}

/// Checks for lifted tests.
#[cfg(test)]
mod lifted_tests {
    use super::*;
    /// Held selection preserves sibling and viewport clearance.
    #[test]
    fn held_selection_preserves_sibling_and_viewport_clearance() {
        let (margin, width, gap) = (22., 348., 8.);
        let d = Design::default();
        for count in [2, 3, 4] {
            let spec = Strip::new([margin, 0., width - 2. * margin, d.outer()], d, count);
            for index in [0., count as f32 - 1.] {
                let mut track = Track::new(
                    track::Kind::Tab,
                    index,
                    count as f32 - 1.,
                    0.,
                    1.,
                    Instant::now(),
                );
                spec.attach(&mut track, d);
                let rest = track.size();
                let center = track.center();
                track.lift.value = 1.;
                let (w, h) = track.size();
                assert_eq!((w, h), rest);
                assert!(
                    track.center() - w / 2. >= d.inset()
                        && track.center() + w / 2. <= width - d.inset(),
                    "pressed tab {} outside panel at {}",
                    w,
                    center
                );
                assert!((h - d.outer()) / 2. <= gap - d.inset(), "adjacent row hit");
                assert_eq!(track.center(), center);
                track.lift.value = 0.;
                assert_eq!(track.size(), rest)
            }
        }
    }
}

/// Rounded symbols and the shared icon renderer.
pub use crate::icons::{Symbol, symbol};
/// Vector paths share a square box, so labels never move on rotation.
pub fn mark<const N: usize>(
    x: f32,
    y: f32,
    extent: f32,
    angle: f32,
    ink: u32,
    strokes: &[[f32; 4]; N],
) -> impl IntoElement + use<N> {
    let strokes = *strokes;
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            let (sn, co) = angle.sin_cos();
            let pos = |x: f32, y: f32| {
                point(
                    b.center().x + px(extent * (x * co - y * sn)),
                    b.center().y + px(extent * (x * sn + y * co)),
                )
            };
            let mut path = PathBuilder::stroke(px(extent * metrics::MARK_STROKE));
            for [a, b, c, d] in &strokes {
                path.move_to(pos(*a, *b));
                path.line_to(pos(*c, *d));
            }
            if let Ok(path) = path.build() {
                w.paint_path(path, rgb(ink))
            }
        },
    )
    .absolute()
    .top(px(y - extent / 2.))
    .left(px(x - extent / 2.))
    .size(px(extent))
}
/// Two crossing strokes for a close button.
pub fn cross(extent: f32, ink: u32) -> impl IntoElement {
    symbol(
        Symbol::Close,
        extent / 2.,
        extent / 2.,
        extent * metrics::CLOSE_GLYPH,
        ink,
    )
}
/// Length-weighted center of the two strokes.
fn check_center(path: &[[f32; 4]]) -> (f32, f32) {
    let (mut sx, mut sy, mut mass) = (0., 0., 0.);
    for &[a, b, c, d] in path {
        let w = (a - c).hypot(b - d);
        mass += w;
        sx += w * (a + c) / 2.;
        sy += w * (b + d) / 2.;
    }
    (sx / mass, sy / mass)
}
/// Draw a centered check inside an icon box.
pub fn check_mark(x: f32, y: f32, s: f32, ink: u32, d: Design) -> impl IntoElement {
    let path = d.style().check_path;
    let (mx, my) = check_center(&path);
    mark(
        x + s * (d.ratio(WeightX) - mx),
        y + s * (d.ratio(WeightY) - my),
        s,
        0.,
        ink,
        &path,
    )
}
/// Rotate a disclosure chevron around its fixed center.
pub fn arrow_icon(x: f32, y: f32, s: f32, angle: f32, ink: u32) -> impl IntoElement {
    symbol(Symbol::Chevron, x, y, s, ink)
        .with_transformation(gpui::Transformation::rotate(gpui::radians(angle)))
}
/// Measure the chosen font on this display. Give text and icons the same
/// baseline box, with symmetric leading above the ascent and below descent.
pub fn measured_line(w: &Window, font: SharedString, pt: f32) -> f32 {
    let mut f = w.text_style().font();
    f.family = font;
    let run = gpui::TextRun {
        len: 2,
        font: f,
        color: rgb(0).into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    let line = w
        .text_system()
        .shape_line("Hg".into(), px(pt), &[run], None);
    (line.ascent + line.descent).as_f32()
}

/// A left-aligned text line in an explicit rectangle.
pub fn text([x, y, w, h]: Rect, value: impl Into<SharedString>) -> gpui::Div {
    place(x, y, w, h).flex().items_center().child(value.into())
}
/// A label centered on a point.
pub fn center(x: f32, y: f32, w: f32, h: f32, value: impl Into<SharedString>) -> gpui::Div {
    text([x - w / 2., y - h / 2., w, h], value).justify_center()
}
/// A check indicator sized by its own bounds. The caller may include a
/// label in the hit area by attaching the action to the containing row.
pub fn checkbox(
    paint: &Paint,
    d: Design,
    rect: Rect,
    checked: f32,
    feel: motion::Feel,
) -> gpui::Div {
    let [_, _, w, h] = rect;
    let size = w.min(h);
    let t = checked.clamp(0., 1.);
    paint
        .face(rect, d.radius(size), Finish::Accent, t, feel)
        .child(place(0., 0., w, h).opacity(t).child(check_mark(
            w / 2.,
            h / 2.,
            size * t,
            d.on_accent(),
            d,
        )))
}

/// Visual emphasis for a push button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonVariant {
    /// Raised neutral surface.
    Standard,
    /// High-contrast action surface.
    Primary,
}
/// A button with optional per-control metrics. The view owns the action and feedback.
pub struct Button {
    /// Text shown on the control.
    title: SharedString,
    /// Surface emphasis.
    variant: ButtonVariant,
    /// Explicit height when the host overrides the shared measure.
    height: Option<f32>,
}
impl Button {
    /// Start with the current design's control height and neutral finish.
    pub fn new(title: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            variant: ButtonVariant::Standard,
            height: None,
        }
    }
    /// Set visual emphasis.
    pub fn variant(mut self, variant: ButtonVariant) -> Self {
        self.variant = variant;
        self
    }
    /// Override the control height in logical points.
    pub fn height(mut self, height: f32) -> Self {
        self.height = Some(height);
        self
    }
    /// Return the rectangle shared by painting and hit testing.
    pub fn bounds(&self, d: Design, [x, y]: [f32; 2], width: f32) -> Rect {
        [x, y, width, self.height.unwrap_or_else(|| d.outer())]
    }
    /// Draw at the supplied origin using the enclosing paint pass.
    pub fn paint(
        self,
        paint: &Paint,
        d: Design,
        origin: [f32; 2],
        width: f32,
        feel: motion::Feel,
    ) -> gpui::Div {
        let rect = self.bounds(d, origin, width);
        button(
            paint,
            d,
            rect,
            self.title,
            self.variant == ButtonVariant::Primary,
            feel,
        )
    }
}
/// A raised action that travels under pressure. Use the primary treatment
/// for the prominent action and attach input with [action].
pub fn button(
    paint: &Paint,
    d: Design,
    rect: Rect,
    title: impl Into<SharedString>,
    primary: bool,
    feel: motion::Feel,
) -> gpui::Div {
    let height = rect[3];
    let finish = if primary {
        Finish::Primary
    } else {
        Finish::Action
    };
    paint
        .face(rect, d.button_radius(height), finish, 1., feel)
        .flex()
        .items_center()
        .justify_center()
        .font_weight(d.weight())
        .text_color(rgb(if primary {
            d.key_ink()
        } else {
            d.control_ink()
        }))
        .child(
            div()
                .relative()
                .top(px(d.press_offset(height, feel.pressure)))
                .child(title.into()),
        )
}
/// A latching button. Bind the same selected state to the animation and the accessible toggle.
pub fn toggle(
    paint: &Paint,
    d: Design,
    rect: Rect,
    label: impl Into<SharedString>,
    progress: f32,
    feel: motion::Feel,
) -> gpui::Div {
    let [_, _, width, height] = rect;
    let amount = progress.clamp(0., 1.);
    let y = height / 2. + d.press_offset(height, feel.pressure);
    paint
        .face(rect, d.button_radius(height), Finish::Toggle, amount, feel)
        .child(
            center(width / 2., y, width, height, label)
                .font_weight(d.weight())
                .text_color(rgb(surface::blend(d.control_ink(), d.key_ink(), amount))),
        )
}
/// A latching pin button. Selection persists after release and drives
/// the icon rotation, recessed rim and contrast of the foreground together.
pub fn pin(
    paint: &Paint,
    d: Design,
    rect: Rect,
    title: impl Into<SharedString>,
    progress: f32,
    feel: motion::Feel,
) -> gpui::Div {
    let [_, _, pin_w, h] = rect;
    let p = progress.clamp(0., 1.);
    let icon = d[Icon].min(h).min(pin_w / 2.);
    let pin_y = h / 2. + d.press_offset(h, feel.pressure);
    let pin_tone = d.key_ink();
    paint
        .face(rect, d.button_radius(h), Finish::Toggle, p, feel)
        .child(mark(
            pin_w * metrics::PIN_CENTER,
            pin_y,
            icon,
            -std::f32::consts::FRAC_PI_4 * p,
            surface::blend(d.control_ink(), pin_tone, p),
            &[
                [-0.24, -0.34, 0.24, -0.34],
                [-0.18, -0.34, -0.18, 0.],
                [0.18, -0.34, 0.18, 0.],
                [-0.18, 0., -0.32, 0.14],
                [0.18, 0., 0.32, 0.14],
                [-0.32, 0.14, 0.32, 0.14],
                [0., 0.14, 0., 0.42],
            ],
        ))
        .child(
            center(
                pin_w * metrics::PIN_LABEL[0],
                pin_y,
                pin_w * metrics::PIN_LABEL[1],
                h,
                title,
            )
            .font_weight(d.weight())
            .text_color(rgb(surface::blend(d.control_ink(), pin_tone, p))),
        )
}
/// A disclosure header with a fixed icon box. The same open fraction can
/// be used to size and fade the body.
pub fn disclosure(
    d: Design,
    rect: Rect,
    label: impl Into<SharedString>,
    font: f32,
    progress: f32,
    feel: motion::Feel,
) -> gpui::Div {
    let [x, y, w, h] = rect;
    let ink = surface::blend(
        d.ink(),
        d.action_ink(),
        feel.hover * metrics::ACTION_FEEDBACK[0] + feel.pressure * metrics::ACTION_FEEDBACK[1],
    );
    place(x, y, w, h)
        .child(
            text(
                [
                    d.pad() + d.inset(),
                    0.,
                    (w - 2. * d.pad() - d[Icon]).max(0.),
                    h,
                ],
                label,
            )
            .font_weight(FontWeight::SEMIBOLD)
            .text_size(px(font))
            .line_height(px(font * d[Line]))
            .text_color(rgb(ink)),
        )
        .child(arrow_icon(
            w - d.pad() - d[Icon] / 2.,
            h / 2.,
            d[Icon],
            progress.clamp(0., 1.) * std::f32::consts::FRAC_PI_2,
            ink,
        ))
}
