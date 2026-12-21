//! Continuous outlines and cached control surfaces.
/// Instrument and edge metrics.
#[path = "paper.rs"]
pub mod paper;
/// Directional lighting for recessed controls.
#[path = "profile.rs"]
pub(crate) mod profile;
/// Paint the control faces and their shadows.
#[path = "renderer.rs"]
pub(crate) mod renderer;
use super::*;
use crate::design::{Design, Param::*};
use image::Rgba;
use std::cell::RefCell;

/// Leave at least two thirds of a meter's height for its readout.
pub fn frame_gap(height: f32, d: Design) -> f32 {
    d.inset().min(height / 6.)
}
/// Two samples per point resolve half-point edge strokes.
pub const SCALE: f32 = 2.;
/// Three color channels in display units.
type Color = [f32; 3];
/// Unpack an RGB color.
fn color(c: u32) -> Color {
    [16, 8, 0].map(|k| ((c >> k) & 255) as f32)
}
/// Selection or focus strength.
fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0., 1.);
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}
/// Mix two packed RGB colors.
pub fn blend(a: u32, b: u32, t: f32) -> u32 {
    let [r, g, b] = mix(color(a), color(b), t).map(|v| v.round() as u32);
    (r << 16) | (g << 8) | b
}
/// Evaluate the corner exponent.
fn power(x: f32, n: f32) -> f32 {
    if n == 3. {
        x * x * x
    } else if n == 2. {
        x * x
    } else {
        x.powf(n)
    }
}
/// A boundary and its normal in local coordinates. The argument is the
/// horizontal or vertical distance from the shape's center, in points.
#[derive(Clone, Copy)]
pub struct Shape {
    /// Horizontal and vertical half sizes.
    half: [f32; 2],
    /// Distance from the corner to each tangent.
    span: [f32; 2],
    /// Horizontal and vertical curve powers.
    exponents: [f32; 2],
    /// Optional pointer anchor and height.
    tail: Option<(f32, f32)>,
}
impl Shape {
    /// Fit the selected contour to a rectangle.
    pub fn new(w: f32, h: f32, extent: f32, d: Design) -> Self {
        let half = [w.abs() / 2., h.abs() / 2.];
        let r = half[0].min(half[1]);
        let tangent = d.style().tangent_span;
        let mut span = [(extent * tangent).clamp(0., r); 2];
        let mut exponents = [d[Power]; 2];
        if extent >= r {
            let axis = usize::from(h > w);
            span[axis] = (d[Cap] * r).min(half[axis]);
            exponents = [2.; 2];
            // Compress the long cap continuously to a circle when the sides converge.
            let ratio = if d[Cap] > 1. {
                (span[axis] / r.max(f32::EPSILON) - 1.) / (d[Cap] - 1.)
            } else {
                if half[axis] > r { 1. } else { 0. }
            };
            exponents[axis] += (d[Exponent] - 2.) * ratio.clamp(0., 1.);
        }
        Self {
            half,
            span,
            exponents,
            tail: None,
        }
    }
    /// The parent follows a normal offset of the same curve as the end cell.
    /// For a tall menu the end cells can be much shorter than their container.
    pub fn nest(w: f32, h: f32, cell: [f32; 2], gap: f32, extent: f32, d: Design) -> Self {
        let inner = [w, h].map(|side| (side - 2. * gap).max(0.));
        let width = cell[0].min(inner[0]);
        let height = cell[1].min(inner[1]);
        let limit = width.min(height) / 2.;
        // Test before subtracting the gap to keep a pill a pill at fractional sizes.
        let radius = if extent >= limit + gap {
            limit
        } else {
            (extent - gap).max(0.)
        };
        let mut s = Self::new(width, height, radius, d);
        s.half = inner.map(|side| side / 2.);
        s
    }
    /// Signed distance and outward normal at a point relative to the center.
    pub fn at(self, x1: f32, y1: f32) -> (f32, f32, f32) {
        if let Some((anchor, height)) = self.tail {
            // Cut the pointer out of the total height before constructing the
            // capsule. Fit its base strictly between the two corner tangents.
            let mut body = self;
            body.half[1] -= height / 2.;
            let side = body.boundary(x1, y1 + height / 2.);
            let run = (body.half[0] - body.span[0] - anchor.abs()).min(2. * height);
            if (x1 - anchor).abs() >= run || side.2 <= 0. {
                return side;
            }
            // This cosine profile and its derivative meet the flat edge at zero.
            let theta = (x1 - anchor) * std::f32::consts::PI / run;
            let rise = height * (theta.cos() + 1.) / 2.;
            let slope = -std::f32::consts::FRAC_PI_2 * height * theta.sin() / run;
            let length = slope.hypot(1.);
            return ((side.0 + rise) / length, -slope / length, 1. / length);
        }
        self.boundary(x1, y1)
    }
    /// Find the nearest edge and its normal.
    fn boundary(self, x: f32, y: f32) -> (f32, f32, f32) {
        if self.exponents == [2., 2.] && self.half == self.span {
            let n = x.hypot(y);
            let denom = n.max(f32::EPSILON);
            return (self.half[0] - n, x / denom, y / denom);
        }
        let dx = self.half[0] - x.abs();
        let dy = self.half[1] - y.abs();
        let [a, b] = self.span;
        if dx >= a || dy >= b || a == 0. || b == 0. {
            if dx < 0. && dy < 0. && a == 0. {
                let n = dx.hypot(dy);
                return (-n, -dx * x.signum() / n, -dy * y.signum() / n);
            }
            return if dx < dy {
                (dx, x.signum(), 0.)
            } else {
                (dy, 0., y.signum())
            };
        }
        let (px, py) = (a - dx, b - dy);
        let [p, q] = self.exponents;
        let (mut u, mut v) = (px.min(a), py.min(b));
        let mut result = (0., 0., 0.);
        // Solve the boundary equation and the perpendicularity constraint
        // together. A single linear estimate visibly narrows a curved inset.
        for _ in 0..8 {
            let (ux, uy) = (u / a, v / b);
            let (up, vq) = (power(ux, p), power(uy, q));
            let f = up + vq - 1.;
            let (nx, ny) = (p * up / u, q * vq / v);
            let n = nx.hypot(ny).max(f32::EPSILON);
            // Inside a convex end cap the nearest normal can be ambiguous.
            // Use the implicit sign for coverage and refine only the outer offset.
            if f <= 0. && u == px && v == py {
                return (
                    (-f / n).min(dx).min(dy),
                    x.signum() * nx / n,
                    y.signum() * ny / n,
                );
            }
            let (ox, oy) = (px - u, py - v);
            result = (
                -(ox * nx + oy * ny) / n,
                x.signum() * nx / n,
                y.signum() * ny / n,
            );
            let g = ox * ny - oy * nx;
            if f.abs() + g.abs() < 1e-5 {
                break;
            }
            let gx = -ny - oy * (p - 1.) * nx / u;
            let gy = nx + ox * (q - 1.) * ny / v;
            let det = nx * gy - ny * gx;
            if det <= f32::EPSILON {
                return (
                    (-f / n).min(dx).min(dy),
                    x.signum() * nx / n,
                    y.signum() * ny / n,
                );
            }
            u = (u - (f * gy - ny * g) / det).clamp(a * f32::EPSILON, a);
            v = (v - (nx * g - gx * f) / det).clamp(b * f32::EPSILON, b);
        }
        result
    }
}
/// A single continuous corner and its outward distance from a reference contour.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Corner {
    /// Horizontal and vertical distances to the tangencies.
    span: [f32; 2],
    /// Powers of the reference superellipse.
    powers: [f32; 2],
    /// Signed distance along the outward normal in logical points.
    offset: f32,
}
impl Corner {
    /// Match the outline of a face with the given dimensions and corner extent.
    pub fn new([w, h]: [f32; 2], extent: f32, d: Design) -> Self {
        let shape = Shape::new(w, h, extent, d);
        Self {
            span: shape.span,
            powers: shape.exponents,
            offset: 0.,
        }
    }
    /// Match the outer curve of a strip containing a selected segment.
    pub fn tab([width, height]: [f32; 2], count: usize, d: Design) -> Self {
        let strip = widgets::Strip::new([0., 0., width, height], d, count);
        let [_, _, w, h] = strip.cell(0);
        Self::new([w, h], d.button_radius(w.min(h)), d).outset(strip.inset)
    }
    /// A well already includes its own boundary around the inner row.
    pub fn well([w, h]: [f32; 2], d: Design) -> Self {
        if d.uniform_corners() {
            return Self::new([w, h], d.radius(w.min(h)), d);
        }
        let gap = d.inset().min(w.min(h) / 2.);
        let inner = [w - 2. * gap, h - 2. * gap];
        Self::new(inner, d.radius(inner[1]), d).outset(gap)
    }
    /// Keep this distance everywhere along the curve, including its diagonal.
    pub fn outset(mut self, gap: f32) -> Self {
        self.offset += gap;
        self
    }
    /// Return coordinates measured inward from the nominal rectangular corner.
    /// The normalized gradient is the outward normal of the original curve.
    fn point(self, t: f32, inset: f32) -> [f32; 2] {
        let [a, b] = self.span;
        let [p, q] = self.powers;
        if a <= 0. || b <= 0. {
            return [inset; 2];
        }
        if t <= 0. {
            return [a + self.offset, inset];
        }
        if t >= 1. {
            return [inset, b + self.offset];
        }
        let (s, c) = (t * std::f32::consts::FRAC_PI_2).sin_cos();
        let (x, y) = (s.powf(2. / p), c.powf(2. / q));
        let nx = p * power(x, p - 1.) / a;
        let ny = q * power(y, q - 1.) / b;
        let step = (self.offset - inset) / nx.hypot(ny);
        [
            a * (1. - x) + self.offset - step * nx,
            b * (1. - y) + self.offset - step * ny,
        ]
    }
    /// Draw the same contour for solid washes and panel borders. Fit adjoining
    /// corners to the available size when the containing rectangle contracts.
    fn path(
        [w, h]: [f32; 2],
        edges: gpui::Corners<Self>,
        scale: f32,
        inset: f32,
    ) -> gpui::PathBuilder {
        let mut path = gpui::PathBuilder::fill();
        for (index, curve) in [
            edges.top_right,
            edges.bottom_right,
            edges.bottom_left,
            edges.top_left,
        ]
        .into_iter()
        .enumerate()
        {
            let [a, b] = curve.span;
            let reach = (a.max(b) + curve.offset).max(0.);
            // Bound the length of a chord by the display-pixel size. Straight
            // edges require only their endpoints.
            let n = (std::f32::consts::FRAC_PI_2 * (reach * scale).sqrt())
                .ceil()
                .max(1.) as usize;
            for i in 0..=n {
                let t = if index % 2 == 0 { i } else { n - i } as f32 / n as f32;
                let [x, y] = curve.point(t, inset);
                let x = x.clamp(inset, w / 2.);
                let y = y.clamp(inset, h / 2.);
                let pt = gpui::point(
                    px(if index < 2 { w - x } else { x }),
                    px(if index == 1 || index == 2 { h - y } else { y }),
                );
                if index == 0 && i == 0 {
                    path.move_to(pt)
                } else {
                    path.line_to(pt)
                }
            }
        }
        path.close();
        path
    }
}
/// Role of a surface in the shared theme.
#[derive(Clone, Copy, PartialEq)]
pub enum Finish {
    /// A single-line editable well with a focus perimeter.
    Field,
    /// Recessed rail.
    Well,
    /// Standard button face.
    Button,
    /// Actions and tabs have distinct raised and pressed faces.
    Action,
    /// A latching toggle stays inside the well when selected.
    Toggle,
    /// A selected composer mode keeps the raised card treatment.
    Choice,
    /// Track behind a selection.
    TabTrack,
    /// Shadow receiver, with the handle measured from the track center.
    Bed {
        /// A selector or switch uses its own measured shadow.
        kind: track::Kind,
        /// Horizontal displacement from the track center.
        offset: f32,
        /// Current handle bounds, including hover growth.
        size: [f32; 2],
    },
    /// Check or color selection.
    Accent,
    /// Floating menu frame.
    Popup,
    /// List or disclosure container.
    List,
    /// Dismiss control.
    Close,
    /// High-contrast action.
    Primary,
    /// Inset meter display.
    Screen,
    /// Rotary input face.
    Dial,
    /// Frame around a meter.
    Frame,
    /// Filled portion of a slider.
    AccentBar,
    /// Solid RGB overlay.
    Wash(u32),
    /// Moving thumb for a track.
    Handle(track::Kind),
    /// Active selection in a list or menu.
    RaisedRow,
    /// Message entry surface.
    Composer,
    /// Popover with a pointer at the specified offset and height.
    Callout(f32, f32),
    /// Panel enclosing adjacent rows.
    Group,
}
/// Pixel-affecting properties of a surface.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    /// Placement and dimensions in logical points.
    rect: [f32; 4],
    /// Requested corner extent.
    extent: f32,
    /// Role in the palette.
    finish: Finish,
    /// Selection or focus strength.
    mix: f32,
    /// Size of the end cell before sweeping it along either axis.
    cell: [f32; 2],
    /// Distance between the foreground outline and the container edge.
    gap: f32,
    /// Current press strength.
    wet: f32,
    /// Current hover strength.
    hot: f32,
}
impl Key {
    /// One contour supplies every finish and all nested controls.
    fn outline(self, d: Design) -> Shape {
        let [_, _, w, h] = self.rect;
        let mut shape = if self.cell[1] > 0. {
            Shape::nest(w, h, self.cell, self.gap, self.extent, d)
        } else {
            Shape::new(w, h, self.extent, d)
        };
        if let Finish::Callout(anchor, tail) = self.finish {
            shape.tail = Some((anchor - w / 2., tail));
        }
        shape
    }
    /// Draw a field with a focus perimeter.
    fn well(rect: [f32; 4], d: Design, row: f32, focus: f32) -> Self {
        Self {
            rect,
            extent: d.radius(row) + d.inset(),
            finish: Finish::Field,
            mix: focus,
            wet: 0.,
            hot: 0.,
            cell: [(rect[2] - 2. * d.inset()).max(0.), row],
            gap: d.inset(),
        }
    }
    /// Store local coordinates so translating the whole sheet is free.
    fn bed(rect: [f32; 4], a: &track::Track, hover: f32) -> Self {
        let d = a.design;
        let handle = Self::handle(a, 0., hover);
        let [left, _, width, height] = rect;
        let mut key = Self::well(rect, d, d.row(), handle.mix);
        let [face_w, face_h] = [handle.rect[2], handle.rect[3]];
        key.cell = [face_w, face_h];
        key.gap = ((height - face_h) / 2.).max(0.);
        key.extent = handle.extent + key.gap;
        key.finish = Finish::Bed {
            kind: a.kind,
            offset: a.center() - left - width / 2.,
            size: [handle.rect[2], handle.rect[3]],
        };
        key.wet = handle.wet;
        key
    }
    /// Position the moving handle above its track.
    fn handle(a: &track::Track, cy: f32, hot: f32) -> Self {
        let d = a.design;
        let (w, h) = a.size();
        let grow = if a.kind == track::Kind::Tab {
            0.
        } else {
            d.inset() * d.ratio(Hover) * hot
        };
        let (w, h) = (w + grow, h + grow);
        let extent = if a.kind == track::Kind::Tab {
            d.button_radius(w.min(h))
        } else {
            w.min(h) / 2.
        };
        Self {
            rect: [a.center() - w / 2., cy - h / 2., w, h],
            extent,
            finish: Finish::Handle(a.kind),
            mix: (a.position.value / a.end.max(f32::EPSILON)).clamp(0., 1.),
            wet: a.lift.value,
            hot,
            cell: [0.; 2],
            gap: 0.,
        }
    }
}

thread_local! {pub(crate) static RASTERS:std::cell::Cell<u64>=const{std::cell::Cell::new(0)};}
/// One cached surface and its geometry.
struct Layer {
    /// View or local override that produced the cached pixels.
    design: Design,
    /// Properties of the cached pixels.
    key: Key,
    /// Image uploaded to the renderer.
    image: Arc<RenderImage>,
}
/// Cache entries in drawing order.
#[derive(Default)]
struct State {
    /// Settings used by this frame.
    last: Option<Design>,
    /// Reusable rendered surfaces.
    layers: Vec<Option<Layer>>,
    /// Next entry in drawing order.
    slot: usize,
    /// Replaced images awaiting release.
    retired: Vec<Arc<RenderImage>>,
}
/// Per-view cache shared by all controls in a paint pass.
#[derive(Default)]
pub struct Paint(RefCell<State>);
impl Paint {
    /// Begin a paint pass using one snapshot of the design.
    pub fn begin(&self, d: Design) {
        let mut s = self.0.borrow_mut();
        s.slot = 0;
        s.last = Some(d);
    }
    /// Build a child group with independent measures and colors in the same paint pass.
    pub fn with_design<R>(&self, design: Design, draw: impl FnOnce(&Self, Design) -> R) -> R {
        /// Return to the parent even if building the child unwinds.
        struct Restore<'a> {
            /// Cache for this pass.
            paint: &'a Paint,
            /// Snapshot used by the enclosing group.
            parent: Design,
        }
        impl Drop for Restore<'_> {
            /// Restore the parent without resetting the order of the layers.
            fn drop(&mut self) {
                self.paint.0.borrow_mut().last = Some(self.parent);
            }
        }
        let parent = self.0.borrow().last.expect("paint pass");
        let _restore = Restore {
            paint: self,
            parent,
        };
        self.0.borrow_mut().last = Some(design);
        draw(self, design)
    }
    /// Release images replaced or omitted during this pass.
    pub fn end(&self, w: &mut Window) {
        let mut s = self.0.borrow_mut();
        let slots = s.slot;
        while s.layers.len() > slots {
            if let Some(Some(old)) = s.layers.pop() {
                s.retired.push(old.image)
            }
        }
        for image in s.retired.drain(..) {
            let _ = w.drop_image(image);
        }
    }
    /// Draw a surface with its usual emphasis.
    pub fn layer(&self, rect: [f32; 4], extent: f32, finish: Finish) -> gpui::Div {
        self.tinted(
            rect,
            extent,
            finish,
            if finish == Finish::Well { 0. } else { 1. },
        )
    }
    /// Draw a surface with a specified selection strength.
    pub fn tinted(&self, rect: [f32; 4], extent: f32, finish: Finish, strength: f32) -> gpui::Div {
        self.face(rect, extent, finish, strength, (0., 0.))
    }
    /// Draw a control with animated hover and pressure.
    pub fn face(
        &self,
        rect: [f32; 4],
        extent: f32,
        finish: Finish,
        strength: f32,
        fx: impl Into<motion::Feel>,
    ) -> gpui::Div {
        let fx = fx.into();
        let d = self.0.borrow().last.unwrap();
        let gap = match finish {
            Finish::Popup | Finish::Group => d.inset(),
            Finish::Frame => frame_gap(rect[3], d),
            _ => 0.,
        };
        let cell = if gap > 0. {
            let height = rect[3] - 2. * gap;
            [
                rect[2] - 2. * gap,
                if finish == Finish::Frame {
                    height
                } else {
                    d.list_row().min(height)
                },
            ]
        } else {
            [0.; 2]
        };
        self.draw(Key {
            rect,
            extent,
            finish,
            mix: strength.clamp(0., 1.),
            hot: fx.hover,
            wet: fx.pressure,
            cell,
            gap,
        })
    }
    /// A field or button with a square end control follows that control's contour.
    pub fn surround(
        &self,
        rect: [f32; 4],
        side: f32,
        finish: Finish,
        focus: f32,
        fx: motion::Feel,
    ) -> gpui::Div {
        let d = self.0.borrow().last.unwrap();
        let size = side.min(rect[2]).min(rect[3]);
        let gap = (rect[3] - size) / 2.;
        let mut k = Key::well(rect, d, size, focus);
        k.cell = [size; 2];
        k.gap = gap;
        k.extent = d.radius(size) + gap;
        k.finish = finish;
        k.wet = fx.pressure;
        k.hot = fx.hover;
        self.draw(k)
    }
    /// Match the inside row's corner all the way around a multi-row track.
    pub fn recess(&self, rect: [f32; 4], row: f32, gap: f32) -> gpui::Div {
        let d = self.0.borrow().last.unwrap();
        let mut k = Key::well(rect, d, row, 0.);
        k.finish = Finish::Well;
        k.cell[0] = rect[2] - 2. * gap;
        k.gap = gap;
        k.extent = d.radius(row) + gap;
        self.draw(k)
    }
    /// Both track types shade only the area inside their own contour.
    pub fn bed(&self, rect: [f32; 4], t: &track::Track, hover: f32) -> gpui::Div {
        self.draw(Key::bed(rect, t, hover))
    }
    /// Draw a field with a focus perimeter.
    pub fn well(&self, rect: [f32; 4], row: f32, focus: f32) -> gpui::Div {
        let d = self.0.borrow().last.unwrap();
        let mut key = Key::well(rect, d, row, focus);
        if d.uniform_corners() {
            // An editor has no inset moving face. Its visible perimeter is the reference.
            key.extent = d.radius(rect[2].min(rect[3]));
            key.gap = 0.;
            key.cell = [0.; 2];
        }
        self.draw(key)
    }
    /// Fit the panel to the actual size and radius of its first and last rows.
    pub fn row_group(&self, rect: [f32; 4], d: Design) -> gpui::Div {
        let mut key = Key::well(rect, d, d.list_row(), 0.);
        key.extent = d.list_radius() + d.inset();
        key.finish = Finish::Wash(d.ink());
        self.draw(key).opacity(d.ratio(Hover))
    }
    /// Draw a solid translucent overlay.
    pub fn wash(&self, rect: [f32; 4], extent: f32, c: u32, amount: f32) -> gpui::Div {
        self.wash_corners(
            rect,
            extent,
            c,
            amount,
            gpui::Corners {
                top_left: true,
                top_right: true,
                bottom_left: true,
                bottom_right: true,
            },
        )
    }
    /// Paint one solid region. The enabled corners use the design's continuous
    /// curve, and the other corners meet the edges of adjacent regions squarely.
    pub fn wash_corners(
        &self,
        rect: [f32; 4],
        extent: f32,
        c: u32,
        amount: f32,
        corners: gpui::Corners<bool>,
    ) -> gpui::Div {
        let [x, y, w, h] = rect;
        let base = place(x, y, w, h);
        if amount <= 0. || w <= 0. || h <= 0. {
            return base.opacity(0.);
        }
        if extent <= 0. || corners == gpui::Corners::default() {
            return base.bg(rgb(c)).opacity(amount.min(1.));
        }
        let d = self.0.borrow().last.expect("paint pass");
        let curve = Corner::new([w, h], extent, d);
        let edges = corners.map(|&enabled| if enabled { curve } else { Corner::default() });
        self.panel(rect, edges, c, c, 0.).opacity(amount.min(1.))
    }
    /// A vector panel whose four corners can follow different adjacent controls.
    /// The border and face are parallel offsets of the same path.
    pub fn panel(
        &self,
        [x, y, w, h]: Rect,
        edges: gpui::Corners<Corner>,
        fill: u32,
        rule: u32,
        stroke: f32,
    ) -> gpui::Div {
        place(x, y, w, h).child(
            gpui::canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let size = [bounds.size.width.as_f32(), bounds.size.height.as_f32()];
                    let limit = size[0].min(size[1]) / 2.;
                    if limit <= 0. {
                        return;
                    }
                    let stroke = stroke.clamp(0., limit);
                    let mut draw = |inset, color| {
                        let mut path = Corner::path(size, edges, window.scale_factor(), inset);
                        path.translate(bounds.origin);
                        if let Ok(fill) = path.build() {
                            window.paint_path(fill, rgb(color))
                        }
                    };
                    if stroke > 0. {
                        draw(0., rule)
                    }
                    if stroke < limit {
                        draw(stroke, fill)
                    }
                },
            )
            .absolute()
            .inset_0(),
        )
    }
    /// Position the moving handle above its track.
    pub fn handle(&self, a: &track::Track, cy: f32, hover: f32) -> gpui::Div {
        self.draw(Key::handle(a, cy, hover))
    }
    /// Reuse matching pixels when only the position changed.
    fn draw(&self, key: Key) -> gpui::Div {
        let [x, y, w, h] = key.rect;
        let mut s = self.0.borrow_mut();
        let d = s.last.expect("paint pass");
        let r = key.extent.min(w.min(h) / 2.);
        let mut base = place(x, y, w, h).rounded(px(r));
        let shadow = renderer::shadows(key, d);
        if !shadow.is_empty() {
            base = base.shadow(shadow);
        }
        let slot = s.slot;
        s.slot += 1;
        if s.layers.len() == slot {
            s.layers.push(None)
        }
        let mut identity = key;
        identity.rect[0] = 0.;
        identity.rect[1] = 0.;
        if matches!(identity.finish, Finish::Handle(_)) {
            identity.mix = 0.;
        }
        // The shadow moves with the handle while the well stays still.
        if let Finish::Bed {
            kind: track::Kind::Tab,
            ref mut offset,
            ..
        } = identity.finish
        {
            *offset = 0.;
            identity.mix = 0.;
            identity.wet = 0.;
        }
        if s.layers[slot]
            .as_ref()
            .is_none_or(|layer| layer.key != identity || layer.design != d)
        {
            RASTERS.with(|r| r.set(r.get() + 1));
            let image = sprite(renderer::raster(key, d));
            if let Some(old) = s.layers[slot].replace(Layer {
                design: d,
                key: identity,
                image,
            }) {
                s.retired.push(old.image)
            }
        }
        let pixels = s.layers[slot].as_ref().unwrap().image.clone();
        base.child(img(pixels).absolute().inset_0().size_full())
    }
}
/// Render a test handle at the track’s current position.
#[cfg(test)]
pub fn handle_image(t: &track::Track) -> RgbaImage {
    renderer::raster(Key::handle(t, 0., 0.), t.design)
}
/// Render one shape for the geometry tests.
#[cfg(test)]
fn render(k: Key, d: Design) -> RgbaImage {
    renderer::raster(k, d)
}
/// Regression checks.
#[cfg(test)]
mod tests {
    use super::*;
    /// Flat to cap is continuous.
    #[test]
    fn flat_to_cap_is_continuous() {
        let d = Design::default();
        for &(w, h, r) in &[(200., 32., 16.), (148., 32., 8.), (60., 40., 20.)] {
            let g = Shape::new(w, h, r, d);
            let contact = w / 2. - g.span[0];
            let (depth, _, normal) = g.at(contact, h / 2.);
            assert!(depth.abs() < 1e-5 && (normal - 1.).abs() < 1e-5);
            assert!(g.at(contact + 0.01, h / 2.).1.abs() < 0.0001);
            assert!(g.at(w / 2., 0.).0.abs() < 1e-5)
        }
    }
    /// Changing the common radius preserves both straight-to-curve tangents.
    #[test]
    fn shared_corner_meets_both_axes_smoothly() {
        let base = Design::default()
            .with_shape(crate::Shape::Rounded)
            .with_corner_reference(Some(28.))
            .unwrap();
        for percent in [12., 20., 32.] {
            let d = base.with_style(base.style().with(crate::Param::Corner, percent).unwrap());
            for height in [24., 28., 32., 56.] {
                let shape = Shape::new(110., height, d.button_radius(height), d);
                let [x, y] = shape.half;
                let [a, b] = shape.span;
                let eps = 0.01;
                let (z, nx, ny) = shape.at(x - a + eps, y);
                assert!(z.abs() < eps && nx.abs() < eps && (ny - 1.).abs() < eps);
                let (z, nx, ny) = shape.at(x, y - b + eps);
                assert!(z.abs() < eps && (nx - 1.).abs() < eps && ny.abs() < eps);
            }
        }
    }
    /// Cap geometry responds to inputs.
    #[test]
    fn cap_geometry_responds_to_inputs() {
        let mut d = Design::default();
        let a = Shape::new(80., 32., 16., d).at(32., 12.);
        d[Cap] = 1.;
        assert_ne!(a, Shape::new(80., 32., 16., d).at(32., 12.));
    }
}

/// Checks for consistency tests.
#[cfg(test)]
mod consistency_tests {
    use super::*;
    /// The frame should keep its distance from the face across the entire bend.
    #[test]
    fn vector_panel_follows_the_face_normal() {
        let d = Design::default();
        for (w, h, r) in [
            (32., 32., 16.),
            (44., 32., 10.24),
            (210., 24., 7.68),
            (90., 32., 16.),
        ] {
            let shape = Shape::new(w, h, r, d);
            let gap = 2. * d.inset();
            let edge = Corner::new([w, h], r, d).outset(gap);
            for i in 0..=32 {
                for inset in [0., 1.] {
                    let [x, y] = edge.point(i as f32 / 32., inset);
                    let distance = shape.at(w / 2. + gap - x, h / 2. + gap - y).0;
                    assert!(
                        (distance + gap - inset).abs() < 0.02,
                        "{distance} at {i} on {w} × {h}"
                    );
                }
            }
        }
    }
    /// Nested corner measures the same clearance along the normal.
    #[test]
    fn nested_corner_measures_the_same_clearance_along_the_normal() {
        let d = Design::default();
        for (w, h, r) in [(180., 24., 12.), (140., 24., 7.)] {
            let profile = Shape::new(w, h, r, d);
            for t in [0.2_f32, 0.5, 0.8] {
                let [a, b] = profile.span;
                let [p, q] = profile.exponents;
                let x = w / 2. - a + a * t.powf(1. / p);
                let y = h / 2. - b + b * (1. - t).powf(1. / q);
                let (_, nx, ny) = profile.at(x, y);
                let (z, _, _) = profile.at(x + nx * d.inset(), y + ny * d.inset());
                assert!(
                    (z + d.inset()).abs() < 0.02,
                    "inset {} expected {}",
                    -z,
                    d.inset()
                )
            }
        }
    }
    /// Use the 50% coverage crossing of each raster, independently of the
    /// outline color and shadow. Measure along normals from the end cell.
    #[test]
    fn rendered_clearance_matches_the_inset_on_the_bend() {
        let mut worst = 0_f32;
        for shape_mix in [0., 1.] {
            for zoom in [0.75, 1., 1.25, 1.5] {
                let mut d = Design::default();
                d.shape_mix = shape_mix;
                d = d.scaled(zoom);
                let gap = d.inset();
                let size = d.row();
                let mut t = track::Track::new(track::Kind::Tab, 0., 4., 0., 60., Instant::now());
                t.design = d;
                let active = handle_image(&t);
                let track = render(
                    Key::well(
                        [0., 0., 5. * t.step + gap * 2., 2. * size + 3. * gap],
                        d,
                        size,
                        0.,
                    ),
                    d,
                );
                let profile = Shape::new(t.step, size, d.radius(size), d);
                let [a, b] = profile.span;
                let [p, q] = profile.exponents;
                for k in 1..32 {
                    let u = k as f32 / 32.;
                    let x = a * (1. - u.powf(p.recip()));
                    let y = b * (1. - (1. - u).powf(q.recip()));
                    let (_, nx, ny) = profile.at(x - t.step / 2., y - size / 2.);
                    let boundary = |im: &RgbaImage, off: f32| {
                        let at = |z: f32| {
                            let u = (x + off + nx * z) * SCALE - 0.5;
                            let v = (y + off + ny * z) * SCALE - 0.5;
                            let a = |i: f32, j: f32| {
                                if i < 0. || j < 0. {
                                    0.
                                } else {
                                    im.get_pixel(i as u32, j as u32)[3] as f32
                                }
                            };
                            let row = |j| {
                                let start = a(u.floor(), j);
                                start + (a(u.ceil(), j) - start) * (u - u.floor())
                            };
                            row(v.floor()) + (row(v.ceil()) - row(v.floor())) * (v - v.floor())
                        };
                        let (mut lo, mut hi) = (off - 1., off + 1.);
                        for _ in 0..15 {
                            let z = (lo + hi) / 2.;
                            if at(z) > 127.5 { lo = z } else { hi = z }
                        }
                        (hi + lo) / 2.
                    };
                    let measured = boundary(&track, gap) - boundary(&active, 0.);
                    worst = worst.max((measured - gap).abs() * SCALE);
                }
            }
        }
        println!("Maximum rendered gap error {worst:.3} display pixels");
        assert!(worst <= 0.5);
    }
    /// Fields and selection tracks use the same recess.
    #[test]
    fn fields_and_selection_tracks_use_the_same_recess() {
        let d = Design::default();
        let rect = [0., 0., 140., 32.];
        let field = render(Key::well(rect, d, rect[3] - d.inset() * 2., 0.), d);
        let track = render(Key::well(rect, d, d.row(), 0.), d);
        assert!(
            field == track,
            "different material for the same unselected well"
        );
    }
}

/// Checks for mask tests.
#[cfg(test)]
mod mask_tests {
    use super::*;
    /// Deep interiors never punch through.
    #[test]
    fn deep_interiors_never_punch_through() {
        let d = Design::default();
        for (w, h) in [(44., 20.), (26., 16.), (94., 24.), (16., 16.)] {
            let profile = Shape::new(w, h, h * 0.5, d);
            for x in 0..w as usize {
                for y in 0..h as usize {
                    let (u, v) = (x as f32 + 0.25 - w / 2., y as f32 + 0.25 - h / 2.);
                    let [a, b] = profile.span;
                    let [p, q] = profile.exponents;
                    let f = ((u.abs() - w / 2. + a).max(0.) / a).powf(p)
                        + ((v.abs() - h / 2. + b).max(0.) / b).powf(q);
                    if f <= 0.5 {
                        assert!(profile.at(u, v).0 > 0., "hole at {u} {v} in {w} by {h}")
                    }
                }
            }
        }
    }
}
/// Checks for wheel cache regression.
#[cfg(test)]
mod wheel_cache_regression {
    use super::*;
    /// Switching one child theme leaves its siblings and their cached images intact.
    #[test]
    fn a_group_override_is_local_to_the_group() {
        let p = Paint::default();
        let d = Design::default();
        let draw = |child: Design| {
            p.begin(d);
            let button = |paint: &Paint| paint.layer([0., 0., 96., 32.], 16., Finish::Action);
            let _before = button(&p);
            let _child = p.with_design(child, |paint, _| button(paint));
            let _after = button(&p);
            let cache = p.0.borrow();
            assert_eq!(cache.last, Some(d));
            for (layer, want) in cache.layers.iter().zip([d, child, d]) {
                assert_eq!(layer.as_ref().unwrap().design, want);
            }
        };
        draw(d);
        let before = RASTERS.with(|v| v.get());
        let other = d.with_theme(
            crate::Theme::from_json(
                r##"{"light":{"raised_surface":["#ABCDEF","#FFFFFF","#FAFAFA","#C3C3C3"]}}"##,
            )
            .unwrap(),
        );
        draw(other);
        draw(other);
        assert_eq!(RASTERS.with(|v| v.get()), before + 1);
        draw(d);
        assert_eq!(RASTERS.with(|v| v.get()), before + 2);
    }
    /// A resized solid shape needs only its boundary, independent of its pixel area.
    #[test]
    fn resizing_washes_does_not_rasterize_images() {
        let paint = Paint::default();
        let d = Design::default();
        let before = raster_count();
        for width in [128., 152., 160.] {
            paint.begin(d);
            let _tile = paint.wash([0., 0., width, 100.], d.radius(32.), d.accent(), 1.);
        }
        assert_eq!(raster_count(), before);
    }
    /// Moving selection never rebakes the sheet.
    #[test]
    fn moving_selection_never_rebakes_the_sheet() {
        let p = Paint::default();
        let d = Design::default();
        let pass = |y: f32| {
            p.begin(d);
            let _marker = p.wash([0., y, 120., 24.], d.radius(24.), d.accent(), 0.15);
            let _bar = p.layer([32., 44., 200., 6.], 3., Finish::Well);
        };
        pass(0.);
        let before = RASTERS.with(|v| v.get());
        for y in [0.5, 1., 10., -120., 0.] {
            pass(y)
        }
        assert_eq!(
            RASTERS.with(|v| v.get()),
            before,
            "scrolling a cached solid shape must only translate it"
        );
    }
}

/// Checks for press checks.
#[cfg(test)]
mod press_checks {
    use super::*;

    /// Popover pointer never fills the outer corners.
    #[test]
    fn popover_pointer_never_fills_the_outer_corners() {
        let d = Design::default();
        let mut shape = Shape::new(200., 100., d.row() / 2., d);
        for sign in [-1., 1.] {
            let anchor = sign * (100. - d.outer());
            let height = d.pad() + d.inset() / 2. * 2.;
            shape.tail = Some((anchor, height));
            assert!(shape.at(sign * 100.5, 40.).0 < 0.);
            assert!(shape.at(sign * 100.5, 10.).0 < 0.);
            assert!(shape.at(anchor, 50.).0.abs() < 0.001);
            let flat = shape.at(0., 50. - height);
            assert!(flat.0.abs() < 0.001 && flat.1 == 0. && flat.2 == 1.);
        }
    }
}

/// Compare the fitted parent perimeter to the actual normals of its child.
#[cfg(test)]
mod nested_controls {
    use super::*;

    /// The selected strip and its parent share a constant gap along both turns.
    #[test]
    fn independent_tab_inset_follows_normals() {
        let d = Design::default()
            .with_shape(crate::Shape::Rounded)
            .with_corner_reference(Some(28.))
            .unwrap();
        let d = d.with_style(
            d.style()
                .with(crate::Param::Corner, 20.)
                .unwrap()
                .with_tab_inset(Some(1. / 16.))
                .unwrap(),
        );
        for count in [2, 4, 8] {
            let rect = [0., 0., 256., 32.];
            let strip = widgets::Strip::new(rect, d, count);
            let mut track = track::Track::new(
                track::Kind::Tab,
                0.,
                (count - 1) as f32,
                0.,
                0.,
                Instant::now(),
            );
            strip.attach(&mut track, d);
            let bed = Key::bed(rect, &track, 0.);
            let face = Key::handle(&track, 0., 0.);
            assert_eq!(bed.gap, 2.);
            assert_eq!(face.rect[3], 28.);
            assert!((face.extent - 5.6).abs() < 0.001);
            assert!(error(bed, face.outline(d), strip.inset, d) < 0.05);
        }
    }
    /// The 45-degree region is where a copied radius tends to pinch.
    fn error(parent: Key, child: Shape, gap: f32, d: Design) -> f32 {
        let outer = parent.outline(d);
        let [a, b] = child.span;
        let [p, q] = child.exponents;
        let [_, _, width, height] = parent.rect;
        let mut worst = 0_f32;
        for i in 1..32 {
            let t = i as f32 / 32.;
            let dx = a * (1. - t.powf(1. / p));
            let dy = b * (1. - (1. - t).powf(1. / q));
            let (_, nx, ny) = child.at(dx - child.half[0], dy - child.half[1]);
            let x = dx + gap + nx * gap - width / 2.;
            let y = dy + gap + ny * gap - height / 2.;
            worst = worst.max((outer.at(x, y).0 + parent.gap).abs() * SCALE);
        }
        worst
    }

    /// A circular thumb needs the same gap at the tip and the shoulder.
    #[test]
    fn switch_track_follows_the_circle() {
        let d = Design::default();
        let h = d.content() + d.inset();
        let w = d.content() * d[Toggle];
        let t = track::Track::new(track::Kind::Switch, 0., 1., h / 2., w - h, Instant::now());
        let parent = Key::bed([0., 0., w, h], &t, 0.);
        let child = Key::handle(&t, 0., 0.).outline(d);
        let e = error(parent, child, d.inset() / 2., d);
        println!("switch gap error {e:.3} display pixels");
        assert!(e < 0.05);
    }

    /// A short tab's ends can be compressed at large cap lengths. The
    /// surrounding strip must follow the small tab at either shape setting.
    #[test]
    fn strip_follows_a_narrow_selection() {
        for mix in [0., 0.5, 1.] {
            let mut d = Design::default();
            d.shape_mix = mix;
            d[Cap] = 2.;
            let width = d.row() * 1.25;
            let x = d.inset() + width / 2.;
            let mut t = track::Track::new(track::Kind::Tab, 0., 2., x, width, Instant::now());
            t.design = d;
            let parent = Key::bed([0., 0., 3. * width + 2. * d.inset(), d.outer()], &t, 0.);
            let child = Key::handle(&t, 0., 0.).outline(d);
            assert!(error(parent, child, d.inset(), d) < 0.05);
        }
    }
    /// Screens and progress tracks must use the same offset through a bend.
    #[test]
    fn frames_match_their_screens() {
        let mut d = Design::default();
        for rounded in [true, false] {
            d.rounded = rounded;
            d.shape_mix = f32::from(rounded);
            let [w, h] = [160., d.outer()];
            let gap = d.inset().min(h / 6.);
            let extent = d.radius(h);
            let screen = Shape::new(w - 2. * gap, h - 2. * gap, (extent - gap).max(0.), d);
            let paint = Paint::default();
            paint.begin(d);
            let _frame = paint.layer([0., 0., w, h], extent, Finish::Frame);
            let key = paint.0.borrow().layers[0].as_ref().unwrap().key;
            let e = error(key, screen, gap, d);
            println!("frame gap error {e:.3} display pixels");
            assert!(e < 0.05);
        }
    }
}

/// Total number of newly drawn surfaces on this thread, for redraw diagnostics.
pub fn raster_count() -> u64 {
    RASTERS.with(|r| r.get())
}
