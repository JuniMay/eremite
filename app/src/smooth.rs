//! Smooth corners: a box whose corners ease in from its straight edges, as
//! the app's icon and a Mac's own windows do, rather than a circle's quarter
//! that bends at once. GPUI draws a box's own corners as circles, so a
//! surface with smooth corners paints its ground and border as a path, from
//! an element behind its other children.

use gpui::{Bounds, IntoElement, Path, PathBuilder, Pixels, Rgba, Styled, canvas, point, px};

/// How far a smooth corner reaches along each edge, per unit of the circular
/// radius that it stands for: as far as Apple's continuous corners reach.
const CORNER_REACH: f32 = 1.528_665;
/// The cubic curves that draw each corner: enough that no step shows at
/// the radii of the app's surfaces.
const CORNER_STEPS: usize = 4;
/// The exponent of a circle, the least that a corner takes: a corner with
/// little room bends as a circle does.
const CIRCLE_EXPONENT: f32 = 2.0;

/// How a smooth ground looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmoothLook {
    /// The radius of the circles whose roundness its corners match.
    pub radius: Pixels,
    /// Its fill, if it has one.
    pub fill: Option<Rgba>,
    /// Its border's width and color, if it has one: the width of the
    /// parent's own border, which keeps the room and shows no color.
    pub border: Option<(Pixels, Rgba)>,
}

/// Returns an element that paints `look` over the whole of its parent,
/// border and all, behind the parent's other children: the parent's first
/// child, which takes no room.
pub fn render_smooth_ground(look: SmoothLook) -> impl IntoElement {
    let edge = look.border.map_or(px(0.0), |(width, _)| width);
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            let radius = f32::from(look.radius);
            if let Some(fill) = look.fill
                && let Some(path) = build_smooth_box(bounds, radius, PathBuilder::fill())
            {
                window.paint_path(path, fill);
            }
            if let Some((width, color)) = look.border {
                // The stroke's middle runs half its width inside the edge.
                let half = f32::from(width) / 2.0;
                let inner = Bounds::from_corners(
                    bounds.origin + point(px(half), px(half)),
                    bounds.bottom_right() - point(px(half), px(half)),
                );
                let stroke = PathBuilder::stroke(width);
                if let Some(path) = build_smooth_box(inner, radius - half, stroke) {
                    window.paint_path(path, color);
                }
            }
        },
    )
    .absolute()
    .top(-edge)
    .left(-edge)
    .right(-edge)
    .bottom(-edge)
}

/// Returns the exponent of the superellipse whose corner, reaching `reach`
/// along each edge, passes its middle where a circle of `radius` would.
fn find_corner_exponent(radius: f32, reach: f32) -> f32 {
    let offset = radius * (1.0 - std::f32::consts::FRAC_1_SQRT_2);
    let share = offset / reach;
    if share >= 1.0 {
        return CIRCLE_EXPONENT;
    }
    (-1.0 / (1.0 - share).log2()).max(CIRCLE_EXPONENT)
}

/// Returns the points of one corner: a superellipse's quarter about
/// `center`, `reach` wide, of `exponent`, with `signs` for its quarter, from
/// the first of `angles` to the last.
fn list_corner_points(
    (center, signs): ((f32, f32), (f32, f32)),
    (reach, exponent): (f32, f32),
    angles: (f32, f32),
) -> [(f32, f32); CORNER_STEPS + 1] {
    std::array::from_fn(|step| {
        let angle = angles.0 + (angles.1 - angles.0) * step as f32 / CORNER_STEPS as f32;
        let (sin, cos) = angle.sin_cos();
        let scale = (cos.abs().powf(exponent) + sin.abs().powf(exponent)).powf(-1.0 / exponent);
        (
            center.0 + signs.0 * reach * scale * cos,
            center.1 + signs.1 * reach * scale * sin,
        )
    })
}

/// Adds to `path` the cubic curves through `points`, tangent to the edge
/// that runs `entering` at the first point and to the one that runs
/// `leaving` at the last.
fn add_corner(
    path: &mut PathBuilder,
    points: &[(f32, f32); CORNER_STEPS + 1],
    (entering, leaving): ((f32, f32), (f32, f32)),
) {
    let length = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    let tangent = |at: usize| {
        if at == 0 {
            let span = length(points[1], points[0]);
            (entering.0 * span, entering.1 * span)
        } else if at == CORNER_STEPS {
            let span = length(points[at], points[at - 1]);
            (leaving.0 * span, leaving.1 * span)
        } else {
            (
                (points[at + 1].0 - points[at - 1].0) / 2.0,
                (points[at + 1].1 - points[at - 1].1) / 2.0,
            )
        }
    };
    let at = |(x, y): (f32, f32)| point(px(x), px(y));
    for step in 0..CORNER_STEPS {
        let (from, to) = (points[step], points[step + 1]);
        let (out, into) = (tangent(step), tangent(step + 1));
        path.cubic_bezier_to(
            at(to),
            at((from.0 + out.0 / 3.0, from.1 + out.1 / 3.0)),
            at((to.0 - into.0 / 3.0, to.1 - into.1 / 3.0)),
        );
    }
}

/// Returns the path of the box `bounds`, through `path`, a fill's or a
/// stroke's, whose corners look as round as circles of `radius` but ease in
/// from the edges. None when the path cannot be built.
fn build_smooth_box(
    bounds: Bounds<Pixels>,
    radius: f32,
    mut path: PathBuilder,
) -> Option<Path<Pixels>> {
    let (x, y) = (f32::from(bounds.origin.x), f32::from(bounds.origin.y));
    let (width, height) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
    let reach = (CORNER_REACH * radius.max(0.0))
        .min(width / 2.0)
        .min(height / 2.0);
    let exponent = find_corner_exponent(radius, reach);
    let quarter = std::f32::consts::FRAC_PI_2;
    let (right, down, left, up) = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0));
    // Each corner: its center, its quarter's signs, its angles, and the
    // edges that it joins.
    let corners = [
        (
            (x + width - reach, y + reach),
            (1.0, -1.0),
            (quarter, 0.0),
            (right, down),
        ),
        (
            (x + width - reach, y + height - reach),
            (1.0, 1.0),
            (0.0, quarter),
            (down, left),
        ),
        (
            (x + reach, y + height - reach),
            (-1.0, 1.0),
            (quarter, 0.0),
            (left, up),
        ),
        (
            (x + reach, y + reach),
            (-1.0, -1.0),
            (0.0, quarter),
            (up, right),
        ),
    ];
    path.move_to(point(px(x + reach), px(y)));
    for (center, signs, angles, edges) in corners {
        let points = list_corner_points((center, signs), (reach, exponent), angles);
        path.line_to(point(px(points[0].0), px(points[0].1)));
        add_corner(&mut path, &points, edges);
    }
    path.close();
    path.build().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth corner starts and ends on its edges, and passes its middle
    /// where a circle of the same radius would.
    #[test]
    fn a_smooth_corner_meets_its_edges_and_a_circles_middle() {
        /// How far a point may lie from where it should, for rounding.
        const SLACK: f32 = 1e-3;
        let radius = 10.0;
        let reach = CORNER_REACH * radius;
        let exponent = find_corner_exponent(radius, reach);
        // the top right corner of a box whose top right point is (100, 0)
        let center = (100.0 - reach, reach);
        let quarter = std::f32::consts::FRAC_PI_2;
        let points = list_corner_points((center, (1.0, -1.0)), (reach, exponent), (quarter, 0.0));
        let near =
            |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).abs() < SLACK && (a.1 - b.1).abs() < SLACK;
        assert!(near(points[0], (100.0 - reach, 0.0)));
        assert!(near(points[CORNER_STEPS], (100.0, reach)));
        // the middle point lies as far in from the corner as a circle's
        let middle = list_corner_points(
            (center, (1.0, -1.0)),
            (reach, exponent),
            (quarter / 2.0, quarter / 2.0),
        )[0];
        let inset = radius * (1.0 - std::f32::consts::FRAC_1_SQRT_2);
        assert!(near(middle, (100.0 - inset, inset)), "{middle:?}");
        // a corner with no room to ease in bends as a circle does
        assert_eq!(find_corner_exponent(radius, radius / 4.0), CIRCLE_EXPONENT);
    }
}
