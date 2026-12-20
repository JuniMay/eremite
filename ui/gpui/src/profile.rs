//! Lighting around a latched control, in units of its shorter side.
use super::*;
use crate::properties::{ConfigError, Properties, bounded};
/// Shadow layers and inset lighting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Lighting {
    /// Subtle feedback on quiet actions and picker arrows.
    pub feedback: f32,
    /// Offset, blur and spread of the control, ambient and near shadows.
    pub shadows: [[f32; 3]; 3],
    /// Fraction of control height affected by the inner shadow.
    inset_width: f32,
    /// Darkening at the upper inside edge.
    inset_loss: f32,
    /// Light returned at the lower inside edge.
    glint: f32,
    /// Vertical share of the light direction.
    light: f32,
}
impl Lighting {
    /// Load lighting coefficients and validate shadow dimensions in points.
    pub(crate) fn read(p: &mut Properties, base: Option<Self>) -> Result<Self, ConfigError> {
        let shadows: [[f32; 3]; 3] = p.read("lighting.shadows", base.map(|s| s.shadows))?;
        // Limit offscreen shadow padding to the size of a large control.
        for [offset, blur, spread] in shadows {
            for value in [offset.abs(), blur, spread.abs()] {
                bounded("lighting.shadows", value, 0., 128.)?;
            }
        }
        Ok(Self {
            shadows,
            feedback: p.number("lighting.feedback", base.map(|s| s.feedback), 0., 1.)?,
            inset_width: p.number("lighting.inset_width", base.map(|s| s.inset_width), 0., 0.5)?,
            inset_loss: p.number("lighting.inset_loss", base.map(|s| s.inset_loss), 0., 255.)?,
            glint: p.number("lighting.glint", base.map(|s| s.glint), 0., 255.)?,
            light: p.number("lighting.light", base.map(|s| s.light), 0., 1.)?,
        })
    }
}
/// Apply the edge normal to a falloff with a level tangent at each end.
pub(super) fn inner_shadow(d: Design, scale: f32) -> impl Fn(f32, f32, f32) -> f32 {
    let light = *d.lighting();
    let width = (scale * light.inset_width).max(1. / SCALE);
    let norm = light.light.hypot(1. - light.light);
    let upper = light.inset_loss * paper::relative(d, Shadow);
    let strength = paper::relative(d, Bevel);
    move |depth, nx, ny| {
        let u = (depth / width).clamp(0., 1.);
        let direction = (nx * (1. - light.light) + ny * light.light) / norm;
        direction
            * strength
            * (if direction < 0. { upper } else { light.glint })
            * (1. - u * u * (3. - 2. * u))
    }
}
