//! Fixed proportions of shared components. User-facing sizes and timing live in the style.

/// Maximum part of the field height available to each gutter.
pub const MAX_GUTTER: f32 = 1. / 3.;
/// One mark stroke, as a fraction of the icon box.
pub const MARK_STROKE: f32 = 0.1;
/// Portion of a close button used by the glyph.
pub const CLOSE_GLYPH: f32 = 0.62;
/// Center of the pin symbol as a fraction of the face width.
pub const PIN_CENTER: f32 = 0.25;
/// Center and width of the pin label.
pub const PIN_LABEL: [f32; 2] = [0.65, 0.6];
/// Hover and press contributions to quiet actions.
pub const ACTION_FEEDBACK: [f32; 2] = [0.55, 0.4];
/// Number of type ems reserved for a composer's trailing action.
pub const SEND_EMS: f32 = 6.;
/// Horizontal inset in units of the surrounding component's padding.
pub const GROUP_INSET: f32 = 2.;
/// Height occupied by a pair of slider glyphs.
pub const SLIDER_TRACKS: f32 = 0.55;
/// Radius of a slider glyph handle as a fraction of its box.
pub const SLIDER_RADIUS: f32 = 1. / 6.;
/// Resting and additional travel on either side of a paired chevron.
pub const CHEVRON_SPREAD: [f32; 2] = [0.14, 0.06];
/// Width allocated to a menu checkmark in icon units.
pub const CHECK_COLUMN: f32 = 1.3;
/// Initial menu travel as a fraction of the anchor distance.
pub const MENU_TRAVEL: f32 = 0.15;
/// A step response with this rate reaches 98 percent after one second.
pub const CRITICAL_RATE: f32 = 5.833_922;
/// Position and velocity tolerances below which an animation sleeps.
pub const REST: [f32; 2] = [0.0008, 0.04];

/// Fractions used by the library's instrument drawings.
pub mod meter {
    /// Emphasis applied to an active tick.
    pub const ACTIVE_WEIGHT: f32 = 1.5;
    /// Reference width of the dial pointer in stroke widths.
    pub const NEEDLE_WEIGHT: f32 = 3.;
    /// Portion of the input amplitude that varies with the animation.
    pub const PULSE: f32 = 0.35;
    /// Side clearance for a segment, in fractions of the bar pitch.
    pub const SIDE: f32 = 0.17;
    /// Fraction of an indicator row occupied by its illuminated bar.
    pub const BAND: f32 = 0.63;
    /// Dot grid occupancy and illumination at the peak of a pulse.
    pub const DOT_FILL: f32 = 0.68;
    /// Maximum increase in dot intensity.
    pub const DOT_PULSE: f32 = 0.25;
    /// Portion of a semicircle available to the gauge.
    pub const ARC: f32 = 0.8;
    /// Start radii of major and minor ticks.
    pub const TICKS: [f32; 2] = [0.74, 0.88];
    /// Radius reached by the needle.
    pub const NEEDLE: f32 = 0.86;
    /// Width of the percentage label in type ems.
    pub const PERCENT_EMS: f32 = 4.;
    /// Clearance for the beginning of a progress strip.
    pub const START: f32 = 3.;
    /// Fraction of the pitch covered by each progress light.
    pub const LIGHT_WIDTH: f32 = 0.7;
    /// Shoulder radius of a progress light relative to pitch.
    pub const LIGHT_RADIUS: f32 = 1. / 6.;
}
