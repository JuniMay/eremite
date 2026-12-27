//! Sizing, theme, interaction settings and their shared defaults.
use crate::{
    motion,
    palette::Theme,
    properties::{ConfigError, Properties, bounded},
    surface::{paper::Settings, profile::Lighting, renderer},
};
use gpui::FontWeight;
use serde::Deserialize;
use std::ops::{Index, IndexMut};
use std::sync::OnceLock;

/// Keep the property names, accepted intervals and JSON unit conversions in one table.
/// The intervals match the measured control sizes and the supported motion range.
/// Percentages use a scale of 100 in the inspector and unit fractions in JSON.
macro_rules! parameters {
    ($(#[$doc:meta] $key:ident => ($path:literal, $low:literal, $high:literal, $scale:literal),)*) => {
        /// Typed key into shared design settings.
        #[derive(Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Param { $(#[$doc] $key,)* }
        impl Param {
            /// All adjustable properties in storage order.
            pub const ALL: &[Self] = &[$(Self::$key,)*];
            /// File path, native range and conversion factor for this property.
            fn spec(self) -> (&'static str,f32,f32,f32) {
                match self {$(Self::$key => ($path,$low,$high,$scale),)*}
            }
            /// Supported interval in the same units as indexed access.
            pub fn bounds(self) -> (f32,f32) {
                let (_,low,high,_) = self.spec();
                (low,high)
            }
        }
    }
}
parameters! {
    /// Rim light as a percentage.
    Bevel => ("lighting.bevel", 0., 100., 100.),
    /// Contact shadow as a percentage.
    Shadow => ("lighting.shadow", 0., 100., 100.),
    /// Shadow offset as a percentage.
    Depth => ("lighting.depth", 0., 14., 100.),
    /// Press travel as a percentage.
    PressTravel => ("motion.press_travel", 0., 10., 100.),
    /// Edge weight in pixels.
    Stroke => ("lighting.stroke", 0., 4., 1.),
    /// Hover tint as a percentage.
    Hover => ("lighting.hover", 0., 24., 100.),
    /// Type size in points.
    Font => ("typography.size", 9., 19., 1.),
    /// Symbol size in points.
    Icon => ("geometry.icon_size", 10., 30., 1.),
    /// Clearance as a percentage.
    Clearance => ("geometry.clearance", 8., 50., 100.),
    /// Side padding in relative units.
    Pad => ("geometry.padding", 1., 4., 1.),
    /// Row spacing in relative units.
    Gap => ("geometry.gap", 0., 6., 1.),
    /// Corner extent as a percentage.
    Corner => ("geometry.corner", 0., 50., 100.),
    /// Power of the rounded corner curve.
    Power => ("geometry.power", 2., 5., 1.),
    /// Cap reach relative to its radius.
    Cap => ("geometry.cap", 1., 2.5, 1.),
    /// Power of the end cap curve.
    Exponent => ("geometry.exponent", 2., 5., 1.),
    /// Track height in points.
    Rail => ("geometry.rail", 1., 14., 1.),
    /// Thumb width in relative units.
    ThumbW => ("geometry.thumb_width", 0.6, 2.5, 1.),
    /// Thumb height in relative units.
    ThumbH => ("geometry.thumb_height", 0.6, 2., 1.),
    /// Switch width in relative units.
    Toggle => ("geometry.switch_width", 2., 4., 1.),
    /// Settling time in milliseconds.
    Settle => ("motion.settling_ms", 40., 900., 1.),
    /// Overshoot as a percentage.
    Overshoot => ("motion.overshoot", 0., 25., 100.),
    /// Drag response in milliseconds.
    Follow => ("motion.follow_ms", 0., 400., 1.),
    /// Hold delay in milliseconds.
    Hold => ("interaction.hold_ms", 0., 320., 1.),
    /// Drag threshold in points.
    Travel => ("interaction.travel", 0., 10., 1.),
    /// Press duration in milliseconds.
    Duration => ("motion.duration_ms", 0., 800., 1.),
    /// Tap feedback in milliseconds.
    Flash => ("motion.flash_ms", 40., 350., 1.),
    /// Press response as a percentage.
    Pulse => ("motion.pulse", 0., 24., 100.),
    /// Text weight in font units.
    Weight => ("typography.weight", 300., 700., 1.),
    /// Code size in points.
    Mono => ("typography.code_size", 9., 18., 1.),
    /// Line height relative to the type size.
    Line => ("typography.line_height", 1., 1.8, 1.),
    /// Extra clearance in relative units.
    LinePad => ("geometry.line_padding", 0., 2., 1.),
    /// Row radius as a percentage.
    ListCurve => ("geometry.row_radius", 8., 50., 100.),
    /// Selected tint as a percentage.
    SelectTint => ("lighting.selected_tint", 0., 65., 100.),
    /// Branch delay in milliseconds.
    Branch => ("interaction.branch_ms", 0., 500., 1.),
    /// Pointer grace in milliseconds.
    Grace => ("interaction.grace_ms", 0., 500., 1.),
    /// Wheel settling in milliseconds.
    Glide => ("motion.glide_ms", 0., 650., 1.),
    /// Scroll indicator in milliseconds.
    Fade => ("motion.fade_ms", 0., 1600., 1.),
    /// Aim tolerance in points.
    Intent => ("interaction.aim_tolerance", 0., 20., 1.),
    /// Check center X as a percentage.
    WeightX => ("geometry.check_x", -15., 15., 100.),
    /// Check center Y as a percentage.
    WeightY => ("geometry.check_y", -15., 15., 100.),
}
use Param::*;
impl Param {
    /// Pointer decisions belong to the host and remain independent of visual overrides.
    const INPUT: [Self; 5] = [Hold, Travel, Branch, Grace, Intent];

    /// Keep the gallery's existing input controls separate from the style API.
    fn check_visual(self, previous: f32, value: f32) -> Result<(), ConfigError> {
        if Self::INPUT.contains(&self) && previous != value {
            return Err(ConfigError::new(
                self.spec().0,
                "input behavior is independent of style",
            ));
        }
        Ok(())
    }
}

/// Numeric interval and step for rotary and linear controls.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Spec {
    /// Smallest supported value.
    pub min: f32,
    /// Largest supported value.
    pub max: f32,
    /// Increment for keyboard and pointer changes.
    pub step: f32,
}
impl Spec {
    /// Snap a value to the closest step within the interval.
    pub fn quantize(&self, v: f32) -> f32 {
        (self.min + ((v - self.min) / self.step).round() * self.step).clamp(self.min, self.max)
    }
}

/// Target shape for controls that support either type of corner.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    /// Fully rounded ends.
    Pill,
    /// Rounded rectangles with configurable corner extent.
    Rounded,
}

/// Resolved measurements, lighting and motion. Changes are local to a copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    /// Scalar properties in native control units.
    values: [f32; Param::ALL.len()],
    /// Target shape of selectable controls.
    pub shape: Shape,
    /// Optional button-specific radius as a fraction of button height.
    button_corner: Option<f32>,
    /// Optional gap on each side of a selected tab, relative to the strip height.
    tab_inset: Option<f32>,
    /// Tangent length relative to the corner radius.
    pub(crate) tangent_span: f32,
    /// Normalized check-mark strokes.
    pub(crate) check_path: [[f32; 4]; 2],
    /// Dial scale and chart divisions.
    pub(crate) instruments: Settings,
    /// Inner and outer shadow profiles.
    pub(crate) lighting: Lighting,
}
impl Default for Style {
    /// Read the embedded values once, independently of the application.
    fn default() -> Self {
        /// Validated built-in style.
        static DEFAULT: OnceLock<Style> = OnceLock::new();
        *DEFAULT.get_or_init(|| {
            Self::read(include_str!("../assets/style.json"), None).expect("built-in style")
        })
    }
}
impl Style {
    /// Apply a partial document to the built-in style.
    pub fn from_json(source: &str) -> Result<Self, ConfigError> {
        Self::default().overlay(source)
    }
    /// Derive a local style, inheriting this style's omitted properties.
    pub fn overlay(self, source: &str) -> Result<Self, ConfigError> {
        Self::read(source, Some(&self))
    }
    /// Decode the same set of fields for embedded defaults and partial updates.
    fn read(source: &str, base: Option<&Self>) -> Result<Self, ConfigError> {
        let mut p = Properties::parse(
            source,
            &[
                "typography",
                "geometry",
                "motion",
                "lighting",
                "dial",
                "meter",
                "interaction",
            ],
        )?;
        let mut values = [0.; Param::ALL.len()];
        for &key in Param::ALL {
            let (path, low, high, scale) = key.spec();
            let inherited = base.map(|s| s.get(key));
            values[key as usize] = p.decode(path, inherited, |raw| {
                let v = bounded(path, raw, low / scale, high / scale)?;
                let value = (v * scale).clamp(low, high);
                if let Some(previous) = inherited {
                    key.check_visual(previous, value)?;
                }
                Ok(value)
            })?;
        }
        let check_path: [[f32; 4]; 2] =
            p.read("geometry.check_path", base.map(|s| s.check_path))?;
        for [x, y, u, v] in check_path {
            if [x, y, u, v].iter().any(|p| !(-1.0..=1.0).contains(p))
                || (x - u).hypot(y - v) <= f32::EPSILON
            {
                return Err(ConfigError::new(
                    "geometry.check_path",
                    "expected two nonzero strokes in normalized coordinates",
                ));
            }
        }
        let style = Self {
            values,
            shape: p.read("geometry.shape", base.map(|s| s.shape))?,
            button_corner: p.read("geometry.button_corner", base.map(|s| s.button_corner))?,
            tab_inset: p.read("geometry.tab_inset", base.map(|s| s.tab_inset))?,
            tangent_span: p.number(
                "geometry.tangent_span",
                base.map(|s| s.tangent_span),
                1.,
                2.5,
            )?,
            check_path,
            instruments: Settings::read(&mut p, base.map(|s| s.instruments))?,
            lighting: Lighting::read(&mut p, base.map(|s| s.lighting))?,
        };
        p.finish()?;
        style.validate_geometry()
    }
    /// Rust setters and documents share the same geometric limits.
    fn validate_geometry(self) -> Result<Self, ConfigError> {
        if let Some(corner) = self.button_corner {
            bounded("geometry.button_corner", corner, 0., 0.5)?;
        }
        if let Some(inset) = self.tab_inset
            && !(0.0..0.5).contains(&inset)
        {
            return Err(ConfigError::new(
                "geometry.tab_inset",
                "expected a nonnegative fraction below half the strip height",
            ));
        }
        Ok(self)
    }
    /// Override the button corner fraction. Pass None to follow the general shape.
    pub fn with_button_corner(mut self, fraction: Option<f32>) -> Result<Self, ConfigError> {
        self.button_corner = fraction;
        self.validate_geometry()
    }
    /// Set a per-side gap relative to strip height. None follows normal clearance.
    pub fn with_tab_inset(mut self, fraction: Option<f32>) -> Result<Self, ConfigError> {
        self.tab_inset = fraction;
        self.validate_geometry()
    }
    /// Set a scalar in native units, rejecting out-of-range and non-finite values.
    pub fn with(mut self, key: Param, value: f32) -> Result<Self, ConfigError> {
        let (path, min, max, _) = key.spec();
        key.check_visual(self.get(key), value)?;
        self.values[key as usize] = bounded(path, value, min, max)?;
        Ok(self)
    }
    /// Choose the shape independently of the theme.
    pub fn with_shape(mut self, shape: Shape) -> Self {
        self.shape = shape;
        self
    }
    /// Set the inset as a fraction of content height.
    pub fn with_clearance(self, fraction: f32) -> Result<Self, ConfigError> {
        self.with(Clearance, fraction * 100.)
    }
    /// Read a scalar in native units.
    pub fn get(&self, key: Param) -> f32 {
        self.values[key as usize]
    }
}
/// A copyable snapshot of a view’s sizing, color and motion preferences.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Design {
    /// Visual measures used by this view.
    style: Style,
    /// Optional common reference height for rounded controls in one view.
    corner_reference: Option<f32>,
    /// Colors for this view's light and dark appearances.
    pub theme: Theme,
    /// Displayed progress from light to dark.
    pub dark_mix: f32,
    /// Displayed progress from pill to rounded corners.
    pub shape_mix: f32,
    /// Whether the target uses rounded rectangles.
    pub rounded: bool,
    /// Whether to snap animations to their targets.
    pub reduced: bool,
    /// Whether tab selections may overshoot.
    pub bounce: bool,
    /// Target appearance, zero for light and one for dark.
    pub backdrop: usize,
}
impl Default for Design {
    /// Initial state.
    fn default() -> Self {
        let style = Style::default();
        let rounded = style.shape == Shape::Rounded;
        Self {
            style,
            corner_reference: None,
            theme: Theme::default(),
            dark_mix: 0.,
            shape_mix: f32::from(rounded),
            rounded,
            reduced: false,
            bounce: true,
            backdrop: 0,
        }
    }
}
impl Index<Param> for Design {
    /// Each property is a scalar.
    type Output = f32;
    /// Read one property.
    fn index(&self, p: Param) -> &f32 {
        &self.style.values[p as usize]
    }
}
impl IndexMut<Param> for Design {
    /// Borrow one property for editing.
    fn index_mut(&mut self, p: Param) -> &mut f32 {
        &mut self.style.values[p as usize]
    }
}
impl Design {
    /// Derive a view with an independent palette.
    pub fn with_theme(mut self, theme: Theme) -> Self {
        self.theme = theme;
        self
    }
    /// Replace the style and settle its shape without changing the appearance.
    pub fn with_style(mut self, mut style: Style) -> Self {
        for key in Param::INPUT {
            style.values[key as usize] = self[key];
        }
        self.style = style;
        self.with_shape(style.shape)
    }
    /// Current style with the latest target shape, including live adjustments.
    pub fn style(&self) -> Style {
        self.style.with_shape(if self.rounded {
            Shape::Rounded
        } else {
            Shape::Pill
        })
    }
    /// Set a static corner choice for a view or control group.
    pub fn with_shape(mut self, shape: Shape) -> Self {
        self.rounded = shape == Shape::Rounded;
        self.shape_mix = f32::from(self.rounded);
        self
    }
    /// Adjust only the clearance, preserving active transitions.
    pub fn with_clearance(mut self, fraction: f32) -> Result<Self, ConfigError> {
        self.style = self.style.with_clearance(fraction)?;
        Ok(self)
    }
    /// Instrument measures shared by drawing and drag tracking.
    pub fn instruments(&self) -> &Settings {
        &self.style.instruments
    }
    /// Shadow profile and transient feedback.
    pub(crate) fn lighting(&self) -> &Lighting {
        &self.style.lighting
    }
    /// Convert a percentage to a unit fraction.
    pub fn ratio(self, p: Param) -> f32 {
        self[p] / 100.
    }
    /// Height required for both icons and text.
    pub fn content(self) -> f32 {
        self[Icon].max(self[Font] * self[Line])
    }
    /// Clearance between nested outlines.
    pub fn inset(self) -> f32 {
        self.content() * self.ratio(Clearance)
    }
    /// Horizontal text padding.
    pub fn pad(self) -> f32 {
        self.inset() * self[Pad]
    }
    /// Spacing between adjacent controls.
    pub fn gap(self) -> f32 {
        self.inset() * self[Gap]
    }
    /// Height of a label with its top and bottom insets.
    pub fn row(self) -> f32 {
        self.content() + 2. * self.inset()
    }
    /// Control height including the channel around a moving selection.
    pub fn outer(self) -> f32 {
        self.row() + 2. * self.inset()
    }
    /// Scale the content metrics without changing relative gaps or optical ratios.
    pub fn scaled(mut self, factor: f32) -> Self {
        for k in [Icon, Font, Mono, Rail, Stroke] {
            self[k] *= factor
        }
        self
    }
    /// Resolve the configured corner fraction against one reference height in
    /// points. None restores per-control sizing. Pill mode keeps its round ends.
    pub fn with_corner_reference(mut self, height: Option<f32>) -> Result<Self, ConfigError> {
        self.corner_reference = height
            .map(|v| bounded("corner reference", v, 0., f32::MAX))
            .transpose()?;
        Ok(self)
    }
    /// Whether plain fields and rows use the common face instead of a nested profile.
    pub(crate) fn uniform_corners(self) -> bool {
        self.corner_reference.is_some()
    }
    /// Selection row height with additional line clearance.
    pub fn list_row(self) -> f32 {
        self.row() + self.inset() * self[LinePad]
    }
    /// Corner extent for a list selection.
    pub fn list_radius(self) -> f32 {
        if self.uniform_corners() {
            return self.radius(self.list_row());
        }
        self.list_row()
            * self
                .ratio(ListCurve)
                .min(self.radius(self.list_row()) / self.list_row())
    }
    /// Corner extent for push buttons, latching buttons and selected segments.
    pub fn button_radius(self, height: f32) -> f32 {
        self.style
            .button_corner
            .map_or_else(|| self.radius(height), |fraction| height * fraction)
    }
    /// Resolve the gap without changing the outer size, type metrics or field insets.
    pub fn tab_inset(self, height: f32) -> f32 {
        self.style
            .tab_inset
            .map_or_else(|| self.inset(), |fraction| height * fraction)
            .min(height / 2.)
    }
    /// Current corner extent for the shorter side.
    pub fn radius(self, h: f32) -> f32 {
        let half = h / 2.;
        let radius = (self.corner_reference.unwrap_or(h) * self.ratio(Corner)).min(half);
        half + (radius - half) * self.shape_mix
    }
    /// Label weight in GPUI units.
    pub fn weight(self) -> FontWeight {
        FontWeight(self[Weight])
    }
    /// Interpolate between the platform's ordinary weight and the selected label.
    pub fn selection_weight(self, amount: f32) -> FontWeight {
        let base = FontWeight::NORMAL.0;
        FontWeight(base + (self[Weight] - base) * amount)
    }
    /// Advance a spring toward its target with the active motion policy.
    pub fn response(self, s: &mut motion::Spring, target: f32, dt: f32) {
        if self.reduced {
            *s = motion::Spring::at(target)
        } else if s.goal != target {
            s.goal = target;
        } else {
            self.motion().apply(s, dt)
        }
    }
    /// Foreground of text-only actions.
    pub fn action_ink(self) -> u32 {
        self.muted()
    }
    /// Selected accent for the current appearance.
    pub fn accent(self) -> u32 {
        renderer::packed(renderer::theme(self).accent)
    }
    /// Whether the target appearance is dark.
    pub fn dark(self) -> bool {
        self.backdrop == 1
    }
    /// Keyboard focus ring.
    pub fn focus_ink(self) -> u32 {
        renderer::packed(renderer::theme(self).focus)
    }
    /// Primary text.
    pub fn ink(self) -> u32 {
        renderer::packed(renderer::theme(self).text_primary)
    }
    /// Reading area.
    pub fn paper(self) -> u32 {
        renderer::packed(renderer::theme(self).sheet)
    }
    /// Secondary text.
    pub fn muted(self) -> u32 {
        renderer::packed(renderer::theme(self).text_secondary)
    }
    /// Text on a raised control.
    pub fn control_ink(self) -> u32 {
        self.ink()
    }
    /// Text on a recessed track.
    pub fn track_ink(self) -> u32 {
        self.muted()
    }
    /// Text over a solid action.
    pub fn key_ink(self) -> u32 {
        renderer::packed(renderer::theme(self).solid_btn_fg)
    }
    /// Mark drawn on the selected accent.
    pub fn on_accent(self) -> u32 {
        renderer::packed(renderer::theme(self).on_accent)
    }
    /// Width of the switch track at the current content size.
    pub fn switch_width(self) -> f32 {
        self.content() * self[Toggle]
    }
    /// Diameter of the resting switch handle.
    pub fn switch_thumb(self) -> f32 {
        self.content()
    }

    /// Move the label while keeping the hit box fixed.
    pub fn press_offset(self, height: f32, amount: f32) -> f32 {
        height * amount * self.ratio(PressTravel)
    }
    /// A critically damped response reaches 98 percent at the configured settling time.
    pub fn settling_rate(self) -> f32 {
        crate::metrics::CRITICAL_RATE / (self[Settle] / 1000.)
    }
    /// Resolve timing and damping for the current settings.
    pub fn motion(self) -> crate::motion::Response {
        // Invert the peak overshoot of a unit step. Use the 2% error envelope
        // for settling, with (1 + x) exp(-x) = .02 at critical damping.
        let over = self.ratio(Overshoot);
        let time = self[Settle] / 1000.;
        let (rate, damping) = if over == 0. {
            (self.settling_rate(), 1.)
        } else {
            let d = -over.ln();
            let z = d / d.hypot(std::f32::consts::PI);
            (-(0.02 * (1. - z * z).sqrt()).ln() / (z * time), z)
        };
        crate::motion::Response {
            reduced: self.reduced,
            rate,
            damping,
            follow: self[Follow] / 1000.,
            hold: self[Hold] / 1000.,
            tap: self[Flash] / 1000.,
            duration: self[Duration] / 1000.,
            threshold: self[Travel],
        }
    }
}
