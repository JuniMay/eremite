//! Light and dark graphite colors, bevels and shadows.
//! All rendering is local to this crate. No window or platform effects are required.
use crate::design::{Design, Param::*};
use crate::properties::{ConfigError, Properties, bounded};
use gpui::{BoxShadow, Rgba as Color, px, rgb, rgba};
use std::sync::OnceLock;

/// Interpolate the four color channels with a bounded weight.
pub fn lerp_rgba(a: Color, b: Color, t: f32) -> Color {
    if t <= 0. {
        return a;
    }
    if t >= 1. {
        return b;
    }
    let mix = |x: f32, y: f32| x + (y - x) * t;
    Color {
        r: mix(a.r, b.r),
        g: mix(a.g, b.g),
        b: mix(a.b, b.b),
        a: mix(a.a, b.a),
    }
}

/// A vertical fill and the corresponding inner border.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceTokens {
    /// Fill at the upper edge.
    pub top: Color,
    /// Fill at the lower edge.
    pub bottom: Color,
    /// Upper border color.
    pub bevel_top: Color,
    /// Lower border color.
    pub bevel_bottom: Color,
}
impl SurfaceTokens {
    /// Set the two fill colors followed by the two border colors.
    pub fn new(top: Color, bottom: Color, bevel_top: Color, bevel_bottom: Color) -> Self {
        Self {
            top,
            bottom,
            bevel_top,
            bevel_bottom,
        }
    }
    /// Apply signed lightness offsets to the top, bottom and two edge colors.
    pub(crate) fn shaded(base: Color, offsets: [f32; 4], strength: f32) -> Self {
        let [top, bottom, rim, foot] = offsets.map(|v| {
            let target = rgb(if v < 0. { 0 } else { 0xffffff });
            lerp_rgba(base, target, v.abs() * strength)
        });
        Self::new(top, bottom, rim, foot)
    }
    /// Construct a solid fill with one border color.
    pub fn flat(fill: Color, rim: Color) -> Self {
        Self::new(fill, fill, rim, rim)
    }
    /// Blend all four stops.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            lerp_rgba(self.top, other.top, t),
            lerp_rgba(self.bottom, other.bottom, t),
            lerp_rgba(self.bevel_top, other.bevel_top, t),
            lerp_rgba(self.bevel_bottom, other.bevel_bottom, t),
        )
    }
    /// Mix all stops toward a single hover color.
    pub fn tinted(self, c: Color, t: f32) -> Self {
        self.lerp(Self::flat(c, c), t)
    }
}

/// Three two-digit color channels.
const RGB_DIGITS: usize = 6;
/// An extra byte carries opacity.
const RGBA_DIGITS: usize = RGB_DIGITS + 2;

/// Declare each property once. Its field name is also the JSON key and diagnostic path.
macro_rules! theme_section {
    (#[$section:meta] $name:ident { $(#[$doc:meta] $field:ident: $ty:ty => $decode:expr,)* }) => {
        #[$section]
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name {
            $(#[$doc] pub $field: $ty,)*
        }
        impl $name {
            /// Decode the named properties over the corresponding parent values.
            fn read(p: &mut Properties, group: &str, base: Option<&Self>) -> Result<Self, ConfigError> {
                Ok(Self {
                    $($field: $decode(p, &format!("{group}.{}", stringify!($field)), base.map(|b| b.$field))?,)*
                })
            }
        }
    };
}

theme_section! {
    /// Color roles for a single light or dark appearance.
    Appearance {
        /// Four tint coefficients relative to the active color.
        accent_mix: [f32; 4] => offsets,
        /// Background of the main reading area.
        background: u32 => color::<RGB_DIGITS>,
        /// Elevated surface color.
        surface: u32 => color::<RGB_DIGITS>,
        /// Background for recessed controls.
        surface_subtle: u32 => color::<RGB_DIGITS>,
        /// Hairline around a surface.
        border: u32 => color::<RGB_DIGITS>,
        /// Divider around an elevated control.
        border_strong: u32 => color::<RGB_DIGITS>,
        /// Text on the main surface.
        text: u32 => color::<RGB_DIGITS>,
        /// Ink for helper text and quiet actions.
        muted: u32 => color::<RGB_DIGITS>,
        /// Text on the solid action button.
        solid_btn_fg: u32 => color::<RGB_DIGITS>,
        /// Resting switch track.
        switch_off: u32 => color::<RGB_DIGITS>,
        /// Ambient shadow in RGBA.
        shadow_ambient: u32 => color::<RGBA_DIGITS>,
        /// Short contact shadow in RGBA.
        shadow_contact: u32 => color::<RGBA_DIGITS>,
        /// Current accent color.
        accent: u32 => color::<RGB_DIGITS>,
        /// Tint target for hover transitions.
        hover: u32 => color::<RGB_DIGITS>,
        /// Solid fill at zero bevel.
        solid_flat: u32 => color::<RGB_DIGITS>,
        /// Raised control fill and edge.
        raised_surface: [u32; 4] => stops,
        /// High-contrast action fill and edge.
        solid_surface: [u32; 4] => stops,
        /// Inset track fill and edge.
        well_surface: [u32; 4] => stops,
        /// Card and popup fill and edge.
        card_surface: [u32; 4] => stops,
        /// Composer well fill and edge.
        composer_surface: [u32; 4] => stops,
        /// Ink of check marks over the accent.
        on_accent: u32 => color::<RGB_DIGITS>,
        /// Focus ring for keyboard navigation.
        focus: u32 => color::<RGB_DIGITS>,
        /// Hint text in an empty field.
        placeholder: u32 => color::<RGB_DIGITS>,
        /// Insertion point in an editable line.
        caret: u32 => color::<RGB_DIGITS>,
        /// Highlight behind selected text, in RGBA.
        selection: u32 => color::<RGBA_DIGITS>,
        /// Background of the picker arrows.
        indicator: u32 => color::<RGB_DIGITS>,
        /// Scroll thumb in RGBA.
        scroll_thumb: u32 => color::<RGBA_DIGITS>,
        /// Picker separator in RGBA.
        menu_separator: u32 => color::<RGBA_DIGITS>,
        /// Grouped row separator in RGBA.
        group_separator: u32 => color::<RGBA_DIGITS>,
    }
}
theme_section! {
    /// Four signed lightness offsets per switch state and the thumb colors.
    Switch {
        /// Off-state gradient relative to the switch background.
        off_track: [f32; 4] => offsets,
        /// On-state gradient relative to the accent.
        on_track: [f32; 4] => offsets,
        /// Upper edge of the thumb.
        knob_top: u32 => color::<RGB_DIGITS>,
        /// Lower edge of the thumb.
        knob_bottom: u32 => color::<RGB_DIGITS>,
        /// Suppress a floating shadow on a flat track.
        knob_shadow_threshold: f32 => unit,
    }
}

/// Appearance endpoints and switch colors independent of layout and interaction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Theme {
    /// Daylight colors.
    pub light: Appearance,
    /// Night colors.
    pub dark: Appearance,
    /// Shared switch finish.
    pub switch: Switch,
}
/// Decode an exact-width RGB or RGBA value without dropping an alpha channel.
fn hex(path: &str, text: &str, digits: usize) -> Result<u32, ConfigError> {
    let raw = text.strip_prefix('#').unwrap_or_default();
    if raw.len() != digits || !raw.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(ConfigError::new(
            path,
            if digits == RGB_DIGITS {
                "expected #RRGGBB"
            } else {
                "expected #RRGGBBAA"
            },
        ));
    }
    u32::from_str_radix(raw, 16).map_err(|e| ConfigError::new(path, e))
}
/// RGB uses six hex digits. RGBA adds two for opacity.
fn color<const DIGITS: usize>(
    p: &mut Properties,
    path: &str,
    base: Option<u32>,
) -> Result<u32, ConfigError> {
    p.decode(path, base, |text: String| hex(path, &text, DIGITS))
}
/// Keep the fill and edge stops in top-to-bottom order.
fn stops(p: &mut Properties, path: &str, base: Option<[u32; 4]>) -> Result<[u32; 4], ConfigError> {
    p.decode(path, base, |colors: [String; 4]| {
        let mut result = [0; 4];
        for (i, text) in colors.iter().enumerate() {
            result[i] = hex(&format!("{path}[{i}]"), text, RGB_DIGITS)?;
        }
        Ok(result)
    })
}
/// Read a unit fraction.
fn unit(p: &mut Properties, path: &str, base: Option<f32>) -> Result<f32, ConfigError> {
    p.number(path, base, 0., 1.)
}
/// Offsets interpolate toward white or black by at most the whole channel range.
fn offsets(
    p: &mut Properties,
    path: &str,
    base: Option<[f32; 4]>,
) -> Result<[f32; 4], ConfigError> {
    let values = p.read(path, base)?;
    for v in values {
        bounded(path, v, -1., 1.)?;
    }
    Ok(values)
}
impl Default for Theme {
    /// Decode the built-in palette once.
    fn default() -> Self {
        /// Immutable fallback for new views.
        static DEFAULT: OnceLock<Theme> = OnceLock::new();
        *DEFAULT.get_or_init(|| {
            Self::read(include_str!("../assets/theme.json"), None).expect("built-in theme")
        })
    }
}
impl Theme {
    /// Override the built-in colors with a partial document.
    pub fn from_json(source: &str) -> Result<Self, ConfigError> {
        Self::default().overlay(source)
    }
    /// Override this theme, inheriting the rest of each appearance.
    pub fn overlay(self, source: &str) -> Result<Self, ConfigError> {
        Self::read(source, Some(&self))
    }
    /// Select a single accent for both appearances.
    pub fn with_accent(mut self, rgb: u32) -> Self {
        self.light.accent = rgb;
        self.dark.accent = rgb;
        self
    }
    /// Load named color roles without accepting rendering code.
    fn read(source: &str, base: Option<&Self>) -> Result<Self, ConfigError> {
        let mut p = Properties::parse(source, &["light", "dark", "switch"])?;
        let theme = Self {
            light: Appearance::read(&mut p, "light", base.map(|b| &b.light))?,
            dark: Appearance::read(&mut p, "dark", base.map(|b| &b.dark))?,
            switch: Switch::read(&mut p, "switch", base.map(|b| &b.switch))?,
        };
        p.finish()?;
        Ok(theme)
    }
}
/// Resolved colors for one frame of a theme transition.
#[derive(Clone, Copy)]
pub struct Palette {
    /// Background of the main reading area.
    pub sheet: Color,
    /// Hairline around a surface.
    pub border: Color,
    /// Divider around an elevated control.
    pub border_strong: Color,
    /// Text on the main surface.
    pub text_primary: Color,
    /// Ink for helper text and quiet actions.
    pub text_secondary: Color,
    /// Text on the solid action button.
    pub solid_btn_fg: Color,
    /// Resting switch track.
    pub switch_off: Color,
    /// Current accent color.
    pub accent: Color,
    /// Focus ring on keyboard traversal.
    pub focus: Color,
    /// Empty field hint.
    pub placeholder: Color,
    /// Insertion point.
    pub caret: Color,
    /// Selected text background.
    pub selection: Color,
    /// Picker arrow background.
    pub indicator: Color,
    /// Scroll thumb in RGBA.
    pub scroll_thumb: Color,
    /// Picker separator in RGBA.
    pub menu_separator: Color,
    /// Grouped row separator in RGBA.
    pub group_separator: Color,
    /// Ink for a check over the accent.
    pub on_accent: Color,
    /// Tint target for hover transitions.
    pub hover: Color,
    /// Raised control fill and edge.
    pub raised_surface: SurfaceTokens,
    /// High-contrast action fill and edge.
    pub solid_surface: SurfaceTokens,
    /// Active slider and check colors.
    pub accent_surface: SurfaceTokens,
    /// Inset track fill and edge.
    pub well_surface: SurfaceTokens,
    /// Card and popup fill and edge.
    pub card_surface: SurfaceTokens,
    /// Composer well fill and edge.
    pub composer_surface: SurfaceTokens,
    /// Fraction of directional lighting to retain.
    pub bevel_strength: f32,
    /// Geometry of the three shadow layers.
    shadows: [[f32; 3]; 3],
    /// Resolved ambient shadow.
    ambient: Color,
    /// Resolved contact shadow.
    contact: Color,
}

impl Palette {
    /// Resolve the two endpoints using the caller's current theme progress.
    pub fn new(d: Design) -> Self {
        let (l, r) = (&d.theme.light, &d.theme.dark);
        let t = d.dark_mix;
        let color = |x, y| lerp_rgba(rgb(x), rgb(y), t);
        let surface = color(l.surface, r.surface);
        let border = color(l.border, r.border);
        let border_strong = color(l.border_strong, r.border_strong);
        let well = color(l.surface_subtle, r.surface_subtle);
        let light = d.ratio(Bevel);
        let pair = |a: [u32; 4], b: [u32; 4], fill, edge| {
            let c = |i: usize| color(a[i], b[i]);
            SurfaceTokens::flat(fill, edge).lerp(SurfaceTokens::new(c(0), c(1), c(2), c(3)), light)
        };
        let accent = color(l.accent, r.accent);
        let offsets =
            std::array::from_fn(|i| l.accent_mix[i] + (r.accent_mix[i] - l.accent_mix[i]) * t);
        let alpha_color = |a, b| lerp_rgba(rgba(a), rgba(b), t);
        let shadow = |a, b| {
            let mut c = alpha_color(a, b);
            c.a *= d.ratio(Shadow);
            c
        };
        let solid = color(l.solid_flat, r.solid_flat);
        Self {
            sheet: color(l.background, r.background),
            border,
            border_strong,
            text_primary: color(l.text, r.text),
            text_secondary: color(l.muted, r.muted),
            solid_btn_fg: color(l.solid_btn_fg, r.solid_btn_fg),
            switch_off: color(l.switch_off, r.switch_off),
            accent,
            on_accent: color(l.on_accent, r.on_accent),
            focus: color(l.focus, r.focus),
            placeholder: color(l.placeholder, r.placeholder),
            caret: color(l.caret, r.caret),
            selection: alpha_color(l.selection, r.selection),
            scroll_thumb: alpha_color(l.scroll_thumb, r.scroll_thumb),
            menu_separator: alpha_color(l.menu_separator, r.menu_separator),
            group_separator: alpha_color(l.group_separator, r.group_separator),
            indicator: color(l.indicator, r.indicator),
            shadows: d.lighting().shadows,
            hover: color(l.hover, r.hover),
            raised_surface: pair(l.raised_surface, r.raised_surface, surface, border_strong),
            solid_surface: pair(l.solid_surface, r.solid_surface, solid, solid),
            well_surface: pair(l.well_surface, r.well_surface, well, border),
            card_surface: pair(l.card_surface, r.card_surface, surface, border),
            composer_surface: pair(l.composer_surface, r.composer_surface, well, border),
            accent_surface: SurfaceTokens::shaded(accent, offsets, light),
            bevel_strength: light,
            ambient: shadow(l.shadow_ambient, r.shadow_ambient),
            contact: shadow(l.shadow_contact, r.shadow_contact),
        }
    }
    /// A small contact shadow below an elevated control.
    pub fn control_shadow(self) -> Vec<BoxShadow> {
        vec![self.shadow(self.contact, 0)]
    }
    /// A wider ambient shadow plus a short contact edge below a floating panel.
    pub fn popover_shadow(self) -> Vec<BoxShadow> {
        vec![self.shadow(self.ambient, 1), self.shadow(self.contact, 2)]
    }
    /// Each layer specifies its downward offset, blur and spread in points.
    fn shadow(self, c: Color, index: usize) -> BoxShadow {
        let [dy, blur, spread] = self.shadows[index];
        BoxShadow::new(px(0.), px(dy), c.into())
            .blur_radius(px(blur))
            .spread_radius(px(spread))
    }
}

/// Regression checks.
#[cfg(test)]
mod tests {
    use super::*;
    /// A fully selected face must retain the exact four color stops.
    #[test]
    fn interpolating_to_solid_returns_the_original_rgb() {
        let t = Palette::new(Design::default());
        assert_eq!(t.raised_surface.lerp(t.solid_surface, 1.), t.solid_surface);
        assert_eq!(t.well_surface.lerp(t.raised_surface, 0.), t.well_surface);
    }
}
