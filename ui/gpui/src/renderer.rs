//! Draw the theme's colors and shadows on the caller's contours.
use super::*;
use crate::palette::{Palette, SurfaceTokens, lerp_rgba};
use gpui::Rgba as Color;
/// Keep the theme's actual RGB channels and convert only at GPUI's text boundary.
pub(crate) fn packed(c: Color) -> u32 {
    u32::from(c) >> 8
}

/// Cache resolved colors while gesture-only state changes.
pub(crate) fn theme(d: Design) -> Palette {
    thread_local! {
       /// Cached color recipe for the current thread.
       static LAST:RefCell<Option<(Design,Palette)>>=const {RefCell::new(None)};
    }
    LAST.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((last, t)) = &*cache
            && last.theme == d.theme
            && last.lighting() == d.lighting()
            && last.dark_mix == d.dark_mix
            && last[Shadow] == d[Shadow]
            && last[Bevel] == d[Bevel]
        {
            return *t;
        }
        let t = Palette::new(d);
        *cache = Some((d, t));
        t
    })
}
/// Interpolate the four switch stops while the handle follows a drag.
fn switch_track(t: &Palette, amount: f32, d: Design) -> SurfaceTokens {
    let recipe = d.theme.switch;
    let track = |base, stops| SurfaceTokens::shaded(base, stops, t.bevel_strength);
    track(t.switch_off, recipe.off_track).lerp(track(t.accent, recipe.on_track), amount)
}

/// Keep labels on a steady plane while showing the existing live press feedback.
fn tokens(key: Key, d: Design, t: &Palette) -> SurfaceTokens {
    use Finish::*;
    let mix = key.mix.clamp(0., 1.);
    let press = key.wet.clamp(0., 1.);
    let hover = key.hot.clamp(0., 1.);
    let raised = t.raised_surface;
    let base = match key.finish {
        Bed {
            kind: track::Kind::Switch,
            ..
        } => return switch_track(t, mix, d),
        Bed { .. } | TabTrack | Well => return t.well_surface,
        Handle(track::Kind::Slider) => t.accent_surface,
        Handle(track::Kind::Switch) => {
            let top = rgb(d.theme.switch.knob_top);
            let bottom = lerp_rgba(top, rgb(d.theme.switch.knob_bottom), t.bevel_strength);
            SurfaceTokens::new(top, bottom, top, bottom)
        }
        Handle(track::Kind::Tab) | Button | Action | Close | Dial => raised,
        RaisedRow => raised.tinted(t.accent, mix),
        Primary => t.solid_surface,
        Choice => raised.lerp(t.solid_surface, mix),
        Toggle => {
            // Keep the selected fill and reverse the lighting when the toggle latches.
            let solid = t.solid_surface;
            raised.lerp(
                SurfaceTokens::new(solid.bottom, solid.top, solid.bevel_bottom, solid.bevel_top),
                mix,
            )
        }
        Field | Composer => {
            let mut well = if key.finish == Composer {
                t.composer_surface
            } else {
                t.well_surface
            };
            let focus = key.mix.abs().max(press);
            well.bevel_top = lerp_rgba(well.bevel_top, t.accent, focus);
            well.bevel_bottom = lerp_rgba(well.bevel_bottom, t.accent, focus);
            return well;
        }
        Accent => t
            .well_surface
            .lerp(SurfaceTokens::flat(t.accent, t.accent), mix),
        AccentBar => return SurfaceTokens::flat(t.accent, t.accent),
        Group | List | Popup | Callout(..) | Frame => return t.card_surface,
        Screen => return t.well_surface,
        Wash(c) => return SurfaceTokens::flat(rgb(c), rgb(c)),
    };
    let hover_stop = base.tinted(t.hover, d.ratio(Hover) * hover);
    let pressed = match key.finish {
        Primary | Toggle | Choice => hover_stop.tinted(t.solid_btn_fg, d.ratio(Hover)),
        Accent | Handle(track::Kind::Slider | track::Kind::Switch) => {
            hover_stop.tinted(t.hover, d.ratio(Hover))
        }
        _ => t.well_surface,
    };
    hover_stop.lerp(pressed, press)
}

/// Draw one contact shadow for raised controls and two layers for popovers.
pub(super) fn shadows(k: Key, d: Design) -> Vec<gpui::BoxShadow> {
    use Finish::*;
    let t = theme(d);
    let mut layers = match k.finish {
        Popup | Callout(..) => return t.popover_shadow(),
        Handle(track::Kind::Switch) if t.bevel_strength <= d.theme.switch.knob_shadow_threshold => {
            return Vec::new();
        }
        Handle(_) | Button | Action | Primary | Toggle | Choice | Close | Dial => {
            t.control_shadow()
        }
        _ => return Vec::new(),
    };
    let seated = if k.finish == Toggle {
        1. - (1. - k.wet.clamp(0., 1.)) * (1. - k.mix.clamp(0., 1.))
    } else {
        k.wet.clamp(0., 1.)
    };
    if seated >= 1. {
        return Vec::new();
    }
    for layer in &mut layers {
        layer.offset.y *= paper::relative(d, Depth);
        layer.color.a *= 1. - seated;
    }
    layers
}

/// The inner shadow must stay graded even against very dark graphite.
/// Compress the change in proportion to the remaining channel range.
fn shade_channel(value: f32, delta: f32) -> f32 {
    let available = if delta < 0. { value } else { 1. - value };
    if available == 0. {
        value
    } else {
        value + delta * available / (available + delta.abs())
    }
}

/// Cache a selected row and its shadow as one sprite. The shadow follows the
/// same continuous contour as the face, even as the sidebar changes width.
pub(super) fn sprite_pixels(key: Key, d: Design) -> (RgbaImage, f32) {
    let face = raster(key, d);
    if key.finish != Finish::RaisedRow {
        return (face, 0.);
    }
    let palette = theme(d);
    let [offset, blur, spread] = d.lighting().shadows[0];
    let dy = offset * paper::relative(d, Depth);
    let color: Color = palette.control_shadow()[0].color.into();
    if color.a == 0. || key.wet >= 1. {
        return (face, 0.);
    }
    // Three standard deviations include the visible tail of the blur.
    let sigma = blur * SCALE / 2.;
    let pad = ((dy.abs() + spread.max(0.)) * SCALE + 3. * sigma).ceil() as u32;
    let margin = pad as f32 / SCALE;
    let [_, _, w, h] = key.rect;
    let shape = key.outline(d);
    let mask =
        image::GrayImage::from_fn(face.width() + 2 * pad, face.height() + 2 * pad, |i, j| {
            let x = (i as f32 + 0.5) / SCALE - margin - w / 2.;
            let y = (j as f32 + 0.5) / SCALE - margin - h / 2. - dy;
            let distance = shape.at(x, y).0 + key.gap + spread;
            let alpha = (0.5 + distance * SCALE).clamp(0., 1.);
            image::Luma([(255. * alpha).round() as u8])
        });
    let shadow = if sigma > 0. {
        image::imageops::blur(&mask, sigma)
    } else {
        mask
    };
    let ink = [color.r, color.g, color.b].map(|c| (c * 255.).round() as u8);
    let opacity = color.a * (1. - key.wet);
    let mut sprite = RgbaImage::from_fn(shadow.width(), shadow.height(), |x, y| {
        let a = (shadow.get_pixel(x, y)[0] as f32 * opacity).round() as u8;
        Rgba([ink[0], ink[1], ink[2], a])
    });
    image::imageops::overlay(&mut sprite, &face, i64::from(pad), i64::from(pad));
    (sprite, margin)
}

/// Draw the theme gradients on concentric perimeters. Only latched
/// controls add an inner shadow, confined to their face.
pub(super) fn raster(key: Key, d: Design) -> RgbaImage {
    let shape = key.outline(d);
    let [_, _, w, h] = key.rect;
    let stops = tokens(key, d, &theme(d));
    let recess = (key.finish == Finish::Toggle).then(|| profile::inner_shadow(d, w.min(h)));
    let stroke = if matches!(
        key.finish,
        Finish::Wash(_) | Finish::Handle(track::Kind::Switch) | Finish::AccentBar
    ) || (key.finish == Finish::Well && key.cell[1] == 0.)
    {
        0.
    } else {
        d[Stroke]
    };
    RgbaImage::from_fn(
        (w * SCALE).ceil() as u32,
        (h * SCALE).ceil() as u32,
        |i, j| {
            let x = (i as f32 + 0.5) / SCALE;
            let y = (j as f32 + 0.5) / SCALE;
            let (dist, nx, ny) = shape.at(x - w / 2., y - h / 2.);
            let depth = dist + key.gap;
            let coverage = (0.5 + depth * SCALE).clamp(0., 1.);
            if coverage == 0. {
                return Rgba([0; 4]);
            }
            let v = (y / h).clamp(0., 1.);
            let edge = lerp_rgba(stops.bevel_top, stops.bevel_bottom, v);
            let fill = lerp_rgba(stops.top, stops.bottom, v);
            let face_coverage = (0.5 + (depth - stroke) * SCALE).clamp(0., 1.);
            let mut color = lerp_rgba(edge, fill, face_coverage);
            if let Some(shade) = &recess {
                let delta =
                    key.mix * face_coverage * shade((depth - stroke).max(0.), nx, ny) / 255.;
                color.r = shade_channel(color.r, delta);
                color.g = shade_channel(color.g, delta);
                color.b = shade_channel(color.b, delta);
            }
            Rgba(
                [color.r, color.g, color.b, color.a * coverage]
                    .map(|channel| (channel * 255.).round() as u8),
            )
        },
    )
}

/// Verify the live role mapping against the local library in both themes.
#[cfg(test)]
mod tests {
    use super::*;

    /// A selection tint changes the raised row's pixels at a fixed size.
    /// Selected list rows use their actual silhouette for the contact shadow.
    #[test]
    fn geometry_selection_has_no_circular_box_shadow() {
        let d = Design::default().with_corner_reference(Some(28.)).unwrap();
        let mut key = Key::well([0., 0., 128., 26.], d, 26., 0.);
        key.finish = Finish::RaisedRow;
        key.gap = 0.;
        key.cell = [0.; 2];
        key.extent = d.list_radius();
        assert!(
            shadows(key, d).is_empty(),
            "a circular GPUI shadow surrounds the continuous row"
        );
        for theme in [0., 1.] {
            for width in [28., 64., 128.] {
                key.rect[2] = width;
                let mut design = d;
                design.dark_mix = theme;
                let (pixels, pad) = sprite_pixels(key, design);
                assert!(pad > 0.);
                let end = pixels.height() - (pad * SCALE) as u32;
                let center = pixels.width() / 2;
                let below = pixels.get_pixel(center, end)[3];
                assert!(below > 0 && below < 255);
                assert!(pixels.get_pixel((pad * SCALE) as u32, end)[3] < below);
                assert_eq!(pixels.get_pixel(center, end - 2)[3], 255);
                assert_eq!(pixels.get_pixel(0, 0)[3], 0);
            }
        }
    }

    #[test]
    fn selected_tint_reaches_the_row() {
        let mut d = Design::default();
        let mut k = Key::well([0., 0., 96., d.outer()], d, d.row(), 0.);
        k.finish = Finish::RaisedRow;
        k.mix = 0.;
        let bare = raster(k, d);
        d[SelectTint] = 40.;
        k.mix = d.ratio(SelectTint);
        let tinted = raster(k, d);
        assert!(bare != tinted, "tint had no effect on the row");
        assert_eq!(
            tokens(k, d, &theme(d)),
            theme(d).raised_surface.tinted(theme(d).accent, k.mix)
        );
        k.finish = Finish::Button;
        assert_eq!(tokens(k, d, &theme(d)), theme(d).raised_surface);
    }

    /// Resting faces preserve all four stops, including the two rim colors.
    #[test]
    fn resting_controls_match_the_palette_in_both_themes() {
        for dark in [false, true] {
            let mut d = Design::default();

            d.dark_mix = f32::from(dark);
            let original = Palette::new(d);
            let t = theme(d);
            assert_eq!(d.action_ink(), packed(original.text_secondary));
            assert_eq!(d.key_ink(), packed(original.solid_btn_fg));
            assert_eq!(d.paper(), packed(original.sheet));
            assert_eq!(d.accent(), packed(original.accent));
            let mut k = Key::well([0., 0., 96., d.outer()], d, d.row(), 0.);
            for (role, expected) in [
                (Finish::Action, original.raised_surface),
                (Finish::Primary, original.solid_surface),
                (Finish::Handle(track::Kind::Tab), original.raised_surface),
                (Finish::RaisedRow, original.raised_surface),
                (Finish::Field, original.well_surface),
                (Finish::Composer, original.composer_surface),
                (Finish::Popup, original.card_surface),
            ] {
                k.finish = role;
                assert_eq!(tokens(k, d, &t), expected);
            }
            k.finish = Finish::Action;
            assert_eq!(shadows(k, d), original.control_shadow());
            k.wet = 1.;
            assert_eq!(tokens(k, d, &t), original.well_surface);
            k.wet = 0.;
            assert_eq!(tokens(k, d, &t), original.raised_surface);
        }
    }

    /// A latched control loses its outside shadow and keeps a graded inner
    /// edge. Its label and its interior stay clear of the edge lighting.
    #[test]
    fn a_latched_face_has_an_inner_shadow_in_both_themes() {
        for dark in [false, true] {
            let mut d = Design::default();
            d.dark_mix = f32::from(dark);
            let mut key = Key::well([0., 0., 96., 32.], d, d.row(), 0.);
            key.finish = Finish::Toggle;
            key.extent = 16.;
            key.cell = [0.; 2];
            key.gap = 0.;
            let normal = raster(key, d);
            assert!(!shadows(key, d).is_empty());
            key.mix = 1.;
            assert!(shadows(key, d).is_empty());
            let down = raster(key, d);
            let [upper, center, lower] = [4, 32, 59].map(|y| down.get_pixel(96, y)[1]);
            assert!(
                upper < center && center < lower,
                "the inner lighting must reverse"
            );
            assert!(
                upper > 0 && lower < 255,
                "edge lighting clipped at {upper}..{lower}"
            );
            assert!(packed(theme(d).solid_btn_fg).to_be_bytes()[2].abs_diff(center) > 128);
            assert!(
                normal
                    .pixels()
                    .zip(down.pixels())
                    .all(|(a, b)| a[3] == b[3])
            );
            key.finish = Finish::Choice;
            assert_eq!(shadows(key, d), theme(d).control_shadow());
            assert_eq!(tokens(key, d, &theme(d)), theme(d).solid_surface);
        }
    }

    /// Changing the corner curve preserves the surface colors.
    #[test]
    fn custom_contours_keep_the_same_palette() {
        let mut d = Design::default();
        let mut k = Key::well([0., 0., 140., 32.], d, d.row(), 0.);
        k.finish = Finish::Button;
        k.cell = [0.; 2];
        k.gap = 0.;
        let expected = tokens(k, d, &theme(d));
        let original = raster(k, d);
        d[Power] = Power.bounds().1;
        assert_eq!(original.dimensions(), raster(k, d).dimensions());
        assert_eq!(tokens(k, d, &theme(d)), expected);
        let im = raster(k, d);
        assert_eq!(im.get_pixel(0, 0)[3], 0);
        assert_eq!(im.get_pixel(im.width() / 2, im.height() / 2)[3], 255);
    }
}
