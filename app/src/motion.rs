//! How things change on screen: what appears fades in, and an item that
//! becomes chosen fades from its plain look to its chosen one, rather than
//! jump. A chosen item keeps its size: only its colors change.

use gpui::{
    Animation, AnimationExt, AnyElement, ElementId, IntoElement, Styled, ease_out_quint, rgb,
};

use crate::theme;

/// The colors of an item that can be chosen, each 0xRRGGBB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChoiceLook {
    /// Its ground.
    pub ground: u32,
    /// Its outline.
    pub outline: u32,
    /// Its text.
    pub ink: u32,
}

/// Returns `color`, a 0xRRGGBBAA color, laid over the opaque `ground`, as the
/// opaque 0xRRGGBB that shows.
pub fn lay_over(color: u32, ground: u32) -> u32 {
    /// The largest value of a color's alpha.
    const OPAQUE: f32 = 255.0;
    /// The bits of a color's alpha, under its red, green and blue.
    const ALPHA_BITS: u32 = 8;
    let alpha = (color & 0xFF) as f32 / OPAQUE;
    theme::mix_colors(color >> ALPHA_BITS, ground, alpha)
}

/// Returns `element` fading in over FADE_IN, from clear to its full look. The
/// fade runs when an element with `id` first shows.
pub fn fade_in<E: IntoElement + Styled + 'static>(
    element: E,
    id: impl Into<ElementId>,
) -> AnyElement {
    element
        .with_animation(
            id,
            Animation::new(theme::FADE_IN).with_easing(ease_out_quint()),
            |element, shown| element.opacity(shown),
        )
        .into_any_element()
}

/// Returns `item` in `plain` colors, or, when `chosen`, fading from `plain`
/// to `picked` over FADE_IN. The fade runs when `item` becomes chosen: when an
/// item with `id` first shows chosen. Its size stays the same either way.
pub fn show_choice<E: IntoElement + Styled + 'static>(
    item: E,
    id: impl Into<ElementId>,
    chosen: bool,
    (plain, picked): (ChoiceLook, ChoiceLook),
) -> AnyElement {
    let paint = move |item: E, share: f32| {
        item.bg(rgb(theme::mix_colors(picked.ground, plain.ground, share)))
            .border_color(rgb(theme::mix_colors(picked.outline, plain.outline, share)))
            .text_color(rgb(theme::mix_colors(picked.ink, plain.ink, share)))
    };
    if !chosen {
        return paint(item, 0.0).into_any_element();
    }
    item.with_animation(
        id,
        Animation::new(theme::FADE_IN).with_easing(ease_out_quint()),
        paint,
    )
    .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A color at its full alpha shows as itself, a clear one as the ground,
    /// and one at half its alpha halfway between.
    #[test]
    fn a_color_laid_over_a_ground_mixes_by_its_alpha() {
        assert_eq!(lay_over(0x1C3F94FF, 0xFFFFFF), 0x1C3F94);
        assert_eq!(lay_over(0x1C3F9400, 0xFFFFFF), 0xFFFFFF);
        assert_eq!(lay_over(0x00000080, 0xFFFFFF), 0x7F7F7F);
    }
}
