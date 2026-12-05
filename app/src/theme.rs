//! The app's look: its colors and its sizes. Colors are 0xRRGGBB, or
//! 0xRRGGBBAA where a color lets the ground show through. The accent is a
//! warm brown.

use std::time::Duration;

use gpui::{Pixels, px};

/// The window's ground.
pub const GROUND: u32 = 0xFFFFFF;
/// The window's ground, clear: where a fade into the ground ends.
pub const CLEAR_GROUND: u32 = 0xFFFFFF00;
/// The ground of tiles, lists and inactive chips: a step darker than the
/// window's, so that they stand apart from it.
pub const PANEL: u32 = 0xF5F5F7;
/// Text.
pub const INK: u32 = 0x1D1D1F;
/// Quieter text, such as figures beside a label.
pub const INK_SECONDARY: u32 = 0x3A3A3C;
/// Labels and figures that matter least: 4.9 to 1 against the window's
/// ground, above the 4.5 to 1 that small text needs.
pub const INK_TERTIARY: u32 = 0x6E6E73;
/// Lines between parts: black at 12%.
pub const HAIRLINE: u32 = 0x0000001F;
/// The warm brown of what is chosen or on: the tab, a switch, a chip. It
/// stands 7.4 to 1 against the window's ground, as the app's icon draws it.
pub const ACCENT: u32 = 0x7A4A26;
/// The ground of a chosen item: the accent at 12%.
pub const ACCENT_TINT: u32 = 0x7A4A261F;
/// The outline of a chosen chip or label: the accent at 45%.
pub const ACCENT_OUTLINE: u32 = 0x7A4A2673;
/// The red of actions that stop or delete.
pub const DANGER: u32 = 0xC2362F;
/// The dot of a server that starts or stops: amber, as a light that waits.
pub const STARTING: u32 = 0xF2A93B;
/// The outline of a button that stops or deletes: the red at 50%.
pub const DANGER_OUTLINE: u32 = 0xC2362F80;

/// The colors of the models, in the order of the settings file. A model past
/// the last color takes the colors again from the first.
pub const MODEL_COLORS: [u32; 5] = [0x2F6FED, 0xE8833A, 0x1E9E8F, 0xA57EF2, 0xD9488F];

/// Returns the color of the model at `index` in the models file.
pub fn model_color(index: usize) -> u32 {
    MODEL_COLORS[index % MODEL_COLORS.len()]
}

/// Returns `color` mixed with white: `share` of the color, the rest white.
pub fn tint(color: u32, share: f32) -> u32 {
    mix_colors(color, WHITE, share)
}

/// Returns `color` mixed with black: `share` of the color, the rest black.
pub fn shade(color: u32, share: f32) -> u32 {
    mix_colors(color, BLACK, share)
}

/// White, which tints mix in.
const WHITE: u32 = 0xFFFFFF;
/// Black, which shades mix in.
const BLACK: u32 = 0x000000;

/// Returns `share` of `color` and the rest of `other`, channel by channel.
pub fn mix_colors(color: u32, other: u32, share: f32) -> u32 {
    /// The bits of one channel.
    const CHANNEL_BITS: u32 = 8;
    /// The channels of a color: red, green and blue.
    const CHANNELS: u32 = 3;
    let most = (1 << CHANNEL_BITS) - 1;
    (0..CHANNELS).fold(0, |mixed, channel| {
        let shift = channel * CHANNEL_BITS;
        let (a, b) = ((color >> shift) & most, (other >> shift) & most);
        let value = (a as f32 * share + b as f32 * (1.0 - share)).round() as u32;
        mixed | (value.min(most) << shift)
    })
}

/// Returns the text color that reads best on `ground`: white or the text's
/// near-black, whichever has more contrast with it.
pub fn choose_ink(ground: u32) -> u32 {
    if measure_contrast(GROUND, ground) >= measure_contrast(INK, ground) {
        GROUND
    } else {
        INK
    }
}

/// Returns the contrast of the colors `a` and `b`, from 1 to 21, as WCAG 2
/// counts it.
fn measure_contrast(a: u32, b: u32) -> f32 {
    /// The light that a screen reflects, which WCAG 2 adds to both colors.
    const FLARE: f32 = 0.05;
    let (one, other) = (measure_luminance(a), measure_luminance(b));
    (one.max(other) + FLARE) / (one.min(other) + FLARE)
}

/// Returns the relative luminance of `color`, from 0 to 1, as WCAG 2 counts
/// it: each channel through the sRGB curve, weighed by how bright it looks.
fn measure_luminance(color: u32) -> f32 {
    /// The bits of one channel.
    const CHANNEL_BITS: u32 = 8;
    /// The largest value of a channel.
    const CHANNEL_MOST: u32 = (1 << CHANNEL_BITS) - 1;
    /// The value under which the sRGB curve is a line.
    const LINEAR_UNDER: f32 = 0.04045;
    /// The slope of the sRGB curve's line.
    const LINEAR_SLOPE: f32 = 12.92;
    /// The offset of the sRGB curve's power part.
    const OFFSET: f32 = 0.055;
    /// The scale of the sRGB curve's power part.
    const SCALE: f32 = 1.055;
    /// The power of the sRGB curve's power part.
    const POWER: f32 = 2.4;
    /// How bright red, green and blue look, as WCAG 2 weighs them.
    const WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];
    let linear = |channel: u32| {
        let value = ((color >> channel) & CHANNEL_MOST) as f32 / CHANNEL_MOST as f32;
        if value <= LINEAR_UNDER {
            value / LINEAR_SLOPE
        } else {
            ((value + OFFSET) / SCALE).powf(POWER)
        }
    };
    let (red, green, blue) = (linear(2 * CHANNEL_BITS), linear(CHANNEL_BITS), linear(0));
    WEIGHTS[0] * red + WEIGHTS[1] * green + WEIGHTS[2] * blue
}

/// The bars of a prefill, and the models' weights in the memory's bar.
pub const PREFILL: u32 = 0x8CC2FF;
/// The text of a prefill: 6 to 1 against the prefill's tint.
pub const PREFILL_INK: u32 = 0x1F5FA8;
/// The ground of a prefill's status: the prefill's color at 30%.
pub const PREFILL_TINT: u32 = 0x8CC2FF4D;
/// The text of a waiting request: an amber dark enough for small text.
pub const WAITING_INK: u32 = 0x8A5300;
/// The ground of a waiting request's status: amber at 18%.
pub const WAITING_TINT: u32 = 0xF2A93B2E;
/// The text of an image or a video that generates.
pub const GENERATING_INK: u32 = 0x137A6F;
/// The ground of a generating request's status: its green at 14%.
pub const GENERATING_TINT: u32 = 0x1E9E8F24;
/// The text of a decoding request: the accent.
pub const DECODING_INK: u32 = ACCENT;
/// The ground of a decoding request's status: the accent's tint.
pub const DECODING_TINT: u32 = ACCENT_TINT;
/// The reads from the SSD, in the charts: the color of an expert read from
/// the SSD in the terminal UI.
pub const SSD: u32 = 0xEE5A52;
/// The colors of where an expert was when a token chose it, in the engine's
/// order: in memory, read ahead, late, substituted, and from the SSD, as the
/// design's map of experts draws them.
pub const EXPERT_SOURCES: [u32; 5] = [0x2F6FED, PREFILL, STARTING, 0xA57EF2, SSD];
/// The gray of the experts that the tokens before the latest chose.
pub const EARLIER_EXPERT: u32 = 0xC7C7CC;
/// A scroll bar's thumb: black at 25%, as light as macOS's own on white.
pub const SCROLL_THUMB: u32 = 0x00000040;
/// A scroll bar's thumb while the pointer is on the bar or drags it: black at
/// 45%.
pub const SCROLL_THUMB_HELD: u32 = 0x00000073;
/// The ground of a row of the map of experts: black at 3.5%.
pub const MAP_ROW: u32 = 0x00000009;
/// A line of the map of experts' grid: black at 8%.
pub const MAP_GRID: u32 = 0x00000014;
/// The share of a control's look that shows while it does nothing.
pub const DISABLED_OPACITY: f32 = 0.3;
/// The track behind a bar or a column: black at 5%.
pub const TRACK: u32 = 0x0000000D;
/// The ground of a control that holds a value to change, such as a field: a
/// light gray well, black at 7%, with no border.
pub const WELL: u32 = 0x00000012;
/// The ground of a well while the pointer is on it: black at 10%.
pub const WELL_HOVER: u32 = 0x0000001A;

/// The time that a tooltip takes to fade out once the pointer moves: short,
/// so that the next one can show soon.
pub const TOOLTIP_FADE: Duration = Duration::from_millis(150);
/// The fallback time that the pointer rests before a tooltip shows when macOS
/// sets no initial tooltip delay of its own.
pub const TOOLTIP_DELAY: Duration = Duration::from_millis(700);
/// The time that a view, a session's text, a tooltip or a chosen item's look
/// takes to fade in: short, so that a change shows at once, without a jump.
pub const FADE_IN: Duration = Duration::from_millis(150);

/// The height of the window's header, which holds the window's buttons, the
/// name and the tabs.
pub const HEADER_HEIGHT: Pixels = px(44.0);
/// The height of the window's footer, which holds the address and the
/// buttons that act on the server: a button's 28 points, and 12 above and
/// below it, which keep it clear of the window's round corners.
pub const FOOTER_HEIGHT: Pixels = px(52.0);
/// Where the system draws the window's close, minimize and zoom buttons: in
/// the header, centered on its height.
pub const TRAFFIC_LIGHT_LEFT: Pixels = px(14.0);
/// The top of the window's buttons, so that their 12-pixel circles sit in
/// the middle of the header.
pub const TRAFFIC_LIGHT_TOP: Pixels = px(16.0);
/// The left edge of the app's name: past the three window buttons.
pub const NAME_LEFT: Pixels = px(84.0);
/// The space between the window's edge and its content.
pub const MARGIN: Pixels = px(20.0);
/// The height of a tab and of a button.
pub const CONTROL_HEIGHT: Pixels = px(26.0);
/// The height of a footer button.
pub const BUTTON_HEIGHT: Pixels = px(28.0);
/// The height of a well that holds a line of text: roomy, as tall as a
/// footer button.
pub const WELL_HEIGHT: Pixels = BUTTON_HEIGHT;
/// The room between a well's edge and its text.
pub const WELL_PAD: Pixels = px(10.0);
/// The radius of a well's corners: round, short of a pill's.
pub const WELL_RADIUS: Pixels = px(8.0);
/// The size of most text.
pub const TEXT_SIZE: Pixels = px(12.0);
/// The family of text that reads letter by letter, such as a session's text,
/// a tag or a path: a monospaced font that macOS has.
pub const CODE_FONT: &str = "Menlo";
/// The size of the footer's line and of small labels and figures.
pub const SMALL_TEXT_SIZE: Pixels = px(11.5);
/// The width of the dot before the server's state in the header.
pub const DOT_SIZE: Pixels = px(7.0);
/// The size of the app's name in the header.
pub const NAME_SIZE: Pixels = px(14.0);
/// The size of a tile's main figure.
pub const FIGURE_SIZE: Pixels = px(20.0);
/// The size of a section's label.
pub const LABEL_SIZE: Pixels = px(10.0);
/// The space between the tiles, and between the sections.
pub const GAP: Pixels = px(12.0);
/// The corner of a tile.
pub const TILE_RADIUS: Pixels = px(14.0);
/// The height of a tile's chart of the history window.
pub const SPARK_HEIGHT: Pixels = px(30.0);
/// The height of a bar of parts, such as the memory's.
pub const BAR_HEIGHT: Pixels = px(10.0);
/// The height of a row of the requests.
pub const ROW_HEIGHT: Pixels = px(30.0);
/// The width of a request's status, the same for every status, so that the
/// progress after it starts at one place.
pub const STATUS_WIDTH: Pixels = px(84.0);
/// The width of a request's progress bar.
pub const PROGRESS_WIDTH: Pixels = px(120.0);

#[cfg(test)]
mod tests {
    use super::*;

    /// Tints mix in white and shades mix in black, by their share.
    #[test]
    fn tints_and_shades_mix_by_their_share() {
        assert_eq!(tint(0x000000, 0.5), 0x808080);
        assert_eq!(shade(0xFFFFFF, 0.5), 0x808080);
        assert_eq!(tint(0x2F6FED, 1.0), 0x2F6FED);
        assert_eq!(tint(0x2F6FED, 0.0), WHITE);
        assert_eq!(shade(0x2F6FED, 0.0), BLACK);
    }

    /// White reads best on a dark or saturated ground, and the near-black
    /// text on a light one; black and white differ by the most contrast.
    #[test]
    fn the_ink_on_a_ground_is_the_one_with_more_contrast() {
        assert_eq!(choose_ink(ACCENT), GROUND);
        assert_eq!(choose_ink(0x2F6FED), GROUND);
        assert_eq!(choose_ink(0xE8833A), INK);
        assert_eq!(choose_ink(PREFILL), INK);
        assert!((measure_contrast(BLACK, WHITE) - 21.0).abs() < 0.01);
    }
}
