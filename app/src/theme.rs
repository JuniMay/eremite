//! The app's look: its colors and its sizes. Colors are 0xRRGGBB, or
//! 0xRRGGBBAA where a color lets the ground show through. The accent is a
//! deep blue.

use gpui::{Pixels, px};

/// The window's ground.
pub const GROUND: u32 = 0xFFFFFF;
/// The ground of tiles, lists and inactive chips: a step darker than the
/// window's, so that they stand apart from it.
pub const PANEL: u32 = 0xF5F5F7;
/// Text.
pub const INK: u32 = 0x1D1D1F;
/// Labels and figures that matter least: 4.9 to 1 against the window's
/// ground, above the 4.5 to 1 that small text needs.
pub const INK_TERTIARY: u32 = 0x6E6E73;
/// Lines between parts: black at 12%.
pub const HAIRLINE: u32 = 0x0000001F;
/// The deep blue of what is chosen or on: the tab, a switch, a chip.
pub const ACCENT: u32 = 0x1C3F94;
/// The ground of a chosen item: the accent at 12%.
pub const ACCENT_TINT: u32 = 0x1C3F941F;
/// The red of actions that stop or delete.
pub const DANGER: u32 = 0xC2362F;
/// The outline of a button that stops or deletes: the red at 50%.
pub const DANGER_OUTLINE: u32 = 0xC2362F80;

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
/// The size of most text.
pub const TEXT_SIZE: Pixels = px(12.0);
/// The size of the footer's line and of small labels and figures.
pub const SMALL_TEXT_SIZE: Pixels = px(11.5);
/// The width of the dot before the server's state in the header.
pub const DOT_SIZE: Pixels = px(7.0);
/// The size of the app's name in the header.
pub const NAME_SIZE: Pixels = px(14.0);
