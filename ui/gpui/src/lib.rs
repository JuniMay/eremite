//! Window-independent GPUI components for Eremite.
//!
//! A view owns its [Design], [Paint] cache and interaction state. Pass layout
//! bounds and data in from that view. The library never opens a window, reads
//! server state or selects a platform backend.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Editable message bar and its anchored options.
pub mod composer;
/// Shared scale, spacing and motion settings.
pub mod design;
/// Single-line text editing and input-method support.
pub mod field;
/// Embedded symbols and the accompanying license.
pub mod icons;
/// Selection lists and vertical navigation.
pub mod list;
/// Pickers and cascading menus.
pub mod menu;
/// Dials, progress and monochrome charts.
pub mod meter;
/// Fixed sizing relationships for the shared controls.
mod metrics;
/// Gesture feedback and time-based animation.
pub mod motion;
/// Scroll state and submenu intent.
pub mod navigation;
/// Colors for the light and dark appearances.
pub mod palette;
/// Validated visual settings.
mod properties;
/// Continuous contours and a per-view paint cache.
pub mod surface;
/// Drag, commit and cancel behavior for tracks.
pub mod track;
/// Directional panels, selection and expandable rows.
pub mod transition;
/// Independent scrolling regions and horizontal split handles.
pub mod viewport;
/// Reusable labels, icons and control faces.
pub mod widgets;

pub use design::{Design, Param, Shape, Style};
use gpui::{
    Context, FontWeight, KeyDownEvent, RenderImage, Role, Window, div, img, prelude::*, px, rgb,
};
use image::{Frame, RgbaImage};
pub use palette::Theme;
pub use properties::ConfigError;
use std::{sync::Arc, time::Instant};
pub use surface::{Finish, Paint};
pub use transition::{Axis, Disclosure, Transitions};
pub use widgets::{Button, ButtonVariant, Rect};

/// GPUI's public sprite interface consumes BGRA data on all backends.
fn sprite(mut pixels: RgbaImage) -> Arc<RenderImage> {
    for p in pixels.pixels_mut() {
        p.0.swap(0, 2);
    }
    Arc::new(RenderImage::new([Frame::new(pixels)]))
}
/// Place a control in the parent coordinate system, in logical points.
pub fn place(x: f32, y: f32, w: f32, h: f32) -> gpui::Div {
    div().absolute().left(px(x)).top(px(y)).w(px(w)).h(px(h))
}
