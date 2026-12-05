//! The AppKit calls that GPUI lacks: images that macOS reads from SVG, the
//! window's hiding, the Dock's icon, and the system tooltip delay.

use std::time::Duration;

use gpui::{App, Window};
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject};
use objc2::{AnyThread, MainThreadMarker, msg_send, sel};
use objc2_app_kit::{NSApplication, NSImage};
use objc2_foundation::{NSData, NSString};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

/// The milliseconds of one second, for converting macOS tooltip delays.
const MILLISECONDS_PER_SECOND: f64 = 1000.0;
/// The user-defaults key holding macOS's initial tooltip delay in milliseconds.
const TOOLTIP_DELAY_KEY: &str = "NSInitialToolTipDelay";

/// The app's icon, which the Dock shows while the app runs.
pub const APP_ICON: &[u8] = include_bytes!("../icon/eremite.svg");

/// Returns the image of the SVG `svg`, at the size that the SVG gives, or
/// None when macOS cannot read it.
pub fn read_svg_image(svg: &[u8]) -> Option<Retained<NSImage>> {
    NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(svg))
}

/// Gives the Dock the app's icon while the app runs, on the main thread that
/// `marker` stands for. The Dock keeps its own icon when macOS cannot read
/// the app's.
pub fn show_app_icon(marker: MainThreadMarker) {
    let Some(icon) = read_svg_image(APP_ICON) else {
        return;
    };
    let app = NSApplication::sharedApplication(marker);
    // SAFETY: the Dock takes any image as the app's icon.
    unsafe { app.setApplicationIconImage(Some(&icon)) };
}

/// Hides `window` without closing it, so that its views go on running. The
/// window leaves the screen once the current update has ended, since AppKit
/// may call back into the app while it hides a window.
pub fn hide_window(window: &Window, cx: &App) {
    let Ok(handle) = HasWindowHandle::window_handle(window) else {
        return;
    };
    let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
        return;
    };
    // SAFETY: on macOS, GPUI's window handle holds the window's NSView.
    let view: &AnyObject = unsafe { handle.ns_view.cast().as_ref() };
    // SAFETY: an NSView answers `window` with its NSWindow, or nil.
    let native: Option<Retained<AnyObject>> = unsafe { msg_send![view, window] };
    let Some(native) = native else {
        return;
    };
    cx.foreground_executor()
        .spawn(async move {
            // SAFETY: an NSWindow takes orderOut: with any sender, here none.
            let _: () = unsafe { msg_send![&*native, orderOut: None::<&AnyObject>] };
        })
        .detach();
}

/// Converts `milliseconds` into a tooltip delay duration, or returns None when
/// the value is negative, non-finite, overflows, or is zero without
/// `allow_zero`.
fn parse_tooltip_delay_ms(milliseconds: f64, allow_zero: bool) -> Option<Duration> {
    if !milliseconds.is_finite() || milliseconds < 0.0 || (!allow_zero && milliseconds == 0.0) {
        return None;
    }
    Duration::try_from_secs_f64(milliseconds / MILLISECONDS_PER_SECOND).ok()
}

/// Returns macOS's `NSInitialToolTipDelay` user default as a duration, or None
/// when it is unset or invalid.
pub fn read_tooltip_delay() -> Option<Duration> {
    let defaults_class = AnyClass::get(c"NSUserDefaults")?;
    // SAFETY: standardUserDefaults returns the shared NSUserDefaults instance.
    let defaults: Option<Retained<AnyObject>> =
        unsafe { msg_send![defaults_class, standardUserDefaults] };
    let defaults = defaults?;
    let key = NSString::from_str(TOOLTIP_DELAY_KEY);
    // SAFETY: objectForKey: accepts an NSString and returns an object or nil.
    let value: Option<Retained<AnyObject>> = unsafe { msg_send![&*defaults, objectForKey: &*key] };
    let value = value?;
    // SAFETY: respondsToSelector: checks whether doubleValue is safe to send.
    let has_double: bool = unsafe { msg_send![&*value, respondsToSelector: sel!(doubleValue)] };
    if !has_double {
        return None;
    }
    let is_number = AnyClass::get(c"NSNumber").is_some_and(|number_class| {
        // SAFETY: isKindOfClass: checks whether value is an NSNumber.
        unsafe { msg_send![&*value, isKindOfClass: number_class] }
    });
    // SAFETY: value responded true to respondsToSelector for doubleValue.
    let milliseconds: f64 = unsafe { msg_send![&*value, doubleValue] };
    parse_tooltip_delay_ms(milliseconds, is_number)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// macOS reads the app's icon from its SVG, at the SVG's size.
    #[test]
    fn macos_reads_the_app_icon() {
        let icon = read_svg_image(APP_ICON).expect("macOS reads the icon");
        let size = icon.size();
        assert_eq!((size.width, size.height), (1024.0, 1024.0));
    }

    /// Parsing a tooltip delay accepts valid millisecond counts and rejects
    /// negative, non-finite, overflowing, and unparsed zero values.
    #[test]
    fn tooltip_delay_parser_rejects_invalid_values() {
        assert_eq!(
            parse_tooltip_delay_ms(500.0, false),
            Some(Duration::from_millis(500))
        );
        assert_eq!(parse_tooltip_delay_ms(0.0, true), Some(Duration::ZERO));
        assert_eq!(parse_tooltip_delay_ms(0.0, false), None);
        assert_eq!(parse_tooltip_delay_ms(-10.0, true), None);
        assert_eq!(parse_tooltip_delay_ms(f64::NAN, true), None);
        assert_eq!(parse_tooltip_delay_ms(f64::INFINITY, true), None);
        assert_eq!(parse_tooltip_delay_ms(1e30, true), None);
    }

    /// Reading macOS's tooltip delay default completes cleanly.
    #[test]
    fn macos_reads_tooltip_delay() {
        let _ = read_tooltip_delay();
    }
}
