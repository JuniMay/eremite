//! The AppKit calls that GPUI lacks: images that macOS reads from SVG, the
//! window's hiding, and the Dock's icon.

use gpui::{App, Window};
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{AnyThread, MainThreadMarker, msg_send};
use objc2_app_kit::{NSApplication, NSImage};
use objc2_foundation::NSData;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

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
}
