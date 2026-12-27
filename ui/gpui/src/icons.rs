//! Embedded monochrome artwork. The host only supplies size, placement and color.
use gpui::{prelude::*, px, rgb};

/// Copyright and permission notice shipped with the four bundled Lucide icons.
pub const LUCIDE_LICENSE: &str = include_str!("../assets/icons/LICENSE");

/// Portable outline icons drawn on a shared 24 unit grid. All vertices and
/// pen widths scale together, including in a growing popover.
#[derive(Copy, Clone)]
pub enum Symbol {
    /// Inbox outline.
    Inbox,
    /// Star outline.
    Star,
    /// Clock outline.
    Clock,
    /// Edit outline.
    Edit,
    /// People outline.
    People,
    /// Folder outline.
    Folder,
    /// Page outline.
    Page,
    /// Download outline.
    Download,
    /// Archive outline.
    Archive,
    /// Trash outline.
    Trash,
    /// Bubble outline.
    Bubble,
    /// Plan outline.
    Plan,
    /// Pointer outline.
    Pointer,
    /// Check outline.
    Check,

    /// Model package.
    Box,
    /// Server stack.
    Server,
    /// Tool wrench.
    Wrench,
    /// Four rounded tiles.
    Grid,
    /// Memory module.
    Memory,
    /// Sidebar and page.
    Sidebar,
    /// Image preview.
    Image,
    /// Video camera.
    Video,
    /// Audio waveform.
    Waveform,
    /// Checked decision.
    Decision,
    /// Daytime appearance.
    Sun,
    /// Nighttime appearance.
    Moon,
    /// Circle with a contrasting half for appearance settings.
    Appearance,
    /// Preferences.
    Settings,
    /// Navigate back.
    Back,
    /// Open details.
    Open,
    /// Line chart.
    Chart,
    /// Search.
    Search,
    /// Dismiss a panel.
    Close,
    /// Right-pointing disclosure.
    Chevron,
}

/// Original paths share a 24-unit grid, two-unit strokes and round caps and joins.
macro_rules! outline{
    ($body:literal)=>{
        concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">"#,
            $body,"</svg>"
        ).as_bytes()
    }
}
impl Symbol {
    /// Return the source without requiring an application asset loader.
    fn data(self) -> &'static [u8] {
        use Symbol::*;
        match self {
            Folder => include_bytes!("../assets/icons/folder-open.svg"),
            Box => include_bytes!("../assets/icons/box.svg"),
            Server => include_bytes!("../assets/icons/server.svg"),
            Wrench => include_bytes!("../assets/icons/wrench.svg"),
            Inbox => outline!(
                r#"<path d="M2 13l3.7-7.3A3 3 0 0 1 8.4 4h7.2a3 3 0 0 1 2.7 1.7L22 13v4a3 3 0 0 1-3 3H5a3 3 0 0 1-3-3zM2 13h5l2.5 3h5l2.5-3h5"/>"#
            ),
            Star => outline!(
                r#"<path d="M11 3q1-1.9 2 0l2.6 5 5.3.9q2 .3.6 1.8l-4 4 .8 5.2q.4 2-1.5 1l-4.8-2.5-4.8 2.5q-1.9 1-1.5-1l.8-5.2-4-4Q1 9.2 3.1 8.9L8.4 8Z"/>"#
            ),
            Clock => outline!(r#"<circle cx="12" cy="12" r="9.5"/><path d="M12 6.5V12l4 2.5"/>"#),
            Edit => outline!(
                r#"<path d="M11 4H6a3 3 0 0 0-3 3v11a3 3 0 0 0 3 3h11a3 3 0 0 0 3-3v-5M9 15l1-4 8-8a2.2 2.2 0 0 1 3 3l-8 8z"/>"#
            ),
            People => outline!(
                r#"<circle cx="9" cy="8" r="3.8"/><path d="M2 20v-1a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v1M16 4.5a3.7 3.7 0 0 1 0 7M18 14a5 5 0 0 1 4 5v1"/>"#
            ),
            Page => outline!(
                r#"<path d="M14 2H7a3 3 0 0 0-3 3v14a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3V8L14 2zM13 2v5a2 2 0 0 0 2 2h5M8 13h8M8 17h5"/>"#
            ),
            Download => outline!(
                r#"<path d="M12 3v12m-5-5 5 5 5-5M3 15v3a3 3 0 0 0 3 3h12a3 3 0 0 0 3-3v-3"/>"#
            ),
            Archive => outline!(
                r#"<rect x="2" y="3" width="20" height="5" rx="2"/><path d="M4 8v10a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3V8M9 12h6"/>"#
            ),
            Trash => outline!(
                r#"<path d="M3 6h18M9 6V4q0-2 2-2h2q2 0 2 2v2M5 6l1 13q.2 3 3 3h6q2.8 0 3-3l1-13M10 10v8m4-8v8"/>"#
            ),
            Bubble => outline!(
                r#"<path d="M6 3h12a4 4 0 0 1 4 4v7a4 4 0 0 1-4 4H9l-5 3v-3.6A4 4 0 0 1 2 14V7a4 4 0 0 1 4-4zM7 8h10m-10 5h6"/>"#
            ),
            Plan => outline!(r#"<path d="M3 6h1m4 0h13M3 12h1m4 0h13M3 18h1m4 0h9"/>"#),
            Pointer => outline!(r#"<path d="M4 3l16 7-7 2 6 6-2 2-6-6-2 7z"/>"#),
            Check => outline!(r#"<path d="m4 12 5 5L20 6"/>"#),
            Grid => outline!(
                r#"<rect x="2" y="2" width="8" height="8" rx="2.4"/><rect x="14" y="2" width="8" height="8" rx="2.4"/><rect x="2" y="14" width="8" height="8" rx="2.4"/><rect x="14" y="14" width="8" height="8" rx="2.4"/>"#
            ),
            Memory => outline!(
                r#"<rect x="2" y="5" width="20" height="12" rx="3"/><path d="M7 9v4m5-4v4m5-4v4M6 17v3m4-3v3m4-3v3m4-3v3"/>"#
            ),
            Sidebar => outline!(
                r#"<rect x="2.5" y="3" width="19" height="18" rx="4"/><path d="M9 3v18"/>"#
            ),
            Image => outline!(
                r#"<rect x="2.5" y="2.5" width="19" height="19" rx="4"/><circle cx="8" cy="8" r="1.7"/><path d="m3 17 3.5-3.5q1.5-1.5 3 0l1.5 1.5 5-5q1.5-1.5 3 0l2.5 2.5"/>"#
            ),
            Video => outline!(
                r#"<rect x="2" y="5" width="13" height="14" rx="3"/><path d="m15 10 5-3q2-1 2 1v8q0 2-2 1l-5-3"/>"#
            ),
            Waveform => outline!(r#"<path d="M3 10v4m4.5-8v12M12 3v18m4.5-14v10M21 9v6"/>"#),
            Decision => outline!(
                r#"<path d="m10 3 2-1 2 1 7 7q2 2 0 4l-7 7q-2 2-4 0l-7-7q-2-2 0-4zM8 12l3 3 5-6"/>"#
            ),
            Sun => outline!(
                r#"<circle cx="12" cy="12" r="4.5"/><path d="M12 1.5V4m0 16v2.5M1.5 12H4m16 0h2.5M4.5 4.5l1.8 1.8m11.4 11.4 1.8 1.8m0-15-1.8 1.8M6.3 17.7l-1.8 1.8"/>"#
            ),
            Moon => outline!(r#"<path d="M20.8 14a9 9 0 1 1-10.9-11A8.2 8.2 0 0 0 21 14z"/>"#),
            Appearance => outline!(
                r#"<circle cx="12" cy="12" r="9.5"/><path d="M12 2.5a9.5 9.5 0 0 1 0 19Z" fill="currentColor"/>"#
            ),
            Settings => outline!(
                r#"<path d="M10 2h4l.7 2.2a8 8 0 0 1 2.6 1.5l2.2-.5 2 3.5-1.6 1.7a8 8 0 0 1 0 3.2l1.6 1.7-2 3.5-2.2-.5a8 8 0 0 1-2.6 1.5L14 22h-4l-.7-2.2a8 8 0 0 1-2.6-1.5l-2.2.5-2-3.5 1.6-1.7a8 8 0 0 1 0-3.2L2.5 8.7l2-3.5 2.2.5a8 8 0 0 1 2.6-1.5z"/><circle cx="12" cy="12" r="3.3"/>"#
            ),
            Back => outline!(r#"<path d="M10 5l-7 7 7 7M3 12h18"/>"#),
            Open => outline!(r#"<path d="M5 19 19 5M6 5h13v13"/>"#),
            Chart => outline!(r#"<path d="M2 14h4l4-9 5 14 3-7h4"/>"#),
            Search => outline!(r#"<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>"#),
            Close => outline!(r#"<path d="m6 6 12 12M6 18 18 6"/>"#),
            Chevron => outline!(r#"<path d="m8 5 7 7-7 7"/>"#),
        }
    }
}

/// Draw a tinted icon in the same square regardless of the current theme.
pub fn symbol(icon: Symbol, x: f32, y: f32, side: f32, ink: u32) -> gpui::Svg {
    gpui::svg()
        .data(icon.data())
        .absolute()
        .left(px(x - side / 2.))
        .top(px(y - side / 2.))
        .size(px(side))
        .text_color(rgb(ink))
}

/// All source artwork uses the same stroke geometry and carries its local attribution.
#[test]
fn outline_geometry_is_consistent() {
    use Symbol::*;
    for icon in [
        Inbox, Star, Clock, Edit, People, Folder, Page, Download, Archive, Trash, Bubble, Plan,
        Pointer, Check, Box, Server, Wrench, Grid, Memory, Sidebar, Image, Video, Waveform,
        Decision, Sun, Moon, Settings, Back, Open, Chart, Search, Close, Chevron,
    ] {
        let svg = std::str::from_utf8(icon.data()).unwrap();
        for attr in [
            r#"viewBox="0 0 24 24""#,
            r#"stroke-linecap="round""#,
            r#"stroke-linejoin="round""#,
            r#"stroke-width="2""#,
        ] {
            assert!(svg.contains(attr), "missing {attr}");
        }
    }
    assert!(LUCIDE_LICENSE.contains("Lucide Contributors"));
}
