//! A single movable selection over an independent set of sidebar destinations.
use super::*;
use widgets::{Symbol, Symbol::*};

/// Rows in the local navigation sample. None access the named location.
pub(super) const ITEMS: [(&str, Symbol); 10] = [
    ("Inbox", Inbox),
    ("Starred", Star),
    ("Recents", Clock),
    ("Drafts", Edit),
    ("Shared", People),
    ("Projects", Folder),
    ("Documents", Page),
    ("Downloads", Download),
    ("Archive", Archive),
    ("Trash", Trash),
];
impl Gallery {
    /// The gallery supplies sample destinations and owns drag capture.
    pub(super) fn sidebar_view(&self, l: super::Plan, cx: &Context<Self>) -> gpui::Div {
        eremite_gpui::list::Sidebar {
            id: "destination",
            bounds: [l.c, l.controls, l.side_width, l.side_height],
            items: &ITEMS,
            track: &self.sidebar,
            paint: &self.paint,
            cues: &self.cues,
        }
        .render(
            |g| &mut g.sidebar,
            |g| &mut g.cues,
            |g, y| {
                g.cancel();
                g.sidebar.begin(y - g.offset, Instant::now());
            },
            cx,
        )
    }
}
