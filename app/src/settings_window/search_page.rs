//! The Settings window's Search page: eremite's SearXNG, which the server
//! starts when a search comes, and the web tool that searches with it.

use super::{IconShape, SettingKind, SettingSpec};

/// The page's icon: a magnifier.
pub(super) static SEARCH_ICON: [IconShape; 2] = [
    IconShape::Ring(8.5, 8.5, 5.0),
    IconShape::Line(&[(12.2, 12.2), (16.5, 16.5)]),
];

/// The page's settings, in their groups' order.
pub(super) static SEARCH_SETTINGS: [SettingSpec; 7] = [
    SettingSpec {
        group: "SearXNG",
        key: "searxng_dir",
        label: "Folder",
        unit: "",
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "SearXNG",
        key: "searxng_socket",
        label: "Socket",
        unit: "",
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "SearXNG",
        key: "searxng_idle",
        label: "Stop it after this long without a search",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Web tool",
        key: "search_ranking_model",
        label: "Rank each query's results with",
        unit: "",
        kind: SettingKind::DecisionModel {
            none: "SearXNG's order",
        },
    },
    SettingSpec {
        group: "Web tool",
        key: "search_timeout",
        label: "Each fetch, search and check may take",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Web tool",
        key: "search_session_idle",
        label: "Forget a session's pages after this long without a web call",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Web tool",
        key: "search_dir",
        label: "Folder of the turn counters",
        unit: "",
        kind: SettingKind::Path,
    },
];
