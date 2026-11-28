//! The Settings window's Tools page: the tools that the server gives a
//! client's agent. Web search is the first: the tool itself, and eremite's
//! SearXNG, which the server starts when a search comes.

use super::{IconShape, SettingKind, SettingSpec};

/// The page's icon: a magnifier, for its web search.
pub(super) static TOOLS_ICON: [IconShape; 2] = [
    IconShape::Ring(8.5, 8.5, 5.0),
    IconShape::Line(&[(12.2, 12.2), (16.5, 16.5)]),
];

/// The page's settings, in their groups' order: each tool's group.
pub(super) static TOOL_SETTINGS: [SettingSpec; 7] = [
    SettingSpec {
        group: "Web search",
        key: "search_ranking_model",
        label: "Rank each query's results with",
        unit: "",
        kind: SettingKind::DecisionModel {
            none: "SearXNG's order",
        },
    },
    SettingSpec {
        group: "Web search",
        key: "search_timeout",
        label: "Each fetch, search and check may take",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Web search",
        key: "search_session_idle",
        label: "Forget a session's pages after this long without a web call",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Web search",
        key: "search_dir",
        label: "Folder of the turn counters",
        unit: "",
        kind: SettingKind::Path,
    },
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
];
