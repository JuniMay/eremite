//! The Settings window's Tools page: the tools that the server gives a
//! client's agent. Web search is the first: the tool itself, and eremite's
//! SearXNG, which the server starts when a search comes.

use super::{PathPick, SettingKind, SettingSpec};

/// The page's settings, in their groups' order: each tool's group.
pub(super) static TOOL_SETTINGS: [SettingSpec; 7] = [
    SettingSpec {
        group: "Web search",
        key: "search_ranking_model",
        label: "Rank each query's results with",
        unit: "",
        default: "SearXNG's order",
        kind: SettingKind::DecisionModel {
            none: "SearXNG's order",
        },
    },
    SettingSpec {
        group: "Web search",
        key: "search_timeout",
        label: "Each fetch, search and check may take",
        unit: "s",
        default: "30",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Web search",
        key: "search_session_idle",
        label: "Forget a session's pages after this long without a web call",
        unit: "s",
        default: "7200",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Web search",
        key: "search_dir",
        label: "Folder of the turn counters",
        unit: "",
        default: "~/.eremite/web-search",
        kind: SettingKind::Path(PathPick::Folder),
    },
    SettingSpec {
        group: "SearXNG",
        key: "searxng_dir",
        label: "Folder",
        unit: "",
        default: "~/.eremite/searxng",
        kind: SettingKind::Path(PathPick::Folder),
    },
    SettingSpec {
        group: "SearXNG",
        key: "searxng_socket",
        label: "Socket",
        unit: "",
        default: "eremite.sock",
        kind: SettingKind::Path(PathPick::Typed),
    },
    SettingSpec {
        group: "SearXNG",
        key: "searxng_idle",
        label: "Stop it after this long without a search",
        unit: "s",
        default: "600",
        kind: SettingKind::Seconds,
    },
];
