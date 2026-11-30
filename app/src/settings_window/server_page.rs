//! The Settings window's Server page: where the server listens, the memory of
//! its models, its saved states and its waits.

use super::{
    LEAST_RESERVE_GIB, MOST_COUNT, MOST_MEMORY_GIB, MOST_SECONDS, MOST_STATE_DISK_GIB, MOST_TOKENS,
    PathPick, SettingKind, SettingSpec,
};

/// The page's settings, in their groups' order.
pub(super) static SERVER_SETTINGS: [SettingSpec; 14] = [
    SettingSpec {
        group: "Serving",
        key: "host",
        label: "Address",
        unit: "",
        kind: SettingKind::Host,
    },
    SettingSpec {
        group: "Serving",
        key: "port",
        label: "Port",
        unit: "",
        kind: SettingKind::Port,
    },
    SettingSpec {
        group: "Serving",
        key: "api_key_file",
        label: "API key file",
        unit: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Memory",
        key: "memory",
        label: "Memory for all models",
        unit: "GiB",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_MEMORY_GIB,
            whole: false,
        },
    },
    SettingSpec {
        group: "Memory",
        key: "reserve",
        label: "Reserve for other programs",
        unit: "GiB",
        kind: SettingKind::Number {
            least: LEAST_RESERVE_GIB,
            most: MOST_MEMORY_GIB,
            whole: false,
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "state_disk",
        label: "SSD space for states",
        unit: "GiB",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_STATE_DISK_GIB,
            whole: false,
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "state_dir",
        label: "Folder",
        unit: "",
        kind: SettingKind::Path(PathPick::Folder),
    },
    SettingSpec {
        group: "Saved states",
        key: "state_disk_tokens",
        label: "Save a state from",
        unit: "tok",
        kind: SettingKind::Number {
            least: 1.0,
            most: MOST_TOKENS,
            whole: true,
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "snapshot_prefill",
        label: "Snapshot after every prefill",
        unit: "",
        kind: SettingKind::Choice {
            values: &["true", "false"],
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "snapshot_interval",
        label: "Snapshot interval, or off",
        unit: "tok",
        kind: SettingKind::CountOrOff {
            least: 1.0,
            most: MOST_TOKENS,
        },
    },
    SettingSpec {
        group: "Saved states",
        key: "idle_unload",
        label: "Unload an idle model after",
        unit: "s",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_SECONDS,
            whole: false,
        },
    },
    SettingSpec {
        group: "Waits",
        key: "gpu_timeout",
        label: "Longest wait for the GPU",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Waits",
        key: "http_timeout",
        label: "Longest step of a request",
        unit: "s",
        kind: SettingKind::Seconds,
    },
    SettingSpec {
        group: "Waits",
        key: "max_waiting_requests",
        label: "Most requests waiting for a model",
        unit: "",
        kind: SettingKind::Number {
            least: 1.0,
            most: MOST_COUNT,
            whole: true,
        },
    },
];
