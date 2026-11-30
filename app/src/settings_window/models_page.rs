//! The Settings window's Models page: the models of the settings file, and
//! the settings of the chosen one's entry. A served model's status names the
//! keys that its entry takes; while the server does not serve it, the page
//! shows the keys that every model takes and those that its entry gives.

use serde_json::{Map, Value};

use super::{
    LEAST_CED_TOKENS, MOST_COUNT, MOST_MEMORY_GIB, MOST_PROPOSALS, MOST_SECONDS, MOST_TOKENS,
    PathPick, SettingKind, SettingSpec,
};
use crate::feed::ServedModel;

/// The keys that every model's entry takes, besides its folder, which the
/// page shows while the server does not serve the model.
const EVERY_MODEL_KEYS: [&str; 4] = ["id", "ctx", "memory", "idle_unload"];

/// The settings of a model's entry that the page can edit, in their groups'
/// order. A model's row shows only when its entry takes the key.
pub(super) static MODEL_SETTINGS: [SettingSpec; 24] = [
    SettingSpec {
        group: "Model",
        key: "id",
        label: "Name in requests",
        unit: "",
        kind: SettingKind::Text,
    },
    SettingSpec {
        group: "Model",
        key: "experts",
        label: "Experts file",
        unit: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Memory",
        key: "memory",
        label: "Its own memory, 0 for none",
        unit: "GiB",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_MEMORY_GIB,
            whole: false,
        },
    },
    SettingSpec {
        group: "Memory",
        key: "max_cached_states",
        label: "States kept in memory, at most",
        unit: "",
        kind: SettingKind::Number {
            least: 1.0,
            most: MOST_COUNT,
            whole: true,
        },
    },
    SettingSpec {
        group: "Memory",
        key: "snapshot_prefill",
        label: "Snapshot after every prefill",
        unit: "",
        kind: SettingKind::Choice {
            values: &["true", "false"],
        },
    },
    SettingSpec {
        group: "Memory",
        key: "snapshot_interval",
        label: "Snapshot interval, or off",
        unit: "tok",
        kind: SettingKind::CountOrOff {
            least: 1.0,
            most: MOST_TOKENS,
        },
    },
    SettingSpec {
        group: "Memory",
        key: "state_tag",
        label: "Share saved states under this name",
        unit: "",
        kind: SettingKind::Text,
    },
    SettingSpec {
        group: "Memory",
        key: "idle_unload",
        label: "Unload after this long idle, 0 for never",
        unit: "s",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_SECONDS,
            whole: false,
        },
    },
    SettingSpec {
        group: "Context and decoding",
        key: "ctx",
        label: "Context",
        unit: "tok",
        kind: SettingKind::Number {
            least: 1.0,
            most: MOST_TOKENS,
            whole: true,
        },
    },
    SettingSpec {
        group: "Context and decoding",
        key: "draft",
        label: "Draft proposals per pass, at most",
        unit: "",
        kind: SettingKind::Number {
            least: 0.0,
            most: MOST_PROPOSALS,
            whole: true,
        },
    },
    SettingSpec {
        group: "Context and decoding",
        key: "lookup",
        label: "Context-copy proposals per pass, or off",
        unit: "",
        kind: SettingKind::CountOrOff {
            least: 1.0,
            most: MOST_PROPOSALS,
        },
    },
    SettingSpec {
        group: "Context and decoding",
        key: "ced",
        label: "Approximate prefill: tokens to replay, or off",
        unit: "tok",
        kind: SettingKind::CountOrOff {
            least: LEAST_CED_TOKENS,
            most: MOST_TOKENS,
        },
    },
    SettingSpec {
        group: "Context and decoding",
        key: "fp8_kv",
        label: "Approximate state in FP8",
        unit: "",
        kind: SettingKind::Choice {
            values: &["true", "false"],
        },
    },
    SettingSpec {
        group: "Images and videos",
        key: "text_encoder",
        label: "Text and vision encoder",
        unit: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "dit",
        label: "Diffusion transformer",
        unit: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "vae",
        label: "Decoder",
        unit: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "audio_vae",
        label: "Audio decoder",
        unit: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "default_size",
        label: "Size of an image whose size is auto",
        unit: "",
        kind: SettingKind::Size,
    },
    SettingSpec {
        group: "Images and videos",
        key: "steps",
        label: "Denoising steps",
        unit: "",
        kind: SettingKind::Number {
            least: 1.0,
            most: MOST_COUNT,
            whole: true,
        },
    },
    SettingSpec {
        group: "Images and videos",
        key: "shift_video",
        label: "Video shift",
        unit: "",
        kind: SettingKind::Positive,
    },
    SettingSpec {
        group: "Images and videos",
        key: "shift_audio",
        label: "Audio shift",
        unit: "",
        kind: SettingKind::Positive,
    },
    SettingSpec {
        group: "Images and videos",
        key: "variant",
        label: "Task",
        unit: "",
        kind: SettingKind::Choice {
            values: &["\"fl2va\"", "\"ref2va\""],
        },
    },
    SettingSpec {
        group: "Adapter",
        key: "lora",
        label: "Adapter file",
        unit: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Adapter",
        key: "lora_strength",
        label: "Adapter strength",
        unit: "",
        kind: SettingKind::Positive,
    },
];

/// A model's entry in the models file, as the page lists it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ModelEntry {
    /// The checkpoint's folder: the entry's model.
    pub folder: String,
    /// The name that requests give, if the entry gives one.
    pub id: Option<String>,
}

impl ModelEntry {
    /// Returns the entry's name: its id, else the served model's id, else
    /// the last part of its folder.
    pub fn name(&self, served: Option<&ServedModel>) -> String {
        if let Some(id) = &self.id {
            return id.clone();
        }
        if let Some(served) = served {
            return served.id.clone();
        }
        let folder = self.folder.trim_end_matches('/');
        folder.rsplit('/').next().unwrap_or(folder).to_string()
    }
}

/// Returns the entries of `settings`' models list, in its order. An entry
/// without a folder lists with an empty one.
pub(super) fn list_model_entries(settings: &Map<String, Value>) -> Vec<ModelEntry> {
    let Some(Value::Array(models)) = settings.get("models") else {
        return Vec::new();
    };
    models
        .iter()
        .map(|model| ModelEntry {
            folder: model["model"].as_str().unwrap_or_default().to_string(),
            id: model["id"].as_str().map(String::from),
        })
        .collect()
}

/// Returns the served model among `served` whose folder is `folder`.
pub(super) fn find_served_model<'a>(
    served: &'a [ServedModel],
    folder: &str,
) -> Option<&'a ServedModel> {
    served.iter().find(|model| model.folder == folder)
}

/// Returns the keys whose rows show for a model's entry, `entry`: the keys
/// that `served`, the model's status, says that it takes; while it is not
/// served, the keys that every model takes and those that `entry` gives.
pub(super) fn list_shown_keys(
    entry: &Map<String, Value>,
    served: Option<&ServedModel>,
) -> Vec<String> {
    match served {
        Some(served) => served.settings.clone(),
        None => EVERY_MODEL_KEYS
            .iter()
            .map(|key| key.to_string())
            .chain(entry.keys().cloned())
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_entry_shows_the_keys_that_its_model_takes() {
        let settings = json!({"models": [
            {"model": "/m/first/", "experts": "/m/experts.gguf"},
            {"model": "/m/second", "id": "named"}
        ]});
        let settings = settings.as_object().unwrap();
        let entries = list_model_entries(settings);
        assert_eq!(entries[1].id.as_deref(), Some("named"));
        // without a status, a name comes from the id, else the folder
        assert_eq!(entries[0].name(None), "first");
        assert_eq!(entries[1].name(None), "named");
        let served = [ServedModel {
            id: "served".into(),
            folder: "/m/first/".into(),
            settings: vec!["id".into(), "ctx".into(), "draft".into()],
            ..ServedModel::default()
        }];
        let first = find_served_model(&served, &entries[0].folder);
        assert_eq!(entries[0].name(first), "served");
        assert!(find_served_model(&served, &entries[1].folder).is_none());
        let entry = settings["models"][0].as_object().unwrap();
        assert_eq!(list_shown_keys(entry, first), ["id", "ctx", "draft"]);
        // a model that is not served shows every model's keys and its own
        let shown = list_shown_keys(entry, None);
        assert!(shown.contains(&"memory".to_string()));
        assert!(shown.contains(&"experts".to_string()));
        assert!(!shown.contains(&"draft".to_string()));
    }

    /// Each key that the server names for a DeepSeek model's entry has a row
    /// on the page, but its folder, which the heading shows.
    #[test]
    fn each_key_of_a_deepseek_entry_has_a_row() {
        let keys = [
            "id",
            "ctx",
            "memory",
            "idle_unload",
            "experts",
            "ced",
            "draft",
            "lookup",
            "max_cached_states",
            "snapshot_prefill",
            "snapshot_interval",
            "state_tag",
        ];
        for key in keys {
            let has_row = MODEL_SETTINGS.iter().any(|spec| spec.key == key);
            assert!(has_row, "{key} has no row");
        }
    }
}
