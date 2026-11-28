//! The Settings window's Models page: the models of the settings file, and
//! the settings of the chosen one's entry. A served model's status names the
//! keys that its entry takes; while the server does not serve it, the page
//! shows the keys that every model takes and those that its entry gives.

use serde_json::{Map, Value};

use super::{
    IconShape, LEAST_CED_TOKENS, MOST_COUNT, MOST_MEMORY_GIB, MOST_PROPOSALS, MOST_SECONDS,
    MOST_TOKENS, SettingKind, SettingSpec,
};
use crate::feed::ServedModel;

/// The page's icon: a cube.
pub(super) static MODELS_ICON: [IconShape; 3] = [
    IconShape::Outline(&[
        (10.0, 2.8),
        (16.2, 6.4),
        (16.2, 13.6),
        (10.0, 17.2),
        (3.8, 13.6),
        (3.8, 6.4),
    ]),
    IconShape::Line(&[(3.8, 6.4), (10.0, 10.0), (16.2, 6.4)]),
    IconShape::Line(&[(10.0, 10.0), (10.0, 17.2)]),
];

/// The keys that every model's entry takes, besides its folder, which the
/// page shows while the server does not serve the model.
const EVERY_MODEL_KEYS: [&str; 4] = ["id", "ctx", "memory", "idle_unload"];

/// The settings of a model's entry that the page can edit, in their groups'
/// order. A model's row shows only when its entry takes the key.
pub(super) static MODEL_SETTINGS: [SettingSpec; 21] = [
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
        kind: SettingKind::Path,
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
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "Images and videos",
        key: "dit",
        label: "Diffusion transformer",
        unit: "",
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "Images and videos",
        key: "vae",
        label: "Decoder",
        unit: "",
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "Images and videos",
        key: "audio_vae",
        label: "Audio decoder",
        unit: "",
        kind: SettingKind::Path,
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
        kind: SettingKind::Path,
    },
    SettingSpec {
        group: "Adapter",
        key: "lora_strength",
        label: "Adapter strength",
        unit: "",
        kind: SettingKind::Positive,
    },
];

/// A model's entry in the settings file, as the page lists it.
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
}
