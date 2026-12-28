//! The Settings window's Models page: the models of the settings file, and
//! the settings of the chosen one's entry. A served model's status names the
//! keys that its entry takes; while the server does not serve it, the page
//! shows the keys that every model takes and those that its entry gives.

use serde_json::{Map, Value};

use super::{
    LEAST_CED_TOKENS, MOST_COUNT, MOST_MEMORY_GIB, MOST_PROPOSALS, MOST_SECONDS, MOST_TOKENS,
    PathPick, SettingKind, SettingSpec, write_setting_text,
};
use crate::connection::expand_home;
use crate::feed::{Kind, ServedModel};

/// The keys that every model's entry takes, besides its folder, which the
/// page shows while the server does not serve the model.
const EVERY_MODEL_KEYS: [&str; 4] = ["id", "ctx", "memory", "idle_unload"];

/// The settings of a model's entry that the page can edit, in their groups'
/// order. A model's row shows only when its entry takes the key.
pub static MODEL_SETTINGS: [SettingSpec; 24] = [
    SettingSpec {
        group: "Model",
        key: "id",
        label: "Name in requests",
        unit: "",
        default: "",
        kind: SettingKind::Text,
    },
    SettingSpec {
        group: "Model",
        key: "experts",
        label: "Experts file",
        unit: "",
        default: "Checkpoint",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Model",
        key: "state_tag",
        label: "Cache tag",
        unit: "",
        default: "Automatic",
        kind: SettingKind::Text,
    },
    SettingSpec {
        group: "Memory",
        key: "memory",
        label: "Its own memory, 0 for none",
        unit: "GiB",
        default: "0",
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
        default: "256",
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
        default: "off",
        kind: SettingKind::Switch { default_on: false },
    },
    SettingSpec {
        group: "Memory",
        key: "snapshot_interval",
        label: "Snapshot interval, or off",
        unit: "tok",
        default: "8192",
        kind: SettingKind::CountOrOff {
            least: 1.0,
            most: MOST_TOKENS,
        },
    },
    SettingSpec {
        group: "Memory",
        key: "idle_unload",
        label: "Unload after this long idle, 0 for never",
        unit: "s",
        default: "600",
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
        default: "1048576",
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
        default: "0",
        kind: SettingKind::DraftLimit,
    },
    SettingSpec {
        group: "Context and decoding",
        key: "lookup",
        label: "Context-copy proposals per pass, or off",
        unit: "",
        default: "15",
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
        default: "off",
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
        default: "off",
        kind: SettingKind::Switch { default_on: false },
    },
    SettingSpec {
        group: "Images and videos",
        key: "text_encoder",
        label: "Text and vision encoder",
        unit: "",
        default: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "dit",
        label: "Diffusion transformer",
        unit: "",
        default: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "vae",
        label: "Decoder",
        unit: "",
        default: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "audio_vae",
        label: "Audio decoder",
        unit: "",
        default: "",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Images and videos",
        key: "default_size",
        label: "Size of an image whose size is auto",
        unit: "",
        default: "2048x2048",
        kind: SettingKind::Size,
    },
    SettingSpec {
        group: "Images and videos",
        key: "steps",
        label: "Denoising steps",
        unit: "",
        default: "20",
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
        default: "12",
        kind: SettingKind::Positive,
    },
    SettingSpec {
        group: "Images and videos",
        key: "shift_audio",
        label: "Audio shift",
        unit: "",
        default: "3",
        kind: SettingKind::Positive,
    },
    SettingSpec {
        group: "Images and videos",
        key: "variant",
        label: "Task",
        unit: "",
        default: "fl2va",
        kind: SettingKind::Choice {
            values: &["\"fl2va\"", "\"ref2va\""],
        },
    },
    SettingSpec {
        group: "Adapter",
        key: "lora",
        label: "Adapter file",
        unit: "",
        default: "None",
        kind: SettingKind::Path(PathPick::File),
    },
    SettingSpec {
        group: "Adapter",
        key: "lora_strength",
        label: "Adapter strength",
        unit: "",
        default: "1",
        kind: SettingKind::Positive,
    },
];

/// A model's entry in the models file, as the page lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelEntry {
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
pub fn list_model_entries(settings: &Map<String, Value>) -> Vec<ModelEntry> {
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
pub fn find_served_model<'a>(served: &'a [ServedModel], folder: &str) -> Option<&'a ServedModel> {
    served.iter().find(|model| model.folder == folder)
}

/// Returns the keys whose rows show for a model's entry, `entry`: the keys
/// that `served`, the model's status, says that it takes; while it is not
/// served, the keys that every model takes and those that `entry` gives.
pub fn list_shown_keys(entry: &Map<String, Value>, served: Option<&ServedModel>) -> Vec<String> {
    match served {
        Some(served) => served.settings.clone(),
        None => EVERY_MODEL_KEYS
            .iter()
            .map(|key| key.to_string())
            .chain(entry.keys().cloned())
            .collect(),
    }
}

/// Reads `max_position_embeddings` from a checkpoint's `config.json`, checking
/// `text_config` first and then the top level.
fn read_checkpoint_context(folder: &str) -> Option<u64> {
    let text = std::fs::read_to_string(expand_home(folder).join("config.json")).ok()?;
    let config: Value = serde_json::from_str(&text).ok()?;
    config
        .get("text_config")
        .and_then(|text_config| text_config.get("max_position_embeddings"))
        .or_else(|| config.get("max_position_embeddings"))
        .and_then(Value::as_u64)
        .filter(|&tokens| tokens > 0)
}

/// Parent directories can contain unrelated family names.
fn checkpoint_name(folder: &str) -> String {
    folder
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

/// Infers a model's default request `id` from its served status, entry keys,
/// or checkpoint folder name, matching the server's family defaults.
fn infer_default_model_id(
    folder: &str,
    entry: &Map<String, Value>,
    served: Option<&ServedModel>,
) -> String {
    if let Some(served) = served
        && !entry.contains_key("id")
        && !served.id.is_empty()
    {
        return served.id.clone();
    }
    let lower = checkpoint_name(folder);
    if entry.contains_key("audio_vae") || served.is_some_and(|s| s.kind == Kind::Video) {
        return "minimax-h3-video".to_string();
    }
    if entry.contains_key("dit") || served.is_some_and(|s| s.kind == Kind::Image) {
        return "minimax-h3-image".to_string();
    }
    if served.is_some_and(|s| s.kind == Kind::Transcription) || lower.contains("nemotron") {
        return "nemotron-3.5-transcribe".to_string();
    }
    if lower.contains("deepseek") {
        return "deepseek-v4.1-flash".to_string();
    }
    if lower.contains("qwen4") {
        return "qwen4-35b-a3b".to_string();
    }
    lower
}

/// Returns the effective default boolean for a model switch setting (`key`),
/// inheriting from `root` (`server.json`) when applicable.
pub fn resolve_model_switch_default(key: &str, root: &Map<String, Value>) -> bool {
    match key {
        "snapshot_prefill" => root
            .get("snapshot_prefill")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        _ => false,
    }
}

/// Returns the effective default display text for one model setting (`spec`),
/// incorporating server-wide settings from `root`, served model metadata from
/// `served`, and model family defaults.
pub fn resolve_model_default(
    spec: &SettingSpec,
    folder: &str,
    entry: &Map<String, Value>,
    root: &Map<String, Value>,
    served: Option<&ServedModel>,
) -> String {
    match spec.key {
        "id" => infer_default_model_id(folder, entry, served),
        "snapshot_prefill" => {
            if resolve_model_switch_default(spec.key, root) {
                "on".to_string()
            } else {
                "off".to_string()
            }
        }
        "snapshot_interval" => root
            .get("snapshot_interval")
            .map(write_setting_text)
            .unwrap_or_else(|| spec.default.to_string()),
        "idle_unload" => root
            .get("idle_unload")
            .map(write_setting_text)
            .unwrap_or_else(|| spec.default.to_string()),
        "lookup" => {
            let is_audio = served.is_some_and(|s| s.kind == Kind::Transcription)
                || checkpoint_name(folder).contains("nemotron");
            if is_audio {
                "off".to_string()
            } else {
                spec.default.to_string()
            }
        }
        "ctx" => {
            if let Some(served) = served
                && !entry.contains_key("ctx")
                && served.context_length > 0
            {
                return served.context_length.to_string();
            }
            let lower = checkpoint_name(folder);
            let is_media = served.is_some_and(|s| matches!(s.kind, Kind::Image | Kind::Video))
                || entry.contains_key("dit");
            if is_media {
                return "4096".to_string();
            }
            let is_audio =
                served.is_some_and(|s| s.kind == Kind::Transcription) || lower.contains("nemotron");
            if is_audio {
                return "65536".to_string();
            }
            let is_decision = served.is_some_and(|s| s.kind == Kind::Decision)
                || (!lower.contains("deepseek")
                    && !lower.contains("qwen4")
                    && lower.contains("d1"));
            if is_decision {
                return read_checkpoint_context(folder)
                    .map(|tokens| tokens.to_string())
                    .unwrap_or_else(|| "checkpoint".to_string());
            }
            spec.default.to_string()
        }
        _ => spec.default.to_string(),
    }
}

/// Maximum draft-head proposals per pass for DeepSeek V4.1 checkpoints.
const MAX_DEEPSEEK_DRAFTS: usize = 5;
/// Maximum draft-head proposals per pass for Nemotron-3.5-Transcribe checkpoints.
const MAX_NEMOTRON_DRAFTS: usize = 8;
/// Maximum draft-head proposals per pass for Qwen4-35B-A3B checkpoints.
const MAX_QWEN4_DRAFTS: usize = 8;

/// Returns the maximum draft-head proposals per pass for the model at `folder`,
/// preferring live server metadata and falling back to family naming when the
/// server is not serving it.
pub fn resolve_model_max_drafts(folder: &str, served: Option<&ServedModel>) -> usize {
    if let Some(limit) = served.map(|model| model.max_drafts).filter(|&n| n > 0) {
        return limit;
    }
    let lower = checkpoint_name(folder);
    if served.is_some_and(|model| model.kind == Kind::Transcription) || lower.contains("nemotron") {
        return MAX_NEMOTRON_DRAFTS;
    }
    if lower.contains("qwen4") {
        return MAX_QWEN4_DRAFTS;
    }
    if lower.contains("deepseek") {
        return MAX_DEEPSEEK_DRAFTS;
    }
    MOST_PROPOSALS as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_entry_shows_the_keys_that_its_model_takes() {
        let settings = json!({"models": [
            {"model": "/m/first/", "experts": "/m/experts.gguf", "ced": 256},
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
        assert!(shown.contains(&"ced".to_string()));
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

    /// A vendor directory is independent of the selected model's family.
    /// Reset restores naming from the weights, independent of the serving ID.
    #[test]
    fn cache_tag_reset_describes_automatic_naming() {
        let tag = MODEL_SETTINGS
            .iter()
            .find(|s| s.key == "state_tag")
            .unwrap();
        assert_eq!(tag.default, "Automatic");
        assert_eq!(
            super::super::format_reset_tip(tag.default, tag.unit).as_ref(),
            "Reset to default (Automatic)"
        );
    }

    #[test]
    fn parent_folders_do_not_determine_the_model_id() {
        let spec = MODEL_SETTINGS.iter().find(|spec| spec.key == "id").unwrap();
        assert_eq!(
            resolve_model_default(
                spec,
                "vendor/deepseek/d1-2B",
                &Map::new(),
                &Map::new(),
                None
            ),
            "d1-2b"
        );
    }

    #[test]
    fn model_defaults_inherit_server_settings_and_family_limits() {
        let find = |key: &str| {
            MODEL_SETTINGS
                .iter()
                .find(|spec| spec.key == key)
                .expect("model setting spec")
        };
        let root = json!({
            "snapshot_prefill": true,
            "snapshot_interval": 2048,
            "idle_unload": 300
        });
        let root = root.as_object().unwrap();
        let empty = Map::new();
        assert!(resolve_model_switch_default("snapshot_prefill", root));
        assert!(!resolve_model_switch_default("fp8_kv", root));
        assert_eq!(
            resolve_model_default(find("snapshot_prefill"), "/m/deepseek", &empty, root, None),
            "on"
        );
        assert_eq!(
            resolve_model_default(find("snapshot_interval"), "/m/deepseek", &empty, root, None),
            "2048"
        );
        assert_eq!(
            resolve_model_default(find("idle_unload"), "/m/deepseek", &empty, root, None),
            "300"
        );
        // Family-specific context and lookup defaults.
        let image_entry = json!({"dit": "/m/image/dit.safetensors"});
        assert_eq!(
            resolve_model_default(
                find("ctx"),
                "/m/minimax-h3-image",
                image_entry.as_object().unwrap(),
                &empty,
                None
            ),
            "4096"
        );
        assert_eq!(
            resolve_model_default(find("ctx"), "/m/nemotron", &empty, &empty, None),
            "65536"
        );
        assert_eq!(
            resolve_model_default(find("lookup"), "/m/nemotron", &empty, &empty, None),
            "off"
        );
        assert_eq!(
            resolve_model_default(find("lookup"), "/m/deepseek", &empty, &empty, None),
            "15"
        );
        // Decision model reads text_config.max_position_embeddings from checkpoint config.json.
        let folder =
            std::env::temp_dir().join(format!("eremite-d1-ctx-test-{}", std::process::id()));
        let d1_dir = folder.join("d1-2b");
        std::fs::create_dir_all(&d1_dir).unwrap();
        std::fs::write(
            d1_dir.join("config.json"),
            r#"{"text_config": {"max_position_embeddings": 128000}}"#,
        )
        .unwrap();
        let d1_ctx =
            resolve_model_default(find("ctx"), d1_dir.to_str().unwrap(), &empty, &empty, None);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(d1_ctx, "128000");
    }

    /// Draft ceilings come from live server metadata first, else the model's
    /// family folder name, and fall back to the verify-pass ceiling.
    #[test]
    fn model_max_drafts_prefers_server_then_family_name() {
        let served = ServedModel {
            max_drafts: 6,
            ..ServedModel::default()
        };
        assert_eq!(resolve_model_max_drafts("/m/deepseek", Some(&served)), 6);
        assert_eq!(
            resolve_model_max_drafts("/m/DeepSeek-V4.1-Flash", None),
            MAX_DEEPSEEK_DRAFTS
        );
        assert_eq!(
            resolve_model_max_drafts("/m/Qwen4-35B-A3B-FP8", None),
            MAX_QWEN4_DRAFTS
        );
        assert_eq!(
            infer_default_model_id("/m/Qwen4-35B-A3B-FP8", &Map::new(), None),
            "qwen4-35b-a3b"
        );
        assert_eq!(
            resolve_model_max_drafts("/m/Nemotron-3.5-Transcribe", None),
            MAX_NEMOTRON_DRAFTS
        );
        let audio = ServedModel {
            kind: Kind::Transcription,
            ..ServedModel::default()
        };
        assert_eq!(
            resolve_model_max_drafts("/m/custom-asr", Some(&audio)),
            MAX_NEMOTRON_DRAFTS
        );
        assert_eq!(
            resolve_model_max_drafts("/m/unknown-model", None),
            MOST_PROPOSALS as usize
        );
    }
}
