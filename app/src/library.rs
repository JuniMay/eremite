//! Catalog recipes and local checkpoint metadata. No engine or network client.
use eremite_app::catalog::{self, Catalog, CatalogModel as Recipe, Part};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

/// Only small JSON manifests are opened. Exclude weight blobs even for unusual suffixes.
const META_LIMIT: u64 = 32 * 1024 * 1024;
/// Allow a repository, a snapshot and its component folders.
const MAX_DEPTH: usize = 7;
/// Snapshot of model type, modality and draft limit from the engine registry.
type Registry = BTreeMap<String, (String, usize)>;

/// One part shared across any recipes which reference it.
#[derive(Clone, Debug)]
pub struct Bundle {
    /// Stable catalog family and part ID, absent for local-only files.
    pub download: Option<(String, String)>,
    /// Part name.
    pub name: String,
    /// File presence and any missing requirements.
    pub state: Presence,
    /// Total expected transfer size.
    pub bytes: u64,
    /// Missing file names or validation diagnostics.
    pub missing: Vec<String>,
    /// Fetch sources, shown without opening them.
    pub sources: Vec<String>,
}
/// Physical presence is independent of engine recognition and serving.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Presence {
    /// No relevant file was found.
    Absent,
    /// Missing requirements, empty files or a malformed index.
    Partial,
    /// Required files are present. Contents have not been verified.
    Present,
    /// No recipe or index proves which files are required.
    Unverified,
}
impl Presence {
    /// Short description for the inventory.
    pub fn label(self) -> &'static str {
        match self {
            Self::Absent => "Not installed",
            Self::Partial => "Incomplete",
            Self::Present => "On disk",
            Self::Unverified => "Unverified",
        }
    }
}
/// An entry from the catalog, a local checkpoint, or both.
#[derive(Clone, Debug)]
pub struct Model {
    /// Display name.
    pub name: String,
    /// Stable directory relative to the inspected root.
    pub dir: String,
    /// Recognized engine type or unknown metadata.
    pub kind: String,
    /// Family declared by the checkpoint, independent of the folder name.
    pub model_type: Option<String>,
    /// Recognition by family, never a claim of successful loading.
    pub supported: bool,
    /// Proposal limit from the engine snapshot.
    pub drafts: usize,
    /// Status of required files.
    pub state: Presence,
    /// Catalog or local components.
    pub parts: Vec<Bundle>,
    /// Size of distinct model files found in this entry.
    pub bytes: u64,
    /// Initial catalog values for the example editor.
    pub entry: Value,
}
impl Model {
    /// Family limits on settings shared by the text model editor.
    pub fn supports_setting(&self, key: &str) -> bool {
        match key {
            "fp8_kv" => self.model_type.as_deref() == Some("qwen4_moe"),
            "experts" | "ced" => self.model_type.as_deref() == Some("deepseek_v41"),
            "draft" => self.drafts != 0,
            _ => true,
        }
    }
    /// A served model requires a known family and a complete local file set.
    pub fn ready(&self) -> bool {
        self.supported && self.state == Presence::Present
    }
    /// Whether every required part has a catalog download.
    pub fn downloadable(&self) -> bool {
        self.parts.iter().all(|p| !p.sources.is_empty()) && !self.parts.is_empty()
    }
    /// A model identifier suitable for compact rows.
    pub fn short(&self) -> &str {
        self.name.strip_prefix("NVIDIA-").unwrap_or(&self.name)
    }
}
/// Lightweight inventory built without following symbolic links.
#[derive(Default)]
struct Disk {
    /// File lengths by slash-separated path relative to the root.
    sizes: BTreeMap<String, u64>,
    /// Whitelisted metadata documents.
    meta: BTreeMap<String, Value>,
    /// An incomplete scan should never claim that all files are absent.
    errors: usize,
}
impl Disk {
    /// Descend into ordinary directories, ignoring staging areas and symbolic links.
    fn scan(&mut self, root: &Path, path: &Path, depth: usize) {
        let Ok(entries) = fs::read_dir(path) else {
            self.errors += 1;
            return;
        };
        for result in entries {
            let Ok(entry) = result else {
                self.errors += 1;
                continue;
            };
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.starts_with('.') {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                self.errors += 1;
                continue;
            };
            let file = entry.path();
            if kind.is_dir() && depth < MAX_DEPTH {
                self.scan(root, &file, depth + 1);
            } else if kind.is_file() {
                let Ok(info) = entry.metadata() else {
                    self.errors += 1;
                    continue;
                };
                let key = file
                    .strip_prefix(root)
                    .expect("child")
                    .to_string_lossy()
                    .replace('\\', "/");
                self.sizes.insert(key.clone(), info.len());
                if matches!(name, "config.json" | "model_index.json")
                    || name.ends_with(".safetensors.index.json")
                {
                    let doc = (info.len() <= META_LIMIT)
                        .then(|| fs::read(&file).ok())
                        .flatten()
                        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                        .unwrap_or(Value::Null);
                    self.meta.insert(key, doc);
                }
            }
        }
    }
    /// Inspect the same metadata keys as the model registry.
    fn model_type(&self, dir: &str) -> Option<&str> {
        if let Some(doc) = self.meta.get(&format!("{dir}/config.json")) {
            doc["model_type"].as_str()
        } else {
            self.meta.get(&format!("{dir}/model_index.json"))?["_class_name"].as_str()
        }
    }
    /// An index must list a nonempty set of safe relative shard names.
    fn shards(&self, key: &str) -> Option<BTreeSet<String>> {
        let dir = key.rsplit_once('/')?.0;
        let weights = self.meta.get(key)?.get("weight_map")?.as_object()?;
        if weights.is_empty() {
            return None;
        }
        weights
            .values()
            .map(|v| {
                let f = v.as_str()?;
                if f.split('/').any(|s| s.is_empty() || s == ".." || s == ".") || f.contains('\\') {
                    return None;
                }
                Some(format!("{dir}/{f}"))
            })
            .collect()
    }
    /// Evaluate an exact filename or a wildcard in the final path segment.
    fn check(&self, part: &Part, found: &mut BTreeSet<String>) -> Bundle {
        let mut missing = Vec::new();
        let mut any = false;
        for pattern in &part.files {
            let matches: Vec<_> = if let Some((a, b)) = pattern.split_once('*') {
                self.sizes
                    .keys()
                    .filter(|name| {
                        name.starts_with(a) && name.ends_with(b) && !name[a.len()..].contains('/')
                    })
                    .cloned()
                    .collect()
            } else {
                vec![pattern.clone()]
            };
            if matches.is_empty() {
                missing.push(pattern.clone());
            }
            for key in matches {
                let mut files = BTreeSet::from([key.clone()]);
                if key.ends_with(".safetensors.index.json") && self.sizes.contains_key(&key) {
                    if let Some(shards) = self.shards(&key) {
                        files.extend(shards)
                    } else {
                        missing.push(format!("Invalid index · {key}"))
                    }
                }
                for f in files {
                    any |= self.sizes.contains_key(&f);
                    if self.sizes.get(&f).copied().unwrap_or_default() == 0
                        || self.meta.get(&f).is_some_and(Value::is_null)
                    {
                        missing.push(f)
                    } else {
                        found.insert(f);
                    }
                }
            }
        }
        let state = if missing.is_empty() {
            Presence::Present
        } else if any {
            Presence::Partial
        } else {
            Presence::Absent
        };
        Bundle {
            download: None,
            name: part.name.clone(),
            state,
            bytes: part.bytes,
            missing,
            sources: part.download.iter().map(|v| v.repository.clone()).collect(),
        }
    }
    /// Join a catalog recipe to disk evidence, without conflating revisions.
    fn recipe(&self, reg: &Registry, recipe: &Recipe, parts: &[Part], listed: bool) -> Model {
        let mut found = BTreeSet::new();
        let bundles: Vec<_> = parts
            .iter()
            .filter(|p| recipe.needs.contains(&p.id))
            .map(|p| self.check(p, &mut found))
            .collect();
        let dir = recipe.entry["model"].as_str().unwrap_or("").to_owned();
        let prefix = format!("{dir}/");
        let local = self.sizes.keys().any(|k| k.starts_with(&prefix));
        let state = if bundles.len() == recipe.needs.len()
            && !bundles.is_empty()
            && bundles.iter().all(|p| p.state == Presence::Present)
        {
            Presence::Present
        } else if local || bundles.iter().any(|p| p.state != Presence::Absent) {
            Presence::Partial
        } else {
            Presence::Absent
        };
        let typ = self.model_type(&dir);
        let known = typ.and_then(|t| reg.get(t));
        let supported = listed && (known.is_some() || typ.is_none() && state != Presence::Present);
        let (kind, drafts) = known
            .cloned()
            .unwrap_or((if listed { "Catalog" } else { "Download only" }.into(), 0));
        let revision = dir.rsplit('-').next().filter(|r| {
            r.len() == 4 && r.bytes().all(|c| c.is_ascii_digit()) && !recipe.name.contains(*r)
        });
        let name =
            revision.map_or_else(|| recipe.name.clone(), |r| format!("{} · {r}", recipe.name));
        Model {
            name,
            dir,
            kind,
            model_type: typ.map(str::to_owned),
            drafts,
            supported,
            state,
            parts: bundles,
            bytes: found.iter().map(|f| self.sizes[f]).sum(),
            entry: Value::Object(recipe.entry.clone()),
        }
    }
    /// Recognize a checkpoint outside the catalog by its own directory and metadata.
    fn local(&self, dir: &str, reg: &Registry) -> Model {
        let typ = self.model_type(dir);
        let info = typ.and_then(|t| reg.get(t));
        let (kind, drafts) = info
            .cloned()
            .unwrap_or((typ.unwrap_or("Unknown").into(), 0));
        let prefix = format!("{dir}/");
        let files: Vec<_> = self
            .sizes
            .keys()
            .filter(|k| {
                k.strip_prefix(&prefix)
                    .is_some_and(|n| !n.contains('/') && n.ends_with(".safetensors.index.json"))
            })
            .cloned()
            .collect();
        let part = Part {
            id: String::new(),
            name: "Local checkpoint".into(),
            files,
            download: vec![],
            note: String::new(),
            folder: None,
            fills: Vec::new(),
            bytes: 0,
        };
        let mut found = BTreeSet::new();
        let mut bundle = self.check(&part, &mut found);
        if part.files.is_empty() {
            bundle.state = Presence::Unverified;
        }
        let bytes = self
            .sizes
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .map(|(_, len)| *len)
            .sum();
        Model {
            name: dir.rsplit('/').next().unwrap_or(dir).into(),
            dir: dir.to_owned(),
            model_type: typ.map(str::to_owned),
            kind,
            drafts,
            supported: info.is_some(),
            state: bundle.state,
            parts: vec![bundle],
            bytes,
            entry: Value::Null,
        }
    }
    /// Keep bundled component folders inside the parent entry.
    fn inventory(&self, catalog: Catalog, reg: &Registry) -> Vec<Model> {
        let mut models = Vec::new();
        let mut reserved = BTreeSet::new();
        for family in catalog.families {
            for p in &family.parts {
                for source in &p.download {
                    reserved.insert(source.repository.clone());
                }
            }
            let first = models.len();
            for recipe in &family.models {
                let model = self.recipe(reg, recipe, &family.parts, true);
                reserved.insert(model.dir.clone());
                models.push(model);
            }
            if family.models.is_empty() {
                for part in &family.parts {
                    let recipe = Recipe {
                        name: family.name.clone(),
                        needs: vec![part.id.clone()],
                        options: vec![],
                        entry: serde_json::Map::from_iter([(
                            "model".into(),
                            Value::String(
                                part.download
                                    .first()
                                    .map(|d| d.repository.clone())
                                    .unwrap_or_default(),
                            ),
                        )]),
                    };
                    models.push(self.recipe(reg, &recipe, &family.parts, false));
                }
            }
            for model in &mut models[first..] {
                for b in &mut model.parts {
                    if let Some(part) = family
                        .parts
                        .iter()
                        .find(|p| p.name == b.name && !p.download.is_empty())
                    {
                        b.download = Some((family.name.clone(), part.id.clone()));
                    }
                }
            }
        }
        let mut candidates = BTreeSet::new();
        for file in self.sizes.keys() {
            let Some((dir, name)) = file.rsplit_once('/') else {
                continue;
            };
            if matches!(name, "config.json" | "model_index.json")
                || name.ends_with(".safetensors")
                || name.ends_with(".safetensors.index.json")
            {
                candidates.insert(dir);
            }
        }
        for dir in candidates {
            if reserved
                .iter()
                .any(|p| dir == *p || dir.starts_with(&format!("{p}/")))
            {
                continue;
            }
            models.push(self.local(dir, reg));
            reserved.insert(dir.to_owned());
        }
        models.sort_by_key(|m| {
            (
                !m.ready(),
                !m.supported,
                !m.downloadable(),
                m.name.to_lowercase(),
            )
        });
        models
    }
}
/// One completed scan of the selected models directory.
pub struct Library {
    /// Chosen model root.
    pub root: PathBuf,
    /// Catalog and extra local entries.
    pub entries: Vec<Model>,
    /// Diagnostics for inaccessible directories or metadata.
    pub error: Option<String>,
}
impl Library {
    /// Use exactly the same eligibility test in the editor and simulated runtime.
    pub fn installed(&self) -> impl Iterator<Item = (usize, &Model)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, model)| model.ready())
    }
    /// Prefer the prior checkpoint path, otherwise the first eligible entry.
    pub fn selection(&self, path: Option<&str>) -> Option<usize> {
        self.installed()
            .find(|(_, m)| Some(m.dir.as_str()) == path)
            .or_else(|| self.installed().next())
            .map(|(i, _)| i)
    }

    /// Enumerate filenames and inspect only model metadata and shard manifests.
    pub fn open(root: PathBuf) -> Self {
        let mut disk = Disk::default();
        let error = match fs::symlink_metadata(&root) {
            Ok(m) if m.is_dir() => {
                disk.scan(&root, &root, 0);
                (disk.errors > 0).then(|| {
                    format!(
                        "{} entries unreadable. Check access and refresh.",
                        disk.errors
                    )
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            _ => Some("Model folder unavailable. Check the folder and refresh.".into()),
        };
        let catalog = catalog::read_catalog().expect("model catalog");
        let registry =
            serde_json::from_str(include_str!("../assets/registry.json")).expect("engine types");
        Self {
            root,
            entries: disk.inventory(catalog, &registry),
            error,
        }
    }
}

/// Inventory decisions are deterministic without opening a model or creating any files.
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    /// Load the same offline catalog with a synthetic set of local metadata.
    fn scan(disk: Disk) -> Vec<Model> {
        disk.inventory(
            catalog::read_catalog().unwrap(),
            &serde_json::from_str(include_str!("../assets/registry.json")).unwrap(),
        )
    }
    /// Both absent and partial are distinct from present. Optional index files cannot substitute for weights.
    #[test]
    fn a_catalog_recipe_requires_every_shard() {
        let root = "Qwen/Qwen4-35B-A3B-FP8";
        for step in 0..=4 {
            let mut disk = Disk::default();
            let cfg = format!("{root}/config.json");
            let index = format!("{root}/model.safetensors.index.json");
            if step >= 1 {
                disk.sizes.insert(cfg.clone(), 1);
                disk.meta.insert(cfg, json!({"model_type":"qwen4_moe"}));
                disk.sizes.insert(index.clone(), 1);
                disk.meta.insert(index,json!({"weight_map":{"a":"a.safetensors","b":"b.safetensors","c":"a.safetensors"}}));
            }
            if step >= 2 {
                disk.sizes.insert(format!("{root}/a.safetensors"), 20);
            }
            if step >= 3 {
                disk.sizes.insert(
                    format!("{root}/b.safetensors"),
                    if step == 3 { 0 } else { 30 },
                );
            }
            let models = scan(disk);
            let m = models.iter().find(|m| m.dir == root).unwrap();
            assert_eq!(
                m.state,
                match step {
                    0 => Presence::Absent,
                    4 => Presence::Present,
                    _ => Presence::Partial,
                }
            );
            assert!(m.downloadable() && m.supported);
            assert_eq!(m.ready(), step == 4);
            if step == 4 {
                assert_eq!(m.bytes, 52)
            }
        }
    }
    /// Renaming a directory must not change the family's optional controls.
    #[test]
    fn offline_settings_follow_checkpoint_metadata() {
        for (dir, family, deepseek) in [
            ("vendor/renamed", "deepseek_v41", true),
            ("vendor/deepseek", "qwen4_moe", false),
        ] {
            let mut disk = Disk::default();
            let config = format!("{dir}/config.json");
            disk.meta
                .insert(config.clone(), json!({"model_type":family}));
            disk.sizes.insert(config, 1);
            let models = scan(disk);
            let model = models.iter().find(|m| m.dir == dir).unwrap();
            assert_eq!(model.supports_setting("fp8_kv"), !deepseek);
            assert_eq!(model.supports_setting("experts"), deepseek);
            assert_eq!(model.supports_setting("ced"), deepseek);
            assert!(model.supports_setting("draft"));
        }
    }
    /// An unlisted revision is a separate row. Nested components remain in their parent.
    #[test]
    fn recognized_local_revision_does_not_mark_catalog_download_complete() {
        let mut disk = Disk::default();
        let root = "vendor/extra-revision";
        disk.meta.insert(
            format!("{root}/config.json"),
            json!({"model_type":"deepseek_v41"}),
        );
        disk.meta.insert(
            format!("{root}/model.safetensors.index.json"),
            json!({"weight_map":{"x":"one.safetensors"}}),
        );
        for f in [
            "config.json",
            "model.safetensors.index.json",
            "one.safetensors",
            "component/config.json",
        ] {
            disk.sizes.insert(format!("{root}/{f}"), 1);
        }
        let all = scan(disk);
        let m = all.iter().find(|m| m.dir == root).unwrap();
        assert!(m.ready() && !m.downloadable());
        assert_eq!(all.iter().filter(|m| m.dir.starts_with(root)).count(), 1);
        assert!(
            all.iter()
                .any(|m| m.name.contains("DeepSeek") && m.state == Presence::Absent)
        );
        assert!(all.iter().any(|m| m.downloadable() && !m.supported));
    }
    /// Empty, invalid and escaping shard references must never count as complete.
    #[test]
    fn invalid_manifests_fail_closed() {
        for map in [
            json!({}),
            json!({"x":"../model.safetensors"}),
            json!({"x":4}),
            json!({"x":"/file"}),
        ] {
            let mut disk = Disk::default();
            let path = "model/test.safetensors.index.json";
            disk.meta.insert(path.to_owned(), json!({"weight_map":map}));
            assert!(disk.shards(path).is_none());
        }
    }
    /// A shared encoder, a complete metadata tree and the right model weights are independent.
    #[test]
    fn shared_parts_do_not_enable_the_wrong_model() {
        let catalog: Catalog = catalog::read_catalog().unwrap();
        let family = catalog
            .families
            .iter()
            .find(|f| f.name == "MiniMax-H3")
            .unwrap();
        let mut disk = Disk::default();
        for part in &family.parts {
            if part.id == "video" {
                continue;
            }
            for pattern in &part.files {
                disk.sizes.insert(pattern.replace('*', "file"), 1);
            }
        }
        disk.meta.insert(
            "MiniMaxAI/MiniMax-H3-Image/model_index.json".into(),
            json!({"_class_name":"MiniMaxH3ImagePipeline"}),
        );
        let models = scan(disk);
        assert!(
            models
                .iter()
                .any(|m| m.name == "MiniMax-H3-Image" && m.ready())
        );
        assert!(
            models.iter().any(|m| m.name == "MiniMax-H3 Video"
                && m.state == Presence::Partial
                && !m.ready())
        );
    }
}
