//! Catalog recipes and local checkpoint metadata. No engine or network client.
use eremite_app::catalog::{self, Catalog, CatalogModel as Recipe, Part};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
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
    /// Optional routed-expert data remains separate from the native checkpoint.
    pub experts: Option<ExpertFiles>,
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
/// File presence only. The runtime checks tensors and the user chooses the matching revision.
#[derive(Clone, Debug)]
pub struct ExpertFiles {
    /// Single file or first nonempty shard, suitable for the experts setting.
    pub first: Option<PathBuf>,
    /// Number of distinct nonempty files.
    pub found: usize,
    /// Declared shard count, or one for an unsplit file.
    pub total: usize,
}
/// Canonical stem and one-based position of a GGUF shard.
fn shard(file: &str) -> Option<(&str, usize, usize)> {
    let stem = file.strip_suffix(".gguf")?;
    if let Some((prefix, total)) = stem.rsplit_once("-of-")
        && let Some((base, index)) = prefix.rsplit_once('-')
        && index.len() == 5
        && total.len() == 5
    {
        let index = index.parse::<usize>().ok()?;
        let total = total.parse::<usize>().ok()?;
        return (index > 0 && index <= total).then_some((base, index, total));
    }
    Some((stem, 1, 1))
}
/// A four-digit checkpoint suffix distinguishes releases such as 1017 and 1214.
fn revision(name: &str) -> Option<&str> {
    name.split(|c: char| !c.is_ascii_digit())
        .find(|s| s.len() == 4)
}
/// Group adjacent shards without opening the GGUF files, even in an auxiliary-only folder.
fn attach_experts(models: &mut Vec<Model>, files: BTreeMap<String, u64>) {
    let mut sets = BTreeMap::<(&str, usize), Vec<_>>::new();
    for (path, bytes) in &files {
        if let Some((stem, index, total)) = shard(path) {
            sets.entry((stem, total))
                .or_default()
                .push((index, path, *bytes));
        }
    }
    let mut loose = Vec::new();
    for ((stem, total), parts) in sets {
        let found = parts.iter().filter(|(_, _, size)| *size > 0).count();
        let first = parts
            .iter()
            .find(|(n, _, size)| *n == 1 && *size > 0)
            .map(|(_, name, _)| PathBuf::from(name));
        let part = Bundle {
            download: None,
            name: stem.to_owned(),
            state: if found == total {
                Presence::Unverified
            } else {
                Presence::Partial
            },
            bytes: parts.iter().map(|(_, _, n)| n).sum(),
            missing: Vec::new(),
            sources: Vec::new(),
            experts: Some(ExpertFiles {
                first,
                found,
                total,
            }),
        };
        // A sibling folder often names the release while its shard stem gives only the quant.
        let lower = stem.to_lowercase();
        let hints = lower
            .rsplit('/')
            .take_while(|name| !name.is_empty())
            .collect::<Vec<_>>();
        let same_family = hints
            .iter()
            .any(|s| s.contains("deepseek") || s.contains("deep-seek"))
            && hints
                .iter()
                .any(|s| s.contains("flash") || s.contains("v4.1") || s.contains("v41"));
        let mut assigned = false;
        for model in models
            .iter_mut()
            .filter(|m| m.model_type.as_deref() == Some("deepseek_v41"))
        {
            let local = Path::new(stem).starts_with(&model.dir);
            let different = revision(&model.name).is_some_and(|expected| {
                hints
                    .iter()
                    .enumerate()
                    .filter(|(i, name)| {
                        *i == 0 || name.contains("deepseek") || name.contains("flash")
                    })
                    .filter_map(|(_, part)| revision(part))
                    .any(|actual| actual != expected)
            });
            if (local || same_family) && !different {
                model.parts.push(part.clone());
                assigned = true;
            }
        }
        if !assigned {
            loose.push(part);
        }
    }
    if !loose.is_empty() {
        models.push(Model {
            name: "Unassigned GGUF files".into(),
            dir: String::new(),
            kind: "Auxiliary".into(),
            model_type: None,
            supported: false,
            drafts: 0,
            state: Presence::Unverified,
            bytes: loose.iter().map(|b| b.bytes).sum(),
            parts: loose,
            entry: Value::Null,
        })
    }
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
    /// Checkpoint path, expanded once when the folder inventory is assembled.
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
    /// Server default selected by architecture, independent of the parent folder name.
    pub fn default_id(&self) -> String {
        match self.model_type.as_deref() {
            Some("deepseek_v41") => "deepseek-v4.1-flash".into(),
            Some("qwen4_moe") => "qwen4-35b-a3b".into(),
            Some("nemo_speechlm" | "nemotron_h") => "nemotron-3.5-transcribe".into(),
            Some("MiniMaxH3ImagePipeline" | "minimax_h3_image") => "minimax-h3-image".into(),
            Some("MiniMaxH3ModularPipeline" | "MiniMaxH3Pipeline") => "minimax-h3-video".into(),
            _ => Path::new(&self.dir)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("d1")
                .to_lowercase(),
        }
    }
    /// Group catalog and manually installed revisions by the same architecture.
    pub fn family(&self) -> &str {
        match self.model_type.as_deref() {
            Some("deepseek_v41") => "DeepSeek V4.1 Flash",
            Some("qwen4_moe") => "Qwen4",
            Some("lfm3_vl") => "LiquidAI",
            Some("nemo_speechlm" | "nemotron_h") => "Nemotron",
            Some(
                "MiniMaxH3ImagePipeline"
                | "minimax_h3_image"
                | "MiniMaxH3ModularPipeline"
                | "MiniMaxH3Pipeline",
            ) => "MiniMax-H3",
            _ if self.kind == "Auxiliary" => "GGUF",
            _ => match self
                .parts
                .iter()
                .find_map(|part| part.download.as_ref().map(|p| p.0.as_str()))
            {
                Some("Qwen4-35B-A3B") => "Qwen4",
                Some("d1-2B") => "LiquidAI",
                Some("Nemotron-Labs-Image") => "Nemotron",
                Some(family) => family,
                None => "Other",
            },
        }
    }
    /// Family limits on settings shared by the text model editor.
    pub fn supports_setting(&self, key: &str) -> bool {
        let text = matches!(self.kind.as_str(), "Chat" | "Audio");
        match key {
            "serve" | "id" | "ctx" | "memory" | "idle_unload" => true,
            "fp8_kv" => self.model_type.as_deref() == Some("qwen4_moe"),
            "experts" | "ced" => self.model_type.as_deref() == Some("deepseek_v41"),
            "draft" => text && self.drafts > 0,
            "lookup" | "max_cached_states" | "snapshot_prefill" | "snapshot_interval"
            | "state_tag" => text,
            "text_encoder" | "dit" | "vae" => matches!(self.kind.as_str(), "Image" | "Video"),
            "default_size" => self.kind == "Image",
            "steps" | "lora" | "lora_strength" | "variant" | "audio_vae" | "shift_video"
            | "shift_audio" => self.kind == "Video",
            _ => false,
        }
    }
    /// A served model requires a known family and a complete local file set.
    pub fn ready(&self) -> bool {
        self.supported && self.state == Presence::Present
    }
    /// Whether every required part has a catalog download.
    pub fn downloadable(&self) -> bool {
        self.parts.iter().any(|p| p.experts.is_none())
            && self
                .parts
                .iter()
                .filter(|p| p.experts.is_none())
                .all(|p| !p.sources.is_empty())
    }
    /// A model identifier suitable for compact rows.
    pub fn short(&self) -> &str {
        self.name.strip_prefix("NVIDIA-").unwrap_or(&self.name)
    }
}
/// Keys remain relative when the chosen folder is itself a checkpoint.
fn under(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        name.to_owned()
    } else {
        format!("{dir}/{name}")
    }
}
/// Underlying file identity and content-change times for the small manifests we parse.
/// Weight files only participate through their names and lengths.
#[derive(PartialEq, Eq)]
struct Version {
    /// File modification time.
    modified: Option<std::time::SystemTime>,
    /// File replacement and metadata-change indicators, including restored timestamps.
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}
impl Version {
    /// Read the change stamp from the same directory entry as its size.
    fn new(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            modified: meta.modified().ok(),
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        }
    }
}
/// Exact file observations used to decide whether classification can be reused.
#[derive(Default, PartialEq, Eq)]
struct Observed {
    /// Lengths of all visible files, by relative path.
    sizes: BTreeMap<String, u64>,
    /// Only manifests and shard indexes require content parsing.
    versions: BTreeMap<String, Version>,
}
/// Lightweight inventory built without following symbolic links.
#[derive(Default)]
struct Disk {
    /// File lengths by slash-separated path relative to the root.
    sizes: BTreeMap<String, u64>,
    /// Metadata needed to detect changes on Refresh.
    versions: BTreeMap<String, Version>,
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
            if name.starts_with('.') || name.contains('\\') {
                continue;
            }
            let Ok(info) = entry.metadata() else {
                self.errors += 1;
                continue;
            };
            let kind = info.file_type();
            let file = entry.path();
            if kind.is_dir() && depth < MAX_DEPTH {
                self.scan(root, &file, depth + 1);
            } else if kind.is_file() {
                let key = file
                    .strip_prefix(root)
                    .expect("child")
                    .to_string_lossy()
                    .replace('\\', "/");
                self.sizes.insert(key.clone(), info.len());
                if matches!(name, "config.json" | "model_index.json")
                    || name.ends_with(".safetensors.index.json")
                {
                    self.versions.insert(key, Version::new(&info));
                }
            }
        }
    }
    /// Inspect the same metadata keys as the model registry.
    fn model_type(&self, dir: &str) -> Option<&str> {
        if let Some(doc) = self.meta.get(&under(dir, "config.json")) {
            doc["model_type"].as_str()
        } else {
            self.meta.get(&under(dir, "model_index.json"))?["_class_name"].as_str()
        }
    }
    /// An index must list a nonempty set of safe relative shard names.
    fn shards(&self, key: &str) -> Option<BTreeSet<String>> {
        let dir = key.rsplit_once('/').map_or("", |p| p.0);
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
                Some(under(dir, f))
            })
            .collect()
    }
    /// Restrict a query to the contiguous range of paths sharing a prefix.
    fn matching<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = (&'a String, &'a u64)> {
        self.sizes
            .range(prefix.to_owned()..)
            .take_while(move |(name, _)| name.starts_with(prefix))
    }
    /// Evaluate an exact filename or a wildcard in the final path segment.
    fn check(&self, part: &Part, found: &mut BTreeSet<String>) -> Bundle {
        let mut missing = Vec::new();
        let mut any = false;
        for pattern in &part.files {
            let matches: Vec<_> = if let Some((a, b)) = pattern.split_once('*') {
                self.matching(a)
                    .map(|(name, _)| name)
                    .filter(|name| name.ends_with(b) && !name[a.len()..].contains('/'))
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
            experts: None,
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
        let local = self.matching(&prefix).next().is_some();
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
        let prefix = under(dir, "");
        let files: Vec<_> = self
            .matching(&prefix)
            .map(|(k, _)| k)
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
            bundle.state = if typ == Some("lfm3_vl")
                && self
                    .sizes
                    .get(&under(dir, "model.safetensors"))
                    .is_some_and(|n| *n > 0)
            {
                Presence::Present
            } else {
                Presence::Unverified
            };
        }
        let bytes = self
            .matching(&prefix)
            .filter(|(k, _)| !k.ends_with(".gguf"))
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
    fn inventory(&self, catalog: &Catalog, reg: &Registry) -> Vec<Model> {
        let mut models = Vec::new();
        let mut reserved = BTreeSet::new();
        for family in &catalog.families {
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
            if reserved.contains(dir)
                || dir
                    .match_indices('/')
                    .any(|(i, _)| reserved.contains(&dir[..i]))
            {
                continue;
            }
            models.push(self.local(dir, reg));
            reserved.insert(dir.to_owned());
        }
        models
    }
}
/// An immutable folder inventory. Model metadata is discarded after classification.
#[derive(Default)]
pub(super) struct Folder {
    /// A refresh still enumerates files to detect additions, removals and changed metadata.
    observed: Observed,
    /// Checkpoints and possible recipes, even outside the current destination.
    models: Vec<Model>,
    /// Sizes of expert shards available to checkpoints in any folder.
    experts: BTreeMap<String, u64>,
}
/// Shallow copies let a background operation reuse unchanged folders.
pub(super) type Index = BTreeMap<PathBuf, Result<std::sync::Arc<Folder>, String>>;
impl Folder {
    /// Inspect a single directory, reusing the previous classification only when every
    /// file and manifest stamp matches. Never retain parsed model JSON in the cache.
    fn read(
        path: &Path,
        allow_missing: bool,
        prior: Option<&std::sync::Arc<Self>>,
    ) -> Result<std::sync::Arc<Self>, String> {
        let mut disk = Disk::default();
        match fs::symlink_metadata(path) {
            Ok(m) if m.is_dir() => disk.scan(path, path, 0),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && allow_missing => {}
            _ => disk.errors += 1,
        }
        if disk.errors > 0 {
            return Err(format!(
                "Cannot read {}. Check access and refresh.",
                path.display()
            ));
        }
        if let Some(prior) = prior
            && prior.observed.sizes == disk.sizes
            && prior.observed.versions == disk.versions
            && disk.versions.values().all(|v| v.modified.is_some())
        {
            return Ok(prior.clone());
        }
        for key in disk.versions.keys() {
            let doc = (disk.sizes[key] <= META_LIMIT)
                .then(|| fs::read(path.join(key)).ok())
                .flatten()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                .unwrap_or(Value::Null);
            disk.meta.insert(key.clone(), doc);
        }
        static REGISTRY: std::sync::OnceLock<Registry> = std::sync::OnceLock::new();
        let registry = REGISTRY.get_or_init(|| {
            serde_json::from_str(include_str!("../assets/registry.json")).expect("engine types")
        });
        static CATALOG: std::sync::OnceLock<Result<Catalog, String>> = std::sync::OnceLock::new();
        let catalog = CATALOG
            .get_or_init(catalog::read_catalog)
            .as_ref()
            .map_err(Clone::clone)?;
        let mut models = disk.inventory(catalog, registry);
        for model in &mut models {
            model.dir = path.join(&model.dir).display().to_string();
        }
        if disk.model_type("").is_some() {
            let mut direct = disk.local("", registry);
            direct.dir = path.display().to_string();
            direct.name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            models.push(direct);
        }
        let experts = disk
            .sizes
            .iter()
            .filter(|(s, _)| s.ends_with(".gguf"))
            .map(|(name, len)| (path.join(name).display().to_string(), *len))
            .collect();
        let observed = Observed {
            sizes: disk.sizes,
            versions: disk.versions,
        };
        Ok(std::sync::Arc::new(Self {
            models,
            experts,
            observed,
        }))
    }
}
/// Each model folder is independent of the single destination for new downloads.
#[derive(Default)]
pub struct Library {
    /// Reusable inventories keyed by directory.
    pub(super) index: Index,
    /// Directories in display order.
    pub folders: Vec<PathBuf>,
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

    /// Initial window source and default download destination.
    pub fn open(root: PathBuf) -> Self {
        Self::scan(vec![root.clone()], root)
    }
    /// Resolve recipe-relative paths against the checkpoint's own source.
    pub fn source(&self, model: &Model) -> &Path {
        let folder = Path::new(&model.dir);
        self.folders
            .iter()
            .filter(|base| {
                model.entry["model"]
                    .as_str()
                    .map_or_else(|| folder.starts_with(base), |rel| base.join(rel) == folder)
            })
            .max_by_key(|dir| dir.components().count())
            .map_or(&self.root, PathBuf::as_path)
    }
    /// Refresh metadata in all directories. Keep unavailable folders visible for recovery.
    pub fn scan(folders: Vec<PathBuf>, root: PathBuf) -> Self {
        Self::indexed(folders, root, Index::new(), true)
    }
    /// Build only missing indexes. Changing destination or removing a reference needs no reads.
    pub(super) fn indexed(
        folders: Vec<PathBuf>,
        root: PathBuf,
        mut index: Index,
        refresh: bool,
    ) -> Self {
        let absolute = |p: PathBuf| std::path::absolute(&p).unwrap_or(p);
        let root = absolute(root);
        let mut unique = HashSet::new();
        let folders = folders
            .into_iter()
            .map(absolute)
            .filter(|p| unique.insert(p.clone()))
            .collect::<Vec<_>>();
        index.retain(|path, _| unique.contains(path));
        for path in &folders {
            if refresh || !index.contains_key(path) {
                let prior = index.get(path).and_then(|result| result.as_ref().ok());
                let next = Folder::read(path, path == &root, prior);
                index.insert(path.clone(), next);
            }
        }
        let mut library = Self {
            folders,
            root: root.clone(),
            index,
            ..Default::default()
        };
        let mut sets = BTreeMap::new();
        let mut seen = HashSet::new();
        for path in &library.folders {
            let entry = match &library.index[path] {
                Ok(folder) => folder,
                Err(reason) => {
                    library.error.get_or_insert_with(|| reason.clone());
                    continue;
                }
            };
            sets.extend(
                entry
                    .experts
                    .iter()
                    .map(|(name, size)| (name.clone(), *size)),
            );
            for model in &entry.models {
                if model.state == Presence::Absent && path != &root {
                    continue;
                }
                if seen.insert(model.dir.clone()) {
                    library.entries.push(model.clone());
                }
            }
        }
        let ready: HashSet<_> = library
            .entries
            .iter()
            .filter(|m| m.ready())
            .map(|m| m.name.clone())
            .collect();
        library
            .entries
            .retain(|m| m.state != Presence::Absent || !ready.contains(&m.name));
        attach_experts(&mut library.entries, sets);
        library.entries.sort_by_cached_key(|m| {
            (
                !m.ready(),
                !m.supported,
                !m.downloadable(),
                m.name.to_lowercase(),
            )
        });
        library
    }
}

/// Inventory decisions are deterministic without opening a model or creating any files.
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    /// Load the same offline catalog with a synthetic set of local metadata.
    fn scan(disk: Disk) -> Vec<Model> {
        let mut models = disk.inventory(
            &catalog::read_catalog().unwrap(),
            &serde_json::from_str(include_str!("../assets/registry.json")).unwrap(),
        );
        attach_experts(&mut models, disk.sizes);
        models
    }
    /// Repeatable CPU-only inventory comparison. Keep metadata and filenames in memory.
    #[test]
    #[ignore = "explicit synthetic timing check"]
    fn synthetic_inventory_cost() {
        let mut disk = Disk::default();
        let models = 512;
        let files = 32;
        for id in 0..models {
            let dir = format!("suite/m{id:04}");
            let key = format!("{dir}/config.json");
            disk.meta
                .insert(key.clone(), json!({"model_type":"lfm3_vl"}));
            disk.sizes.insert(key, 16);
            disk.sizes.insert(format!("{dir}/model.safetensors"), 128);
            for k in 2..files {
                disk.sizes.insert(format!("{dir}/file-{k}"), 64);
            }
        }
        let mut times = Vec::new();
        for _ in 0..5 {
            let start = std::time::Instant::now();
            let entries = disk.inventory(
                &catalog::read_catalog().unwrap(),
                &serde_json::from_str(include_str!("../assets/registry.json")).unwrap(),
            );
            let found = entries
                .iter()
                .filter(|m| m.dir.starts_with("suite/") && m.ready())
                .count();
            times.push(start.elapsed().as_micros());
            assert_eq!(found, models);
        }
        times.sort_unstable();
        println!(
            "Inventory {models} checkpoints {} paths, microseconds {times:?}",
            disk.sizes.len()
        );
    }
    /// Compare explicit full refresh against a destination change on identical local fixtures.
    #[test]
    #[ignore = "explicit synthetic timing check"]
    fn synthetic_inventory_refresh() {
        let temp =
            std::env::temp_dir().join(format!("eremite-folder-timing-{}", std::process::id()));
        fs::create_dir(&temp).unwrap();
        let folders: Vec<_> = (0..3).map(|i| temp.join(format!("root-{i}"))).collect();
        for folder in &folders {
            fs::create_dir(folder).unwrap();
            for i in 0..48 {
                let path = folder.join(format!("model-{i}"));
                fs::create_dir(&path).unwrap();
                fs::write(path.join("config.json"), br#"{"model_type":"lfm3_vl"}"#).unwrap();
                fs::write(path.join("model.safetensors"), [0]).unwrap();
            }
        }
        let baseline = Library::scan(folders.clone(), folders[0].clone());
        let mut full = Vec::new();
        let mut change = Vec::new();
        let mut counts = Vec::new();
        for _ in 0..5 {
            let start = std::time::Instant::now();
            let library = Library::indexed(
                folders.clone(),
                folders[0].clone(),
                baseline.index.clone(),
                true,
            );
            full.push(start.elapsed().as_micros());
            let start = std::time::Instant::now();
            let next = Library::indexed(
                library.folders.clone(),
                folders[1].clone(),
                library.index.clone(),
                false,
            );
            change.push(start.elapsed().as_micros());
            counts.push((next.installed().count(), next.root == folders[1]));
        }
        fs::remove_dir_all(temp).unwrap();
        assert_eq!(counts, vec![(144, true); 5]);
        full.sort_unstable();
        change.sort_unstable();
        println!("144 local fixtures, microseconds full={full:?} destination={change:?}");
    }
    /// A folder picker may point directly at a checkpoint, not just its parent.
    #[test]
    fn direct_checkpoint_and_separate_expert_source() {
        let root =
            std::env::temp_dir().join(format!("eremite-model-sources-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let base = root.join("DeepSeek-V4.1-Flash-1214");
        let extra = root.join("extras");
        fs::create_dir(&base).unwrap();
        fs::create_dir(&extra).unwrap();
        fs::write(
            base.join("config.json"),
            br#"{"model_type":"deepseek_v41"}"#,
        )
        .unwrap();
        fs::write(
            base.join("model.safetensors.index.json"),
            br#"{"weight_map":{"w":"stub.safetensors"}}"#,
        )
        .unwrap();
        fs::write(base.join("stub.safetensors"), [0]).unwrap();
        for suffix in ["IQ1_M-00001-of-00003", "IQ1_M-00002-of-00003", "Q2_K_XL"] {
            fs::write(
                extra.join(format!("DeepSeek-Flash-1214-UD-{suffix}.gguf")),
                [0],
            )
            .unwrap();
        }
        fs::write(extra.join("DeepSeek-Flash-1017-Q2.gguf"), [0]).unwrap();
        let merged = Library::scan(
            vec![base.clone(), extra.clone(), extra.clone()],
            base.clone(),
        );
        let overlap = Library::scan(vec![root.clone(), base.clone()], root.clone());
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(merged.folders.len(), 2);
        assert_eq!(merged.root, base);
        for models in [&merged, &overlap] {
            let installed = models
                .installed()
                .filter(|(_, m)| m.name == "DeepSeek-V4.1-Flash-1214")
                .collect::<Vec<_>>();
            assert_eq!(installed.len(), 1);
            let checkpoint = installed[0].1;
            let sets = checkpoint
                .parts
                .iter()
                .filter_map(|p| p.experts.as_ref())
                .collect::<Vec<_>>();
            assert_eq!(sets.len(), 2);
            assert_eq!((sets[0].found, sets[0].total), (2, 3));
            assert!(
                sets[0]
                    .first
                    .as_deref()
                    .unwrap()
                    .ends_with("DeepSeek-Flash-1214-UD-IQ1_M-00001-of-00003.gguf")
            );
            assert_eq!((sets[1].found, sets[1].total), (1, 1));
            assert!(!checkpoint.downloadable());
        }
    }
    /// Folder hints must not mix different releases when the file is named only for the quant.
    #[test]
    fn gguf_folder_revision_cannot_override_a_different_checkpoint() {
        let mut disk = Disk::default();
        let key = "vendor/DeepSeek-Flash-1214/config.json";
        disk.meta
            .insert(key.into(), json!({"model_type":"deepseek_v41"}));
        disk.sizes.insert(key.into(), 1);
        for name in [
            "DeepSeek-Flash-1017-GGUF/Q2_K_XL",
            "DeepSeek-Flash-1214/UD-IQ1_M",
            "DeepSeek-Flash-1214/UD-Q2_K_XL-00002-of-00002",
        ] {
            disk.sizes.insert(format!("other/{name}.gguf"), 2);
        }
        let all = scan(disk);
        let chosen = all
            .iter()
            .find(|m| m.name == "DeepSeek-Flash-1214")
            .unwrap();
        let sets = chosen
            .parts
            .iter()
            .filter(|p| p.experts.is_some())
            .collect::<Vec<_>>();
        assert_eq!(sets.len(), 2);
        assert!(sets.iter().all(|p| !p.name.contains("1017")));
        assert!(
            sets.iter()
                .any(|p| p.experts.as_ref().unwrap().first.is_none())
        );
        assert!(all.iter().any(|m| m.kind == "Auxiliary" && !m.ready()));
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
    /// A split quantization belongs to auxiliary files, not the native shard set.
    #[test]
    fn deepseek_groups_local_gguf_parts() {
        let mut disk = Disk::default();
        let root = "vendor/flash-1214";
        disk.meta.insert(
            format!("{root}/config.json"),
            json!({"model_type":"deepseek_v41"}),
        );
        for name in [
            "config.json",
            "model.safetensors",
            "extras/flash-IQ1_M-00001-of-00002.gguf",
            "extras/flash-IQ1_M-00002-of-00002.gguf",
        ] {
            disk.sizes.insert(format!("{root}/{name}"), 1);
        }
        let entries = scan(disk);
        let model = entries.iter().find(|m| m.dir == root).unwrap();
        assert_eq!(
            model
                .parts
                .iter()
                .filter(|b| b.name.contains("IQ1_M"))
                .count(),
            1
        );
    }
    /// Catalog-independent single-file checkpoints still have a usable inventory entry.
    #[test]
    fn local_single_file_checkpoint_is_configurable() {
        let mut disk = Disk::default();
        disk.meta.insert(
            "local/decision/config.json".into(),
            json!({"model_type":"lfm3_vl"}),
        );
        disk.sizes.insert("local/decision/config.json".into(), 10);
        disk.sizes
            .insert("local/decision/model.safetensors".into(), 100);
        let models = scan(disk);
        assert!(
            models
                .iter()
                .any(|m| m.dir == "local/decision" && m.ready())
        );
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
