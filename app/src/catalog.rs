//! Catalog entries, checkpoint parts and on-disk discovery.
use crate::connection::expand_home;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
/// The catalog, built into the app from the repository's scripts folder.
const CATALOG: &str = include_str!("../../scripts/models.json");
/// The models folder under the home folder when nothing else names one: in
/// eremite's own folder.
const DEFAULT_MODELS_FOLDER: &str = ".eremite/models";
/// The argument before the models folder.
pub const MODELS_ARGUMENT: &str = "--models";
/// The keys of a model's entry in the models file that name a part's
/// folder or file.
pub const PATH_KEYS: [&str; 6] = [
    "model",
    "experts",
    "text_encoder",
    "dit",
    "vae",
    "audio_vae",
];
/// The end of the name of a checkpoint's index, which names its shards.
const INDEX_SUFFIX: &str = ".safetensors.index.json";
/// The bytes in a kilobyte, as disks count them.
const BYTES_PER_KILOBYTE: f64 = 1000.0;

/// A family of models in the catalog: the models of one maker that share
/// their parts.
#[derive(Clone, Debug, Deserialize)]
pub struct Family {
    /// Its name.
    pub name: String,
    /// What its models do.
    #[serde(rename = "use")]
    pub purpose: String,
    /// Its parts, in the order that they show.
    pub parts: Vec<Part>,
    /// The models that the server can serve from its parts.
    #[serde(default)]
    pub models: Vec<CatalogModel>,
}

/// A model that the server can serve from a family's parts: the entry that
/// serves it in the models file.
#[derive(Clone, Debug, Deserialize)]
pub struct CatalogModel {
    /// Its name.
    pub name: String,
    /// The ids of the parts that must lie on disk to serve it.
    pub needs: Vec<String>,
    /// IDs of optional parts available to this model's settings.
    #[serde(default)]
    pub options: Vec<String>,
    /// Its entry in the models file's list. A path, under one of
    /// PATH_KEYS, lies under the models folder; a * in it stands for any
    /// text.
    pub entry: Map<String, Value>,
}

/// A file of a part that can fill a setting of a model's entry.
#[derive(Clone, Debug, Deserialize)]
pub struct Fill {
    /// The setting's key in the entry.
    pub key: String,
    /// What its choice says.
    pub name: String,
    /// The file's path under the models folder; a * in it stands for any
    /// text.
    pub path: String,
}

/// What a part downloads from one repository on Hugging Face: the files
/// whose paths match its include patterns, or all of the repository's,
/// less those that match its exclude patterns, into the repository's
/// folder under the models folder. A * in a pattern stands for any text.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Fetch {
    /// The repository: its maker's name and its model's.
    pub repository: String,
    /// The paths in the repository of the files that it fetches; none
    /// fetches every file.
    #[serde(default)]
    pub include: Vec<String>,
    /// The paths in the repository of the files that it leaves out.
    #[serde(default)]
    pub exclude: Vec<String>,
}

/// A part of a family: a checkpoint or files that its models need.
#[derive(Clone, Debug, Deserialize)]
pub struct Part {
    /// The part's name in the catalog, unique in its family.
    pub id: String,
    /// What its row says.
    pub name: String,
    /// What it is for, or empty.
    #[serde(default)]
    pub note: String,
    /// The folder that the part fills, under the models folder, when it
    /// fills one: its bytes are all of the folder's.
    #[serde(default)]
    pub folder: Option<String>,
    /// The files that it holds, under the models folder; a * in a name
    /// stands for any text.
    pub files: Vec<String>,
    /// What it downloads; nothing for a part that is not downloaded.
    #[serde(default)]
    pub download: Vec<Fetch>,
    /// The settings of a model's entry that its files can fill.
    #[serde(default)]
    pub fills: Vec<Fill>,
    /// Its size: about the bytes that it downloads.
    pub bytes: u64,
}

/// The catalog of the models that the Library downloads.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Catalog {
    /// The families, in the order that they show.
    pub families: Vec<Family>,
}

/// Returns the catalog that the app holds, or why it cannot be read.
pub fn read_catalog() -> Result<Catalog, String> {
    serde_json::from_str(CATALOG).map_err(|error| format!("cannot read the catalog: {error}"))
}

/// Returns the repositories that `part` comes from, each once: the first
/// two folders of its files' paths, the maker's and the model's.
pub fn list_repositories(part: &Part) -> Vec<String> {
    let mut repositories: Vec<String> = Vec::new();
    for file in &part.files {
        let mut folders = file.splitn(3, '/');
        if let (Some(maker), Some(model), Some(_)) =
            (folders.next(), folders.next(), folders.next())
        {
            let repository = format!("{maker}/{model}");
            if !repositories.contains(&repository) {
                repositories.push(repository);
            }
        }
    }
    repositories
}

/// Returns `bytes` as disks count them, in kB, MB, GB or TB, with tenths
/// below 100 of its unit.
pub fn format_disk_bytes(bytes: u64) -> String {
    /// The units, each a kilobyte times the one before.
    const UNITS: [&str; 4] = ["kB", "MB", "GB", "TB"];
    /// The size from which a figure shows no tenths.
    const WHOLE_FROM: f64 = 100.0;
    let mut size = bytes as f64 / BYTES_PER_KILOBYTE;
    let mut unit = 0;
    while size >= BYTES_PER_KILOBYTE && unit + 1 < UNITS.len() {
        size /= BYTES_PER_KILOBYTE;
        unit += 1;
    }
    if size >= WHOLE_FROM {
        format!("{size:.0} {}", UNITS[unit])
    } else {
        format!("{size:.1} {}", UNITS[unit])
    }
}

/// What of a part lies on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartState {
    /// Every file that the catalog names, and every shard that an index of
    /// them names.
    OnDisk,
    /// Some of its files, not all.
    Partial,
    /// None of its files.
    Missing,
}

/// A part's files on disk: what of them lies there, and their bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartDisk {
    /// What of the part lies on disk.
    pub state: PartState,
    /// The bytes of its files on disk.
    pub bytes: u64,
}

/// Returns whether `name` matches `pattern`, in which a * stands for any
/// text.
fn match_name(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, tail)) => {
            let Some(rest) = name.strip_prefix(head) else {
                return false;
            };
            // The * takes as little text as lets the rest match.
            (0..=rest.len())
                .filter(|&at| rest.is_char_boundary(at))
                .any(|at| match_name(tail, &rest[at..]))
        }
    }
}

/// Returns the files under `root` that `pattern` names: names split by /,
/// each of which may hold a *.
pub fn find_files(root: &Path, pattern: &str) -> Vec<PathBuf> {
    let mut found = vec![root.to_path_buf()];
    for name in pattern.split('/') {
        let mut next = Vec::new();
        for folder in &found {
            if !name.contains('*') {
                next.push(folder.join(name));
                continue;
            }
            let Ok(entries) = std::fs::read_dir(folder) else {
                continue;
            };
            let mut matched: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .filter(|entry| match_name(name, &entry.file_name().to_string_lossy()))
                .map(|entry| entry.path())
                .collect();
            matched.sort();
            next.extend(matched);
        }
        found = next;
    }
    found.retain(|path| path.is_file());
    found
}

/// Returns the bytes of the files under `folder`, those of its subfolders
/// too, but those of hidden folders, such as a download's cache.
fn measure_folder(folder: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| {
            let path = entry.path();
            let hidden = entry.file_name().to_string_lossy().starts_with('.');
            match entry.metadata() {
                Ok(metadata) if metadata.is_dir() && !hidden => measure_folder(&path),
                Ok(metadata) if metadata.is_file() => metadata.len(),
                _ => 0,
            }
        })
        .sum()
}

/// Returns whether every shard that the checkpoint's index at `index` names
/// lies beside it.
fn holds_every_shard(index: &Path) -> bool {
    let Some(folder) = index.parent() else {
        return false;
    };
    let Ok(text) = std::fs::read_to_string(index) else {
        return false;
    };
    let Ok(Value::Object(index)) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let Some(Value::Object(shards)) = index.get("weight_map") else {
        return false;
    };
    shards
        .values()
        .filter_map(Value::as_str)
        .all(|shard| folder.join(shard).is_file())
}

/// Returns what of `part` lies under `models`, the models folder: on disk
/// when every file that the catalog names is there, and every shard that an
/// index among them names.
pub fn read_part_disk(models: &Path, part: &Part) -> PartDisk {
    let mut every = true;
    let mut files = Vec::new();
    for pattern in &part.files {
        let found = find_files(models, pattern);
        let whole = found
            .iter()
            .all(|file| !file.to_string_lossy().ends_with(INDEX_SUFFIX) || holds_every_shard(file));
        every &= !found.is_empty() && whole;
        files.extend(found);
    }
    let bytes = match &part.folder {
        Some(folder) => measure_folder(&models.join(folder)),
        None => files
            .iter()
            .filter_map(|file| std::fs::metadata(file).ok())
            .map(|metadata| metadata.len())
            .sum(),
    };
    let state = match (every, files.is_empty() && bytes == 0) {
        (true, _) => PartState::OnDisk,
        (false, false) => PartState::Partial,
        (false, true) => PartState::Missing,
    };
    PartDisk { state, bytes }
}

/// Returns the folder that `arguments` name after --models.
pub fn find_models_argument(arguments: &[String]) -> Option<PathBuf> {
    let at = arguments
        .iter()
        .position(|argument| argument == MODELS_ARGUMENT)?;
    arguments.get(at + 1).map(PathBuf::from)
}

/// Returns `path` less the names at its end that `pattern` matches, when
/// they match: the folder under which `path` lies as `pattern` says.
fn strip_pattern(path: &Path, pattern: &str) -> Option<PathBuf> {
    let names: Vec<&str> = pattern.split('/').collect();
    let parts: Vec<_> = path.iter().collect();
    let kept = parts
        .len()
        .checked_sub(names.len())
        .filter(|&kept| kept > 0)?;
    let matches = names
        .iter()
        .zip(&parts[kept..])
        .all(|(name, part)| match_name(name, &part.to_string_lossy()));
    matches.then(|| parts[..kept].iter().collect())
}

/// Returns the folder under which an entry of `settings`' models list keeps
/// a part of `catalog`: the entry's path less the part's folder or file.
fn find_folder_of_entries(settings: &Map<String, Value>, catalog: &Catalog) -> Option<PathBuf> {
    let entries = settings.get("models")?.as_array()?;
    let paths = entries.iter().flat_map(|entry| {
        PATH_KEYS
            .iter()
            .filter_map(|key| entry.get(*key)?.as_str())
            .map(expand_home)
    });
    let patterns: Vec<&String> = catalog
        .families
        .iter()
        .flat_map(|family| &family.parts)
        .flat_map(|part| part.folder.iter().chain(&part.files))
        .collect();
    for path in paths {
        if let Some(folder) = patterns
            .iter()
            .find_map(|pattern| strip_pattern(&path, pattern))
        {
            return Some(folder);
        }
    }
    None
}

/// Returns the models folder: `named`, the folder that --models names; else
/// the folder under which an entry of `settings` keeps a part of `catalog`;
/// else eremite's own folder of models under the home folder.
pub fn find_models_folder(
    named: Option<PathBuf>,
    settings: Option<&Map<String, Value>>,
    catalog: &Catalog,
) -> Option<PathBuf> {
    named
        .or_else(|| settings.and_then(|settings| find_folder_of_entries(settings, catalog)))
        .or_else(|| {
            std::env::var_os("HOME").map(|home| Path::new(&home).join(DEFAULT_MODELS_FOLDER))
        })
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The catalog reads, each family has parts, and a part's name is unique
    /// in its family.
    #[test]
    fn the_catalog_reads_and_names_its_parts_once() {
        let catalog = read_catalog().unwrap();
        assert!(!catalog.families.is_empty());
        for family in &catalog.families {
            assert!(!family.parts.is_empty(), "{}", family.name);
            for (index, part) in family.parts.iter().enumerate() {
                let again = family.parts[index + 1..]
                    .iter()
                    .any(|other| other.name == part.name);
                assert!(!again, "{}: {} twice", family.name, part.name);
                assert!(!part.files.is_empty() && part.bytes > 0, "{}", part.name);
                assert!(!list_repositories(part).is_empty(), "{}", part.name);
            }
        }
    }

    /// Each part downloads from the repositories of the files that the
    /// Library checks for it, and fetches each of those files: no exclude
    /// pattern leaves one out, and an include pattern, if any, takes it.
    #[test]
    fn a_part_downloads_the_files_that_the_library_checks() {
        let catalog = read_catalog().unwrap();
        for part in catalog.families.iter().flat_map(|family| &family.parts) {
            let mut fetched: Vec<String> = part
                .download
                .iter()
                .map(|fetch| fetch.repository.clone())
                .collect();
            fetched.sort();
            let mut checked = list_repositories(part);
            checked.sort();
            assert_eq!(fetched, checked, "{}", part.name);
            for file in &part.files {
                let fetch = part.download.iter().find(|fetch| {
                    file.strip_prefix(&fetch.repository)
                        .and_then(|rest| rest.strip_prefix('/'))
                        .is_some_and(|path| {
                            let taken = fetch.include.is_empty()
                                || fetch
                                    .include
                                    .iter()
                                    .any(|pattern| match_name(pattern, path));
                            taken && !fetch.exclude.iter().any(|pattern| pattern == path)
                        })
                });
                assert!(fetch.is_some(), "{}: nothing fetches {file}", part.name);
            }
        }
    }

    /// Each model of the catalog has a name, names parts of its own family,
    /// and has an entry with its checkpoint's folder.
    #[test]
    fn a_models_parts_are_those_of_its_family() {
        let catalog = read_catalog().unwrap();
        for family in &catalog.families {
            let ids: Vec<&str> = family.parts.iter().map(|part| part.id.as_str()).collect();
            for model in &family.models {
                assert!(
                    !model.name.is_empty(),
                    "{}: a model without a name",
                    family.name
                );
                for need in &model.needs {
                    assert!(
                        ids.contains(&need.as_str()),
                        "{}: needs {need}",
                        family.name
                    );
                }
                assert!(
                    model.entry.get("model").and_then(Value::as_str).is_some(),
                    "{}: an entry without its model",
                    family.name
                );
            }
            for (index, part) in family.parts.iter().enumerate() {
                let again = family.parts[index + 1..]
                    .iter()
                    .any(|other| other.id == part.id);
                assert!(!again, "{}: {} twice", family.name, part.id);
            }
        }
    }

    #[test]
    fn a_pattern_matches_names_and_ends_of_paths() {
        assert!(match_name(
            "*-00001-of-*.safetensors",
            "set-00001-of-00006.safetensors"
        ));
        assert!(!match_name(
            "*-00001-of-*.safetensors",
            "set-00002-of-00006.safetensors"
        ));
        assert!(match_name("config.json", "config.json"));
        assert!(!match_name("config.json", "config.jsonl"));
        let path = Path::new("/disk/models/maker/set/q/set-00001-of-00006.safetensors");
        assert_eq!(
            strip_pattern(path, "maker/set/q/*-00001-of-*.safetensors"),
            Some(PathBuf::from("/disk/models"))
        );
        assert_eq!(strip_pattern(path, "maker/other/q/*.safetensors"), None);
        // the models folder comes from an entry that keeps a part under it
        let catalog = read_catalog().unwrap();
        let part = &catalog.families[0].parts[0];
        let entry = format!("/disk/models/{}", part.folder.as_ref().unwrap());
        let settings = serde_json::json!({"models": [{"model": "/elsewhere/x"}, {"model": entry}]});
        assert_eq!(
            find_models_folder(None, settings.as_object(), &catalog),
            Some(PathBuf::from("/disk/models"))
        );
        let named = Some(PathBuf::from("/named"));
        assert_eq!(
            find_models_folder(named.clone(), settings.as_object(), &catalog),
            named
        );
        let arguments = ["eremite-app".to_string(), "--models".into(), "/m".into()];
        assert_eq!(find_models_argument(&arguments), Some(PathBuf::from("/m")));
    }

    /// A part lies on disk once its files are there and its index's shards
    /// too; a part with some of them lies there in part.
    #[test]
    fn a_part_lies_on_disk_with_its_files_and_shards() {
        let folder =
            std::env::temp_dir().join(format!("eremite-library-test-{}", std::process::id()));
        let checkpoint = folder.join("maker/model");
        std::fs::create_dir_all(&checkpoint).unwrap();
        let part = Part {
            id: "checkpoint".into(),
            name: "Checkpoint".into(),
            note: String::new(),
            folder: Some("maker/model".into()),
            files: vec![
                "maker/model/config.json".into(),
                "maker/model/model.safetensors.index.json".into(),
            ],
            download: Vec::new(),
            fills: Vec::new(),
            bytes: 1,
        };
        let missing = read_part_disk(&folder, &part);
        std::fs::write(checkpoint.join("config.json"), "{}").unwrap();
        let index = r#"{"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}"#;
        std::fs::write(checkpoint.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(checkpoint.join("one.safetensors"), "1234").unwrap();
        let partial = read_part_disk(&folder, &part);
        std::fs::write(checkpoint.join("two.safetensors"), "5678").unwrap();
        let whole = read_part_disk(&folder, &part);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(missing.state, PartState::Missing);
        assert_eq!(partial.state, PartState::Partial);
        assert_eq!(whole.state, PartState::OnDisk);
        let all = (2 + index.len() + 8) as u64;
        assert_eq!(whole.bytes, all);
    }

    #[test]
    fn a_size_shows_three_figures_in_its_unit() {
        assert_eq!(format_disk_bytes(510_000_000_000), "510 GB");
        assert_eq!(format_disk_bytes(20_200_000_000), "20.2 GB");
        assert_eq!(format_disk_bytes(46_000_000), "46.0 MB");
        assert_eq!(format_disk_bytes(3_900_000_000), "3.9 GB");
        assert_eq!(format_disk_bytes(1_210_000_000_000), "1.2 TB");
    }
}
