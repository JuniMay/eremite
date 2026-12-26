//! Serving the catalog's models: the entry of each in the models file's
//! list, made from the catalog's entry with its paths under the models
//! folder. Settings adds a model's entry to serve it, and removes the entry to
//! stop serving it.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::catalog::{Catalog, CatalogModel, PATH_KEYS, PartState, find_files, read_part_disk};
use crate::config::{read_settings_file, write_settings_file};
use crate::connection::expand_home;

/// A model of the catalog whose parts lie on disk, so that the server can
/// serve it.
#[derive(Clone, Debug, PartialEq)]
pub struct Servable {
    /// Its name, as the catalog gives it.
    pub name: String,
    /// Its checkpoint's folder under the models folder.
    pub folder: PathBuf,
    /// Its entry, with its paths under the models folder, or why the
    /// catalog's entry does not resolve there.
    pub entry: Result<Map<String, Value>, String>,
}

/// Returns `template`, a catalog model's entry, with its paths under
/// `models`, the models folder: a * in a path stands for the first name on
/// disk that matches it. Fails when no file matches such a path.
pub fn resolve_entry(
    models: &Path,
    template: &Map<String, Value>,
) -> Result<Map<String, Value>, String> {
    let mut entry = Map::new();
    for (key, value) in template {
        let resolved = match value.as_str() {
            Some(path) if PATH_KEYS.contains(&key.as_str()) => {
                let full = if path.contains('*') {
                    let found = find_files(models, path).into_iter().next();
                    found.ok_or_else(|| format!("no file in the models folder matches {path}"))?
                } else {
                    models.join(path)
                };
                Value::String(full.to_string_lossy().into_owned())
            }
            _ => value.clone(),
        };
        entry.insert(key.clone(), resolved);
    }
    Ok(entry)
}

/// Returns the checkpoint's folder of `model` under `models`, the models
/// folder: its entry's model.
fn find_model_folder(models: &Path, model: &CatalogModel) -> PathBuf {
    let folder = model.entry.get("model").and_then(Value::as_str);
    models.join(folder.unwrap_or_default())
}

/// Returns the place, in `settings`' models list, of the entry whose model is
/// `folder`.
pub fn find_entry(settings: &Map<String, Value>, folder: &Path) -> Option<usize> {
    let entries = settings.get("models")?.as_array()?;
    entries.iter().position(|entry| {
        let model = entry.get("model").and_then(Value::as_str);
        model.is_some_and(|model| expand_home(model) == folder)
    })
}

/// Returns the models of `catalog` whose parts all lie on disk under
/// `models`, the models folder, each with its entry.
pub fn list_servable(catalog: &Catalog, models: &Path) -> Vec<Servable> {
    let mut servable = Vec::new();
    for family in &catalog.families {
        for model in &family.models {
            let on_disk = model.needs.iter().all(|need| {
                let part = family.parts.iter().find(|part| &part.id == need);
                part.is_some_and(|part| read_part_disk(models, part).state == PartState::OnDisk)
            });
            if on_disk {
                servable.push(Servable {
                    name: model.name.clone(),
                    folder: find_model_folder(models, model),
                    entry: resolve_entry(models, &model.entry),
                });
            }
        }
    }
    servable
}

/// Returns whether `entry`, an entry of the settings file, holds settings
/// that `servable`'s entry does not. An entry of no servable model counts as
/// its own.
pub fn holds_own_settings(entry: &Value, servable: Option<&Servable>) -> bool {
    match servable.and_then(|servable| servable.entry.as_ref().ok()) {
        Some(own) => *entry != Value::Object(own.clone()),
        None => true,
    }
}

/// Adds `entry` at the end of the list of the models file beside the
/// settings file at `path`.
pub fn add_entry(path: &Path, entry: Map<String, Value>) -> Result<(), String> {
    let mut settings = read_settings_file(path)?;
    match settings.get_mut("models") {
        Some(Value::Array(models)) => models.push(Value::Object(entry)),
        _ => {
            settings.insert("models".into(), Value::Array(vec![Value::Object(entry)]));
        }
    }
    write_settings_file(path, settings)
}

/// A file on disk that can fill a setting of a model's entry.
#[derive(Clone, Debug, PartialEq)]
pub struct FillChoice {
    /// What its choice says.
    pub name: String,
    /// The file's path, under the models folder.
    pub path: PathBuf,
}

/// Returns the files under `models`, the models folder, that can fill `key`
/// in the entry of the catalog's model named `name`: the fills of the parts
/// that the model needs and of its optional parts, in its family's order,
/// for the files that lie on disk. A * in a fill's path stands for the first
/// name on disk that matches it.
pub fn list_fill_choices(
    catalog: &Catalog,
    models: &Path,
    (name, key): (&str, &str),
) -> Vec<FillChoice> {
    let found = catalog.families.iter().find_map(|family| {
        let model = family.models.iter().find(|model| model.name == name)?;
        Some((family, model))
    });
    let Some((family, model)) = found else {
        return Vec::new();
    };
    family
        .parts
        .iter()
        .filter(|part| model.needs.contains(&part.id) || model.options.contains(&part.id))
        .flat_map(|part| &part.fills)
        .filter(|fill| fill.key == key)
        .filter_map(|fill| {
            let path = if fill.path.contains('*') {
                find_files(models, &fill.path).into_iter().next()?
            } else {
                models.join(&fill.path)
            };
            path.exists().then(|| FillChoice {
                name: fill.name.clone(),
                path,
            })
        })
        .collect()
}

/// Removes the entry whose model is `folder` from the list of the models
/// file beside the settings file at `path`.
pub fn remove_entry(path: &Path, folder: &Path) -> Result<(), String> {
    let mut settings = read_settings_file(path)?;
    let index = find_entry(&settings, folder)
        .ok_or_else(|| format!("the models file serves no model in {}", folder.display()))?;
    if let Some(Value::Array(models)) = settings.get_mut("models") {
        models.remove(index);
    }
    write_settings_file(path, settings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::read_catalog;

    /// A model whose parts lie on disk can be served: its entry joins the
    /// models file, which its first entry makes, and leaves it again; an
    /// entry that gains a setting of its own holds settings that the
    /// catalog's does not.
    #[test]
    fn a_servable_model_joins_and_leaves_the_models_file() {
        let folder =
            std::env::temp_dir().join(format!("eremite-serve-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let models = folder.join("models");
        let path = folder.join("server.json");
        let catalog = read_catalog().unwrap();
        // the catalog's family whose one model needs one part: a checkpoint
        let family = catalog
            .families
            .iter()
            .find(|family| family.parts.len() == 1 && family.models.len() == 1)
            .unwrap();
        for file in &family.parts[0].files {
            let file = models.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            // an index names no shards here
            std::fs::write(&file, r#"{"weight_map": {}}"#).unwrap();
        }
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(&path, r#"{"port": 8010}"#).unwrap();
        let servable = list_servable(&catalog, &models);
        let model = servable
            .iter()
            .find(|servable| servable.name == family.models[0].name)
            .unwrap()
            .clone();
        add_entry(&path, model.entry.clone().unwrap()).unwrap();
        let served = read_settings_file(&path).unwrap();
        let at = find_entry(&served, &model.folder);
        let entry = served["models"][0].clone();
        let mut set = entry.clone();
        set["memory"] = Value::from(4);
        remove_entry(&path, &model.folder).unwrap();
        let removed = read_settings_file(&path).unwrap();
        let settings = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(at, Some(0));
        assert_eq!(entry["model"], model.folder.to_string_lossy().as_ref());
        assert!(!holds_own_settings(&entry, Some(&model)));
        assert!(holds_own_settings(&set, Some(&model)));
        assert!(holds_own_settings(&entry, None));
        assert_eq!(removed["models"], serde_json::json!([]));
        // The settings file, which no serving changed, keeps its own text.
        assert_eq!(settings, r#"{"port": 8010}"#);
    }

    #[test]
    fn an_entry_takes_the_files_that_its_patterns_find() {
        let folder =
            std::env::temp_dir().join(format!("eremite-entry-test-{}", std::process::id()));
        let set = folder.join("maker/set");
        std::fs::create_dir_all(&set).unwrap();
        std::fs::write(set.join("set-00001-of-00002.safetensors"), "").unwrap();
        std::fs::write(set.join("set-00001-of-00002.gguf"), "").unwrap();
        let template = serde_json::json!({
            "model": "maker/model",
            "experts": "maker/set/*-00001-of-*.gguf",
            "dit": "maker/set/*-00001-of-*.safetensors",
            "variant": "fl2va/a"
        });
        let entry = resolve_entry(&folder, template.as_object().unwrap());
        let missing = serde_json::json!({"model": "m", "dit": "none/*.safetensors"});
        let none = resolve_entry(&folder, missing.as_object().unwrap());
        std::fs::remove_dir_all(&folder).unwrap();
        let entry = entry.unwrap();
        let path = |rest: &str| folder.join(rest).to_string_lossy().into_owned();
        assert_eq!(entry["model"], path("maker/model"));
        assert_eq!(entry["experts"], path("maker/set/set-00001-of-00002.gguf"));
        assert_eq!(
            entry["dit"],
            path("maker/set/set-00001-of-00002.safetensors")
        );
        // a key that names no path keeps its value
        assert_eq!(entry["variant"], "fl2va/a");
        assert!(none.is_err());
    }

    /// A model's setting chooses from the files of the parts that it needs
    /// and of its optional parts, only those on disk, and never from another
    /// model's parts in its family.
    #[test]
    fn a_setting_chooses_from_its_models_parts_on_disk() {
        let catalog: Catalog = serde_json::from_str(
            r#"{"families": [{"name": "F", "use": "", "parts": [
                {"id": "base", "name": "Base", "files": ["f/base"], "bytes": 1},
                {"id": "first", "name": "First", "files": ["f/first/*-1.bin"], "bytes": 1,
                 "fills": [{"key": "dit", "name": "First", "path": "f/first/*-1.bin"}]},
                {"id": "second", "name": "Second", "files": ["f/second/*-1.bin"], "bytes": 1,
                 "fills": [{"key": "dit", "name": "Second", "path": "f/second/*-1.bin"}]},
                {"id": "image", "name": "Image", "files": ["f/image-vae"], "bytes": 1,
                 "fills": [{"key": "vae", "name": "Image VAE", "path": "f/image-vae"}]},
                {"id": "video", "name": "Video", "files": ["f/video-vae"], "bytes": 1,
                 "fills": [{"key": "vae", "name": "Video VAE", "path": "f/video-vae"}]}
            ], "models": [
                {"name": "generator", "needs": ["base"], "options": ["first", "second"],
                 "entry": {"model": "f"}},
                {"name": "image", "needs": ["image"], "entry": {"model": "f"}}
            ]}]}"#,
        )
        .unwrap();
        let folder = std::env::temp_dir().join(format!("eremite-fill-test-{}", std::process::id()));
        let first = folder.join("f/first/set-1.bin");
        let image_vae = folder.join("f/image-vae");
        for file in [&first, &image_vae, &folder.join("f/video-vae")] {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, "").unwrap();
        }
        let networks = list_fill_choices(&catalog, &folder, ("generator", "dit"));
        let vaes = list_fill_choices(&catalog, &folder, ("image", "vae"));
        let none = list_fill_choices(&catalog, &folder, ("generator", "vae"));
        std::fs::remove_dir_all(&folder).unwrap();
        let choice = |name: &str, path: &Path| FillChoice {
            name: name.into(),
            path: path.to_path_buf(),
        };
        // Only the first network is on disk. The video VAE belongs to another model.
        assert_eq!(networks, [choice("First", &first)]);
        assert_eq!(vaes, [choice("Image VAE", &image_vae)]);
        assert_eq!(none, []);
    }

    /// The catalog's fills name their parts' own files under keys that name
    /// paths, and each model's optional parts are parts of its family.
    #[test]
    fn the_catalogs_fills_and_options_name_its_own_parts() {
        let catalog = read_catalog().unwrap();
        for family in &catalog.families {
            for part in &family.parts {
                for fill in &part.fills {
                    assert!(part.files.contains(&fill.path), "{}", fill.path);
                    assert!(PATH_KEYS.contains(&fill.key.as_str()), "{}", fill.key);
                }
            }
            for model in &family.models {
                for option in &model.options {
                    assert!(family.parts.iter().any(|part| &part.id == option));
                }
            }
        }
    }
}
