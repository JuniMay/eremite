//! Derive tag choices from the configuration and unsaved edits, without opening a cache.
use super::*;
use eremite_app::connection::expand_home;
use std::{collections::BTreeMap, path::Path};

/// One model entry, including its selected expert override when present.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Assignment {
    /// Path distinguishes equal checkpoint names in different folders.
    pub path: PathBuf,
    /// Name in requests is also searchable when the user has supplied one.
    alias: String,
    /// Single file or complete stem of the selected shard set.
    pub experts: Option<String>,
    /// A draft is visible before the user saves it.
    pub pending: bool,
    /// True when the owning checkpoint can be inspected in this Library.
    pub installed: bool,
}

impl Assignment {
    /// Display the checkpoint name, including any revision or quantization suffix.
    pub fn checkpoint(&self) -> String {
        self.path
            .file_name()
            .unwrap_or(self.path.as_os_str())
            .to_string_lossy()
            .into_owned()
    }
    /// Match technical identifiers and aliases without changing the case-sensitive tag itself.
    fn matches(&self, query: &str) -> bool {
        self.alias.to_lowercase().contains(query)
            || self.path.to_string_lossy().to_lowercase().contains(query)
            || self
                .experts
                .as_ref()
                .is_some_and(|v| v.to_lowercase().contains(query))
    }
}

/// A tag is listed once even when several models reference it.
#[derive(Clone, Default)]
pub(crate) struct Group {
    /// The exact saved or pending name, used verbatim on selection.
    pub name: String,
    /// Includes configured models outside the current inventory.
    pub models: Vec<Assignment>,
}

impl Group {
    /// Search the owners as well as their tag.
    pub fn matches(&self, query: &str) -> bool {
        self.name.to_lowercase().contains(query) || self.models.iter().any(|m| m.matches(query))
    }

    /// Disambiguate identical checkpoint names using their configured paths.
    pub fn label(&self, owner: &Assignment) -> String {
        let name = owner.checkpoint();
        if self
            .models
            .iter()
            .any(|m| m.path != owner.path && m.path.file_name() == owner.path.file_name())
        {
            owner.path.display().to_string()
        } else {
            name
        }
    }
}

/// In-memory choices for a single opening of the tag picker.
#[derive(Default)]
pub(crate) struct Catalog {
    /// Sorted exact tags from the configuration and form.
    pub groups: BTreeMap<String, Group>,
}

impl Catalog {
    /// A pending edit replaces its own row, while a saved name remains selectable until save.
    fn add(
        &mut self,
        name: String,
        path: PathBuf,
        alias: &str,
        source: Variant<'_>,
        pending: bool,
        installed: bool,
    ) {
        if !tag::valid(&name) {
            return;
        }
        let experts = if let Some(file) = source.experts {
            let stem = tag::shard(file).map_or(file, |(stem, _, _)| stem);
            Some(
                Path::new(stem)
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            )
        } else {
            source.native_format.map(str::to_uppercase)
        };
        let group = self.groups.entry(name.clone()).or_insert_with(|| Group {
            name,
            models: vec![],
        });
        let owner = Assignment {
            path,
            alias: alias.to_owned(),
            experts,
            pending,
            installed,
        };
        if let Some(old) = group
            .models
            .iter_mut()
            .find(|other| other.path == owner.path)
        {
            // The assignment already exists even if its alias or expert selection changed.
            old.alias = owner.alias;
            old.experts = owner.experts;
        } else {
            group.models.push(owner);
        }
    }

    /// Read all named entries, even if the Library cannot currently see their folders.
    pub fn collect(forms: &settings::Forms, library: &Library) -> Self {
        let mut out = Self::default();
        let installed = library
            .installed()
            .filter(|(_, m)| m.supports_setting("state_tag"))
            .map(|(_, m)| (library.root.join(&m.dir), m))
            .collect::<BTreeMap<_, _>>();
        if let Some(models) = forms
            .loaded
            .as_ref()
            .and_then(|c| c.get("models"))
            .and_then(|v| v.as_array())
        {
            for entry in models {
                let Some(folder) = entry["model"].as_str() else {
                    continue;
                };
                let path = expand_home(folder);
                let local = installed.get(&path);
                let tag = entry["state_tag"].as_str();
                // Unknown models may not support a cache. Do not fabricate automatic names.
                if local.is_none() && tag.is_none() {
                    continue;
                }
                let routed = local.is_some_and(|m| m.supports_setting("experts"));
                let source = Variant {
                    checkpoint: folder,
                    native_format: routed.then_some(tag::FLASH_NATIVE),
                    experts: entry["experts"].as_str(),
                };
                out.add(
                    source.resolve(tag),
                    path,
                    entry["id"].as_str().unwrap_or_default(),
                    source,
                    false,
                    local.is_some(),
                );
            }
        }
        // New entries and edits come from the same sparse form that Save validates.
        for (path, m) in installed {
            let prefix = format!("models/{}/", m.dir);
            let changed = |key: &str| {
                let field = format!("{prefix}{key}");
                forms.reset.contains(&field)
                    || forms.values.get(&field) != forms.baseline.get(&field)
            };
            let configured = forms.tag_override(m);
            let edited_tag = changed("state_tag") && configured.is_some();
            if !edited_tag
                && (forms.get(&format!("{prefix}serve"), "") == "off"
                    || !["serve", "state_tag", "experts", "id"]
                        .iter()
                        .any(|key| changed(key)))
            {
                continue;
            }
            let variant = forms.variant(m);
            out.add(
                variant.resolve(configured),
                path,
                &forms.model_id(m),
                variant,
                true,
                true,
            );
        }
        out
    }
}
