//! The Settings window's Models page: the models of the settings file, each
//! with its name and what it does.

use serde_json::{Map, Value};

use super::IconShape;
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_entry_has_a_name_and_its_served_model() {
        let settings = json!({"models": [
            {"model": "/m/first/", "experts": "/m/experts.gguf"},
            {"model": "/m/second", "id": "named"}
        ]});
        let entries = list_model_entries(settings.as_object().unwrap());
        assert_eq!(entries[1].id.as_deref(), Some("named"));
        // without a status, a name comes from the id, else the folder
        assert_eq!(entries[0].name(None), "first");
        assert_eq!(entries[1].name(None), "named");
        let served = [ServedModel {
            id: "served".into(),
            folder: "/m/first/".into(),
            ..ServedModel::default()
        }];
        let first = find_served_model(&served, &entries[0].folder);
        assert_eq!(entries[0].name(first), "served");
        assert!(find_served_model(&served, &entries[1].folder).is_none());
    }
}
