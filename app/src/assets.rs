//! The app's icons: SVG files of Lucide 0.468.0, a free set of icons, held in
//! the app from app/icons, where their license lies beside them. A view names
//! an icon by its path, such as icons/server.svg.

use std::borrow::Cow;

use gpui::{AssetSource, Result, SharedString};

/// Each icon's path, as views name it, and its file's bytes.
static ICONS: [(&str, &[u8]); 8] = [
    ("icons/box.svg", include_bytes!("../icons/box.svg")),
    (
        "icons/chevron-down.svg",
        include_bytes!("../icons/chevron-down.svg"),
    ),
    ("icons/copy.svg", include_bytes!("../icons/copy.svg")),
    (
        "icons/folder-open.svg",
        include_bytes!("../icons/folder-open.svg"),
    ),
    (
        "icons/rotate-ccw.svg",
        include_bytes!("../icons/rotate-ccw.svg"),
    ),
    ("icons/server.svg", include_bytes!("../icons/server.svg")),
    (
        "icons/square-terminal.svg",
        include_bytes!("../icons/square-terminal.svg"),
    ),
    ("icons/wrench.svg", include_bytes!("../icons/wrench.svg")),
];

/// The app's assets: its icons.
pub struct Assets;

impl AssetSource for Assets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        let icon = ICONS.iter().find(|(name, _)| *name == path);
        Ok(icon.map(|(_, bytes)| Cow::Borrowed(*bytes)))
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let names = ICONS.iter().map(|(name, _)| *name);
        Ok(names
            .filter(|name| name.starts_with(path))
            .map(SharedString::from)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each icon loads by its path, and is an SVG.
    #[test]
    fn each_icon_loads_by_its_path() {
        for (name, _) in &ICONS {
            let bytes = Assets.load(name).unwrap().unwrap();
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.contains("<svg"), "{name}");
        }
        assert!(Assets.load("icons/none.svg").unwrap().is_none());
        assert_eq!(Assets.list("icons/").unwrap().len(), ICONS.len());
    }
}
