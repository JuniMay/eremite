//! Desktop settings are separate from server and model configuration.
use super::*;
use serde::Serialize;
use std::{fs, io::Write, path::Path};

/// Resolve the model root used at startup and during a command-line inventory.
pub(super) fn models_folder(args: &[String], config: Option<&Path>) -> Result<PathBuf, String> {
    use eremite_app::{catalog, config::read_settings_file};
    let named = catalog::find_models_argument(args);
    let root = config.and_then(|p| read_settings_file(p).ok());
    catalog::find_models_folder(named, root.as_ref(), &catalog::read_catalog()?)
        .ok_or_else(|| "Select a models directory with --models".into())
}

/// Only user choices are persisted. Missing fields follow the current defaults.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Options {
    /// Expanded sidebar transparency in percentage points.
    transparency: Option<u8>,
    /// Follow the platform font if no interface override is set.
    interface: Option<String>,
    /// Follow the platform fixed-width face unless explicitly changed.
    code: Option<String>,
    /// Dark interface for this desktop profile.
    dark: bool,
    /// Leading treatment for overflowing views.
    scroll_edge: ScrollEdge,
    /// Model directories in the order the user added them.
    folders: Vec<PathBuf>,
    /// Single destination for future downloads.
    destination: Option<PathBuf>,
    /// Preserve options from other versions.
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

/// Remember the exact input so external changes are never silently overwritten.
pub(super) struct Store {
    /// The file beside the configured server file, or a separate preview file.
    path: PathBuf,
    /// Last successfully read or saved document.
    original: Option<Vec<u8>>,
    /// Current choices.
    options: Options,
}
impl Store {
    /// Missing files use defaults. Malformed files remain untouched.
    pub fn open(path: PathBuf) -> Result<Self, String> {
        let original = read(&path)?;
        let options = original
            .as_ref()
            .map(|bytes| serde_json::from_slice::<Options>(bytes))
            .transpose()
            .map_err(|_| {
                format!(
                    "Check the JSON in {} and reopen the window.",
                    path.display()
                )
            })?
            .unwrap_or_default();
        if options.transparency.is_some_and(|t| t > 100)
            || options
                .destination
                .as_ref()
                .is_some_and(|p| !options.folders.contains(p))
            || options.folders.iter().any(|p| p.as_os_str().is_empty())
        {
            return Err(format!(
                "Invalid desktop preferences in {}. Check the values and reopen.",
                path.display()
            ));
        }
        Ok(Self {
            path,
            original,
            options,
        })
    }
    /// Include an explicit launch folder without making it the saved destination.
    pub fn library(&self, fallback: PathBuf, explicit: bool) -> Library {
        let mut folders = self.options.folders.clone();
        let root = if explicit {
            fallback
        } else {
            self.options
                .destination
                .clone()
                .or_else(|| folders.first().cloned())
                .unwrap_or(fallback)
        };
        if !folders.contains(&root) {
            folders.push(root.clone())
        }
        Library::scan(folders, root)
    }
    /// Replace one small file after a committed change, never on every drag frame.
    fn save(&mut self, next: Options) -> Result<(), String> {
        if next == self.options {
            return Ok(());
        }
        if read(&self.path)? != self.original {
            return Err(
                "Desktop preferences changed on disk. Reopen the window before saving.".into(),
            );
        }
        let mut bytes = serde_json::to_vec_pretty(&next).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        let temp = self.path.with_extension("json.new");
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|e| format!("Could not create {}: {e}", temp.display()))?;
        let written = file.write_all(&bytes);
        drop(file);
        if let Err(reason) = written.and_then(|_| fs::rename(&temp, &self.path)) {
            let _ = fs::remove_file(&temp);
            return Err(format!("Could not save {}: {reason}", self.path.display()));
        }
        self.original = Some(bytes);
        self.options = next;
        Ok(())
    }
}
/// Read only the desktop file. A missing file is a normal first launch.
fn read(path: &Path) -> Result<Option<Vec<u8>>, String> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("Cannot read {}: {e}", path.display())),
    }
}
impl Desktop {
    /// Apply after window creation so font availability comes from the window's text system.
    pub(super) fn attach_store(&mut self, result: Result<Store, String>, win: &Window, cx: &App) {
        let store = match result {
            Ok(s) => s,
            Err(e) => {
                self.message = Some(e);
                return;
            }
        };
        let options = &store.options;
        self.d.backdrop = usize::from(options.dark);
        sync_appearance(cx, options.dark);
        if let Some(value) = options.transparency {
            let slider = &mut self.appearance.slider;
            slider.choose(value.into());
            slider.position = eremite_gpui::motion::Spring::at(value.into());
        }
        self.appearance.edge = options.scroll_edge;
        self.typography
            .restore(win, options.interface.as_deref(), options.code.as_deref());
        self.store = Some(store);
    }
    /// Update one group of preferences without persisting unrelated launch overrides.
    fn update_preferences(&mut self, update: impl FnOnce(&Self, &mut Options)) {
        let Some(store) = &self.store else { return };
        let mut next = store.options.clone();
        update(self, &mut next);
        if let Some(store) = &mut self.store
            && let Err(error) = store.save(next)
        {
            self.message = Some(error);
        }
    }

    /// Save the selected appearance after the user commits a change.
    pub(super) fn save_appearance(&mut self) {
        self.update_preferences(|view, next| {
            next.dark = view.d.dark();
            next.transparency = Some(view.appearance.slider.selected as u8);
            next.scroll_edge = view.appearance.edge;
            next.interface = view.typography.preference(FontRole::Interface);
            next.code = view.typography.preference(FontRole::Code);
        });
    }

    /// Commit membership and destination together only after successful reconciliation.
    pub(super) fn save_folders(&mut self) {
        self.update_preferences(|view, next| {
            next.folders.clone_from(&view.library.folders);
            next.destination = Some(view.library.root.clone());
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A standalone inventory must find the same catalog as the desktop without connecting.
    #[test]
    fn startup_inventory_obeys_the_selected_profile() {
        let fixture = Fixture::new("inventory");
        let config = fixture.0.join("server.json");
        let library = fixture.0.join("local");
        let catalog = eremite_app::catalog::read_catalog().unwrap();
        let checkpoint = library.join(catalog.families[0].parts[0].folder.as_ref().unwrap());
        fs::write(&config, "{}").unwrap();
        fs::write(
            fixture.0.join("models.json"),
            serde_json::json!({"models":[{"model":checkpoint}]}).to_string(),
        )
        .unwrap();
        let mut args = vec!["--inventory".to_string()];
        assert_eq!(models_folder(&args, Some(&config)).unwrap(), library);
        args.extend([
            "--models".to_owned(),
            fixture.0.to_string_lossy().into_owned(),
        ]);
        assert_eq!(models_folder(&args, Some(&config)).unwrap(), fixture.0);
        assert!(!fixture.file().exists());
    }
    /// Own the fixture even if a check exits early.
    struct Fixture(PathBuf);
    impl Fixture {
        /// Create an empty per-test directory, rejecting any prior occupant.
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("eremite-desktop-{}-{name}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        /// Isolated preference path.
        fn file(&self) -> PathBuf {
            self.0.join("desktop.json")
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap()
        }
    }
    /// Older profiles retain their other choices when the retired edge falls back to Fade.
    #[test]
    fn retired_shadow_loads_as_fade() {
        let fixture = Fixture::new("edge");
        let path = fixture.file();
        let legacy = br#"{"scroll_edge":"shadow","dark":true,"transparency":21,"extra":42}"#;
        fs::write(&path, legacy).unwrap();
        let mut store = Store::open(path.clone()).unwrap();
        assert_eq!(store.options.scroll_edge, ScrollEdge::Fade);
        assert_eq!(fs::read(&path).unwrap(), legacy);
        let mut options = store.options.clone();
        options.transparency = Some(22);
        store.save(options).unwrap();
        let saved: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert_eq!(saved["scroll_edge"], "fade");
        assert_eq!(saved["dark"], true);
        assert_eq!(saved["extra"], 42);
        assert_eq!(
            ScrollEdge::ALL.as_slice(),
            [ScrollEdge::Fade, ScrollEdge::Line]
        );
    }
    /// The first run writes nothing. A new instance restores the exact choices.
    #[test]
    fn polish_preferences_round_trip() {
        let fixture = Fixture::new("saved");
        let a = fixture.0.join("one");
        let b = fixture.0.join("two");
        let c = fixture.0.join("command-line");
        for p in [&a, &b, &c] {
            fs::create_dir(p).unwrap()
        }
        let mut store = Store::open(fixture.file()).unwrap();
        assert!(!fixture.file().exists());
        let choices = Options {
            transparency: Some(16),
            interface: Some("Test host".into()),
            code: Some("Test mono".into()),
            dark: true,
            scroll_edge: ScrollEdge::Line,
            folders: vec![a.clone(), b.clone()],
            destination: Some(b.clone()),
            ..Default::default()
        };
        store.save(choices.clone()).unwrap();
        let reopened = Store::open(fixture.file()).unwrap();
        assert!(reopened.options == choices);
        assert_eq!(reopened.library(c.clone(), false).root, b);
        assert_eq!(reopened.library(c.clone(), true).root, c);
        assert_eq!(
            Store::open(fixture.file()).unwrap().options.destination,
            Some(b)
        );
        assert!(!fixture.file().with_extension("json.new").exists())
    }
    /// Exercise the window integration with its own temporary profile. Reopening must
    /// not rewrite it, depend on a server, or expose a directory that was removed.
    #[cfg(feature = "snapshots")]
    #[test]
    fn polish_window_reopens_independent_choices() {
        let fixture = Fixture::new("window");
        let a = fixture.0.join("a");
        let b = fixture.0.join("b");
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        for first in [true, false] {
            let mut cx = gpui::TestAppContext::single();
            cx.skip_drawing();
            let store = Store::open(fixture.file()).unwrap();
            let library = store.library(a.clone(), false);
            let window = cx.add_window(|w, cx| {
                let mut view = Desktop::new(library, true, w, cx);
                view.attach_store(Ok(store), w, cx);
                view
            });
            window
                .update(&mut cx, |view, _, cx| {
                    if first {
                        assert!(!fixture.file().exists());
                        view.appearance.slider.choose(27.);
                        view.appearance.edge = ScrollEdge::Line;
                        view.save_appearance();
                        view.scan_folder(b.clone(), cx);
                        view.select_destination(b.clone(), cx);
                        view.forget_folder(&a, cx);
                    }
                    assert_eq!(view.library.folders.as_slice(), std::slice::from_ref(&b));
                    assert_eq!(view.library.root, b);
                    assert_eq!(view.appearance.edge, ScrollEdge::Line);
                    assert_eq!(view.appearance.slider.selected, 27.);
                    assert!(view.live.is_none() && a.is_dir() && b.is_dir());
                })
                .unwrap()
        }
    }
    /// Existing bad data, competing changes and incomplete writes cannot be overwritten.
    #[test]
    fn polish_preferences_recovery() {
        let fixture = Fixture::new("recovery");
        let path = fixture.file();
        for data in [
            "not json",
            r#"{"transparency":101}"#,
            r#"{"destination":"none","folders":[]}"#,
        ] {
            fs::write(&path, data).unwrap();
            assert!(Store::open(path.clone()).is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), data);
        }
        fs::write(&path, br#"{"other":7}"#).unwrap();
        let mut store = Store::open(path.clone()).unwrap();
        let mut next = store.options.clone();
        next.dark = true;
        let staging = path.with_extension("json.new");
        fs::write(&staging, "occupied").unwrap();
        assert!(store.save(next.clone()).is_err());
        assert_eq!(fs::read_to_string(&staging).unwrap(), "occupied");
        fs::remove_file(staging).unwrap();
        store.save(next.clone()).unwrap();
        assert_eq!(Store::open(path.clone()).unwrap().options.extra["other"], 7);
        fs::write(&path, "{}").unwrap();
        assert!(store.save(Options::default()).is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), "{}");
    }
    /// A destination switch and an addition keep existing folder indexes. Explicit refresh
    /// detects changed manifests, replaced files of equal size and missing directories.
    #[test]
    fn polish_incremental_indexes() {
        let fixture = Fixture::new("index");
        let a = fixture.0.join("one");
        let b = fixture.0.join("two");
        let c = fixture.0.join("extra");
        for root in [&a, &b, &c] {
            fs::create_dir(root).unwrap();
        }
        let config = a.join("config.json");
        fs::write(&config, br#"{"model_type":"lfm3_vl"}"#).unwrap();
        let weights = a.join("model.safetensors");
        fs::write(&weights, [1]).unwrap();
        let folders = vec![a.clone(), b.clone()];
        let first = Library::scan(folders.clone(), a.clone());
        let installed = |lib: &Library| lib.installed().any(|(_, m)| Path::new(&m.dir) == a);
        assert!(installed(&first));
        let mut added = folders.clone();
        added.push(c.clone());
        let extended = Library::indexed(added, b.clone(), first.index.clone(), false);
        for path in &folders {
            assert!(std::sync::Arc::ptr_eq(
                first.index[path].as_ref().unwrap(),
                extended.index[path].as_ref().unwrap()
            ));
        }
        let reversed = Library::indexed(folders.clone(), b.clone(), extended.index, false);
        assert!(c.exists() && !reversed.index.contains_key(&c));
        let staged = a.join("tmp");
        fs::write(&staged, br#"{"model_type":"unknown"}"#).unwrap();
        assert_eq!(
            fs::metadata(&config).unwrap().len(),
            fs::metadata(&staged).unwrap().len()
        );
        fs::rename(staged, &config).unwrap();
        let after = Library::indexed(folders.clone(), b.clone(), reversed.index, true);
        assert!(!installed(&after));
        fs::write(&config, br#"{"model_type":"lfm3_vl"}"#).unwrap();
        fs::remove_file(&weights).unwrap();
        let removed = Library::indexed(folders.clone(), b.clone(), after.index, true);
        assert!(!installed(&removed));
        fs::write(&weights, [1, 2]).unwrap();
        fs::remove_dir(&b).unwrap();
        let missing = Library::indexed(folders.clone(), a.clone(), removed.index, true);
        assert!(missing.error.is_some() && installed(&missing));
        fs::create_dir(&b).unwrap();
        let recovered = Library::indexed(folders, a, missing.index, true);
        assert!(recovered.error.is_none())
    }
}
