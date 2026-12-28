//! Build the pending form from the two configuration files. Save only changed keys.
use super::*;
use eremite_app::{
    clients,
    config::{
        self, SettingKind, SettingSpec,
        models_page::{MODEL_SETTINGS, resolve_model_default},
        server_page::SERVER_SETTINGS,
        tools_page::TOOL_SETTINGS,
    },
    connection::expand_home,
    serving,
};
use serde_json::{Map, Value};
type Object = Map<String, Value>;

/// A page's persisted values use the server's constraints and JSON types.
fn parse(spec: &SettingSpec, value: &str, limit: usize) -> Result<Option<Value>, String> {
    let v = value.trim();
    if v.is_empty() && !spec.takes_default() {
        return Err("required".into());
    }
    if spec.key == "state_tag" && !v.is_empty() && !eremite_core::saved::tag::valid(v) {
        return Err("Use a short, single-line label".into());
    }
    match spec.kind {
        SettingKind::Switch { .. } => match v {
            "on" => Ok(Some(true.into())),
            "off" => Ok(Some(false.into())),
            _ => Err("on or off".into()),
        },
        SettingKind::DraftLimit => match v.parse::<usize>() {
            Ok(0) => Ok(None),
            Ok(n) if n <= limit => Ok(Some(n.into())),
            _ => Err(format!("enter 0 to {limit}")),
        },
        SettingKind::Choice { values } => values
            .iter()
            .filter_map(|v| serde_json::from_str::<Value>(v).ok())
            .find(|item| item.as_str() == Some(v))
            .map(Some)
            .ok_or("select a listed value".into()),
        _ if matches!(
            (spec.key, v),
            ("api_key_file", "EREMITE_API_KEY")
                | ("state_tag", "")
                | ("experts", "Checkpoint")
                | ("lora", "None")
        ) =>
        {
            Ok(None)
        }
        kind => config::read_setting_text(kind, v),
    }
}
/// Load the catalog template only when enabling a new checkpoint.
fn template(model: &library::Model, root: &std::path::Path) -> Result<Object, String> {
    if let Some(raw) = model.entry.as_object() {
        return serving::resolve_entry(root, raw);
    }
    Ok(Object::from_iter([(
        "model".into(),
        root.join(&model.dir).display().to_string().into(),
    )]))
}
/// A saved boolean is represented by a switch, all other values by their editor text.
fn display(value: &Value) -> String {
    if let Some(v) = value.as_bool() {
        return if v { "on" } else { "off" }.into();
    }
    config::write_setting_text(value)
}
impl settings::Forms {
    /// Apply a change set after validating all edited values.
    fn patch(
        &self,
        prefix: &str,
        specs: &[SettingSpec],
        out: &mut Object,
        model: Option<&library::Model>,
    ) -> Result<(), String> {
        for spec in specs {
            let key = format!("{prefix}{}", spec.key);
            let current = self.values.get(&key);
            if self.reset.contains(&key) && current.is_none() {
                out.shift_remove(spec.key);
                continue;
            }
            if self.baseline.get(&key) == current && !self.reset.contains(&key) {
                continue;
            }
            let field = current.map_or("", String::as_str);
            match parse(spec, field, model.map_or(0, |m| m.drafts))
                .map_err(|reason| format!("{} ({reason})", spec.label))?
            {
                Some(value) => {
                    if let Some(m) = model
                        && !m.supports_setting(spec.key)
                    {
                        return Err(format!("{} does not support {}", m.name, spec.label));
                    }
                    out.insert(spec.key.into(), value);
                }
                None => {
                    out.shift_remove(spec.key);
                }
            }
        }
        Ok(())
    }
    /// Resolve only installed entries and leave unavailable folders and unrelated keys untouched.
    fn merged(&self, library: &Library) -> Result<(Object, bool), String> {
        let mut result = self
            .loaded
            .clone()
            .ok_or("Settings could not be read. Fix the files and reopen.")?;
        self.patch("server/", &SERVER_SETTINGS, &mut result, None)?;
        self.patch("tools/", &TOOL_SETTINGS, &mut result, None)?;
        let mut removed = false;
        for (_, m) in library.installed() {
            let prefix = format!("models/{}/", m.dir);
            let path = library.root.join(&m.dir);
            let index = serving::find_entry(&result, &path);
            let list = result
                .get_mut("models")
                .and_then(Value::as_array_mut)
                .ok_or("Expected a models list")?;
            if !self.served(m) {
                if let Some(idx) = index {
                    list.remove(idx);
                    removed = true
                } else if self.values.iter().any(|(key, v)| {
                    key.starts_with(&prefix)
                        && !key.ends_with("/serve")
                        && self.baseline.get(key) != Some(v)
                }) {
                    return Err(format!("Enable {} to save its settings", m.name));
                }
                continue;
            }
            let entry = if let Some(index) = index {
                list[index].as_object_mut().ok_or("Invalid model entry")?
            } else {
                list.push(Value::Object(template(m, library.source(m))?));
                list.last_mut().unwrap().as_object_mut().unwrap()
            };
            self.patch(&prefix, &MODEL_SETTINGS, entry, Some(m))?;
            // A formerly separate entry must be resolved by editing or resetting its tag.
            if entry.contains_key("state_sharing") {
                let key = format!("{prefix}state_tag");
                if !self.reset.contains(&key) && self.values.get(&key) == self.baseline.get(&key) {
                    return Err(format!(
                        "{} uses the old cache setting. Reset its Cache tag for automatic naming or enter a tag to share.",
                        m.name
                    ));
                }
                entry.shift_remove("state_sharing");
            }
        }
        // Keep settings outside this inventory intact, but never save a dangling reference
        // after disabling or renaming the decision model selected in this window.
        if let Some(id) = result.get("search_ranking_model").and_then(Value::as_str) {
            let known = library.installed().any(|(_, m)| {
                m.kind == "Decision"
                    && self
                        .baseline
                        .get(&format!("models/{}/id", m.dir))
                        .is_some_and(|previous| previous.eq_ignore_ascii_case(id))
            });
            let available = library.installed().any(|(_, m)| {
                m.kind == "Decision" && self.served(m) && self.model_id(m).eq_ignore_ascii_case(id)
            });
            let changed = self.baseline.get("tools/search_ranking_model")
                != self.values.get("tools/search_ranking_model");
            if (known || changed) && !available {
                return Err(format!(
                    "Choose an enabled decision model or SearXNG in Tools. {id} is unavailable."
                ));
            }
        }
        Ok((result, removed))
    }
}
impl Desktop {
    /// Compute defaults with the same local identities after a scan and on initial load.
    fn model_values(&self, root: &Object) -> HashMap<String, String> {
        let mut values = HashMap::new();
        for (i, m) in self.library.installed() {
            let path = self.library.root.join(&m.dir);
            let existing = serving::find_entry(root, &path);
            let prefix = format!("models/{}/", m.dir);
            values.insert(
                format!("{prefix}serve"),
                if existing.is_some() { "on" } else { "off" }.to_owned(),
            );
            let entry = existing
                .and_then(|index| root["models"][index].as_object().cloned())
                .or_else(|| template(m, self.library.source(m)).ok())
                .unwrap_or_default();
            for spec in &MODEL_SETTINGS {
                let default = || {
                    if spec.key == "id" {
                        return m.default_id();
                    }
                    // An empty editor value follows the checkpoint and selected experts.
                    if spec.key == "state_tag" {
                        return String::new();
                    }
                    if spec.key == "lookup" && m.kind == "Audio" {
                        return "off".into();
                    }
                    resolve_model_default(
                        spec,
                        &path.to_string_lossy(),
                        &entry,
                        root,
                        self.served(i),
                    )
                };
                values.insert(
                    format!("{prefix}{}", spec.key),
                    entry.get(spec.key).map(display).unwrap_or_else(default),
                );
            }
        }
        values
    }
    /// Add only newly discovered fields. Existing editors, pending resets and baseline values survive.
    pub(super) fn extend_forms(&mut self) {
        let Some(root) = self.forms.loaded.as_ref() else {
            return;
        };
        for (key, value) in self.model_values(root) {
            if !self.forms.baseline.contains_key(&key) && !self.forms.reset.contains(&key) {
                self.forms.baseline.insert(key.clone(), value.clone());
                self.forms.values.entry(key).or_insert(value);
            }
        }
    }
    /// Populate a clean draft without reading any session text or key contents.
    pub(super) fn load_forms(&mut self) {
        let Some(l) = &self.live else { return };
        let root = match config::read_settings_file(&l.path) {
            Ok(root) => root,
            Err(e) => {
                self.message = Some(e);
                return;
            }
        };
        let mut values = HashMap::new();
        for (prefix, specs) in [
            ("server", SERVER_SETTINGS.as_slice()),
            ("tools", TOOL_SETTINGS.as_slice()),
        ] {
            for spec in specs {
                let value = root.get(spec.key).map(display).unwrap_or_else(|| {
                    if spec.key == "search_ranking_model" {
                        String::new()
                    } else {
                        spec.default.into()
                    }
                });
                values.insert(format!("{prefix}/{}", spec.key), value);
            }
        }
        values.extend(self.model_values(&root));
        let client_file = clients::find_clients_file(&l.path);
        match clients::read_client_settings(&client_file) {
            Ok(config) => {
                let home = config
                    .codex
                    .home
                    .unwrap_or_else(|| clients::DEFAULT_CODEX_HOME.into());
                let path = expand_home(&home).join("config.toml");
                values.insert("clients/home".into(), home);
                if let Ok(toml) = std::fs::read_to_string(path)
                    && let Ok(doc) = clients::parse_codex_config(&toml)
                    && let Some(c) = clients::read_codex_document(&doc)
                {
                    if let Some(id) = c.model {
                        values.insert("clients/model".into(), id);
                    }
                    for (name, on) in [("images", c.image_tool), ("web", c.web_search)] {
                        values.insert(
                            format!("clients/{name}"),
                            if on { "on" } else { "off" }.into(),
                        );
                    }
                }
            }
            Err(error) => self.message = Some(error),
        }
        self.forms = settings::Forms {
            loaded: Some(root),
            baseline: values.clone(),
            values,
            ..Default::default()
        };
    }
    /// Reset only optional overrides. No file changes until the user saves.
    pub(super) fn reset_page(&mut self) {
        let prefix = self.scope(self.page);
        let specs = match self.page {
            SETTINGS => SERVER_SETTINGS.as_slice(),
            6 => MODEL_SETTINGS.as_slice(),
            7 => TOOL_SETTINGS.as_slice(),
            _ => &[],
        };
        for spec in specs.iter().filter(|s| s.bulk_resettable()) {
            let key = format!("{prefix}{}", spec.key);
            self.forms.enabled.remove(&key);
            self.forms.fields.remove(&key);
            self.forms.values.remove(&key);
            self.forms.reset.insert(key);
        }
        if self.page == CLIENTS {
            self.forms.fields.retain(|k, _| !k.starts_with(&prefix));
            self.forms.values.retain(|k, _| !k.starts_with(&prefix));
        }
        self.message = Some("Defaults selected. Save to apply.".into())
    }
    /// Recheck the baseline before replacing a file that another editor may have changed.
    pub(super) fn save_forms(&mut self, _cx: &mut Context<Self>) -> bool {
        let Some(l) = &self.live else { return false };
        let result = (|| -> Result<(), String> {
            let (current, removing) = self.forms.merged(&self.library)?;
            if removing && !self.forms.removing {
                self.forms.removing = true;
                return Err(
                    "Save again to remove disabled model entries and their overrides.".into(),
                );
            }
            let latest = config::read_settings_file(&l.path)?;
            if Some(&latest) != self.forms.loaded.as_ref() {
                return Err("Settings changed on disk. Reopen before saving.".into());
            }
            if current != latest {
                config::write_settings_file(&l.path, current)?;
            }
            let home = self.forms.get("clients/home", clients::DEFAULT_CODEX_HOME);
            if self
                .forms
                .baseline
                .get("clients/home")
                .is_some_and(|h| h != home)
            {
                let file = clients::find_clients_file(&l.path);
                let mut choices = clients::read_client_settings(&file)?;
                choices.codex.home = Some(home.into());
                clients::write_client_settings(&file, &choices)?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                if let Some(l) = &mut self.live {
                    l.refresh_checks()
                }
                let client_choices: Vec<_> = self
                    .forms
                    .values
                    .iter()
                    .filter(|(key, _)| {
                        key.starts_with("clients/") && key.as_str() != "clients/home"
                    })
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                self.load_forms();
                self.forms.values.extend(client_choices);
                self.message = Some(
                    if self.page == CLIENTS {
                        "Client home saved. Use Set up Codex to write its configuration."
                    } else {
                        "Saved. Restart to apply server changes."
                    }
                    .into(),
                );
                true
            }
            Err(error) => {
                self.message = Some(error);
                false
            }
        }
    }
    /// Build the launcher using the path to the key, never the key itself.
    fn launcher(&self) -> String {
        let home = self.forms.get("clients/home", clients::DEFAULT_CODEX_HOME);
        let key = self.forms.get("server/api_key_file", "");
        clients::write_launch_function(
            home,
            (!key.is_empty() && key != "EREMITE_API_KEY").then_some(key),
        )
    }
    /// Client writes happen only from explicit client actions.
    fn apply_client(&mut self, profile: bool) -> Result<String, String> {
        if profile {
            let shell = std::env::var("SHELL").map_err(|_| "No login shell")?;
            let path = clients::find_shell_profile(&shell, &expand_home("~/"))
                .ok_or("Use Copy launcher with this shell")?;
            clients::add_to_profile(&path, &self.launcher())?;
            return Ok(format!("Saved {}", path.display()));
        }
        let home = self.forms.get("clients/home", clients::DEFAULT_CODEX_HOME);
        let model = self
            .forms
            .get("clients/model", &self.client_default())
            .to_owned();
        if model.is_empty() || home.is_empty() {
            return Err("Choose a client home and chat model".into());
        }
        let settings = clients::CodexConfig {
            model,
            base_url: format!("http://{}", self.forms.address()),
            image_tool: self.forms.get("clients/images", "off") == "on",
            web_search: self.forms.get("clients/web", "off") == "on",
        };
        clients::write_codex_home(&expand_home(home), &settings, clients::CodexLines::All)?;
        Ok(format!("Updated {home}/config.toml"))
    }
    /// Show the commands that the client profile will receive.
    pub(super) fn client_actions(&self, y: f32, w: f32, cx: &Context<Self>) -> (Div, f32) {
        let m = ui();
        let pad = m.margin;
        let lines = self.launcher();
        let height = m.command_height(lines.lines().count());
        let mut panel = self
            .card([0., y, w, height])
            .child(strong(
                [pad, pad, w / 2. - pad, m.line],
                "Codex",
                m.heading,
                self.colors.ink,
            ))
            .child(
                self.typography
                    .literal(
                        [w / 2., pad, w / 2. - pad, m.line],
                        format!("http://{}/v1", self.forms.address()),
                        self.colors.sub,
                    )
                    .justify_end(),
            );
        for (i, line) in lines.lines().enumerate() {
            panel = panel.child(
                text(
                    [pad, pad + m.band + i as f32 * m.line, w - 2. * pad, m.line],
                    line.to_owned(),
                    m.caption,
                    self.colors.sub,
                )
                .font_family(self.typography.code.clone()),
            );
        }
        for (i, title) in ["Set up Codex", "Copy launcher", "Add to profile"]
            .iter()
            .enumerate()
        {
            panel = panel.child(self.button(
                m.buttons(w, height - pad - m.control, 3, i),
                ("clients", i),
                title,
                i == 0,
                move |s, cx| {
                    s.message = Some(if i == 1 {
                        let value = s.launcher();
                        if let Some(out) = &mut s.replay_copy {
                            *out = value
                        } else {
                            cx.write_to_clipboard(gpui::ClipboardItem::new_string(value))
                        }
                        "Launcher copied".into()
                    } else {
                        s.apply_client(i == 2).unwrap_or_else(|e| e)
                    })
                },
                cx,
            ));
        }
        (panel, height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    /// Automatic tags are display values only, even after saving another model setting.
    #[cfg(feature = "snapshots")]
    #[test]
    fn automatic_tag_stays_out_of_the_models_file() {
        crate::mock::preview(|view, cx, _| {
            view.update(cx, |s, _| {
                let model = &s.library.entries[2];
                let file =
                    json!({"models":[{"model":s.library.root.join(&model.dir),"id":"alias"}]});
                let root = file.as_object().unwrap();
                let baseline = s.model_values(root);
                let mut draft = settings::Forms {
                    loaded: Some(root.clone()),
                    values: baseline.clone(),
                    baseline,
                    ..Default::default()
                };
                draft
                    .values
                    .insert(format!("models/{}/ctx", model.dir), "8192".into());
                let (saved, removed) = draft.merged(&s.library).unwrap();
                assert!(!removed);
                let entry = &saved["models"][0];
                assert_eq!(entry["ctx"], 8192);
                assert_eq!(entry["id"], "alias");
                assert!(entry.get("state_tag").is_none());
            });
        });
    }

    /// A real edit should not serialize display defaults or remove unknown settings.
    #[test]
    fn pending_server_changes_preserve_models_and_other_keys() {
        let root = json!({"port":8000,"future":42,"models":[{"model":"other","id":"preserved"}]});
        let mut form = settings::Forms {
            loaded: root.as_object().cloned(),
            ..Default::default()
        };
        let lib = Library {
            root: PathBuf::new(),
            entries: vec![],
            error: None,
            index: Default::default(),
            folders: Vec::new(),
        };
        form.values.insert("server/port".into(), "8201".into());
        form.values
            .insert("tools/search_timeout".into(), "0.5".into());
        let (out, remove) = form.merged(&lib).unwrap();
        assert!(!remove);
        assert_eq!(out["models"], root["models"]);
        assert_eq!(out["port"], 8201);
        assert_eq!(out["future"], 42);
        assert_eq!(out["search_timeout"], 0.5);
        form.values.insert("server/port".into(), "0".into());
        assert!(form.merged(&lib).is_err());
    }
    /// Saving a disabled decision model cannot leave the search service with an invalid model ID.
    #[test]
    fn ranker_must_be_reselected_if_its_model_is_disabled() {
        let model = library::Model {
            name: "Ranker".into(),
            dir: "rank".into(),
            kind: "Decision".into(),
            model_type: Some("lfm3_vl".into()),
            drafts: 0,
            supported: true,
            state: Presence::Present,
            parts: vec![],
            bytes: 1,
            entry: Value::Null,
        };
        let library = Library {
            entries: vec![model],
            ..Default::default()
        };
        let mut draft=settings::Forms{loaded:json!({"models":[{"model":"rank","id":"decision"}],"search_ranking_model":"decision"}).as_object().cloned(),..Default::default()};
        draft
            .baseline
            .insert("models/rank/serve".into(), "on".into());
        draft
            .baseline
            .insert("models/rank/id".into(), "decision".into());
        draft
            .baseline
            .insert("tools/search_ranking_model".into(), "decision".into());
        draft.values = draft.baseline.clone();
        draft
            .values
            .insert("models/rank/serve".into(), "off".into());
        assert!(draft.merged(&library).is_err());
        draft.values.remove("tools/search_ranking_model");
        let (out, removed) = draft.merged(&library).unwrap();
        assert!(removed && !out.contains_key("search_ranking_model"));
    }
    /// The model editor writes a path under the chosen library and applies the checkpoint cap.
    #[test]
    fn pending_model_changes_preserve_types_and_require_removal_confirmation() {
        let model = library::Model {
            name: "Sample".into(),
            dir: "local".into(),
            kind: "Chat".into(),
            model_type: Some("deepseek_v41".into()),
            drafts: 3,
            supported: true,
            state: Presence::Present,
            bytes: 1,
            parts: vec![],
            entry: Value::Null,
        };
        let lib = Library {
            root: "models".into(),
            entries: vec![model],
            error: None,
            index: Default::default(),
            folders: Vec::new(),
        };
        let mut form = settings::Forms {
            loaded: json!({"models":[]}).as_object().cloned(),
            ..Default::default()
        };
        form.values.insert("models/local/serve".into(), "on".into());
        form.values.insert("models/local/draft".into(), "4".into());
        assert!(form.merged(&lib).is_err());
        form.values.insert("models/local/draft".into(), "2".into());
        form.values
            .insert("models/local/fp8_kv".into(), "on".into());
        let mut qwen = lib.entries[0].clone();
        qwen.model_type = Some("qwen4_moe".into());
        let qwen_lib = Library {
            root: lib.root.clone(),
            entries: vec![qwen],
            error: None,
            index: Default::default(),
            folders: Vec::new(),
        };
        let (out, _) = form.merged(&qwen_lib).unwrap();
        assert_eq!(out["models"][0]["fp8_kv"], true);
        assert!(form.merged(&lib).is_err());
        form.values
            .insert("models/local/experts".into(), "/tmp/q2.gguf".into());
        assert!(form.merged(&qwen_lib).is_err());
        assert!(
            form.merged(&lib).is_err(),
            "a model cannot take both FP8 KV and GGUF experts"
        );
        form.values.remove("models/local/fp8_kv");
        let (out, remove) = form.merged(&lib).unwrap();
        assert!(!remove);
        assert_eq!(
            out["models"][0],
            json!({"model":lib.root.join("local"),"draft":2,
                   "experts":"/tmp/q2.gguf"})
        );
        let tag_key = "models/local/state_tag".to_owned();
        form.values.insert(tag_key.clone(), "my chat".to_owned());
        let (named, _) = form.merged(&lib).unwrap();
        assert!(named["models"][0].get("state_sharing").is_none());
        assert_eq!(named["models"][0]["state_tag"], "my chat");
        let mut obsolete = named.clone();
        obsolete["models"][0]["state_sharing"] = "separate".into();
        form.loaded = Some(obsolete);
        form.baseline.insert(tag_key.clone(), "my chat".into());
        assert!(form.merged(&lib).unwrap_err().contains("Reset"));
        form.reset.insert(tag_key.clone());
        form.values.insert(tag_key.clone(), String::new());
        let (reset, _) = form.merged(&lib).unwrap();
        assert!(reset["models"][0].get("state_sharing").is_none());
        assert!(reset["models"][0].get("state_tag").is_none());
        form.reset.remove(&tag_key);
        form.loaded = Some(named);
        form.baseline.insert(tag_key.clone(), "my chat".into());
        form.values.insert(tag_key.clone(), String::new());
        let (automatic, _) = form.merged(&lib).unwrap();
        assert!(automatic["models"][0].get("state_tag").is_none());
        form.values.remove(&tag_key);
        form.baseline.remove(&tag_key);
        form.loaded = Some(out);
        form.baseline
            .insert("models/local/experts".into(), "/tmp/q2.gguf".into());
        form.values
            .insert("models/local/experts".into(), "Checkpoint".into());
        let (out, _) = form.merged(&lib).unwrap();
        assert!(out["models"][0].get("experts").is_none());
        form.loaded = Some(out.clone());
        form.values
            .insert("models/local/serve".into(), "off".into());
        let (out, remove) = form.merged(&lib).unwrap();
        assert!(remove);
        assert_eq!(out["models"], json!([]))
    }
}
