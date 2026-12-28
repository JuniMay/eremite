//! Selection and reader state for the disconnected side of the shared States page.
mod store;
#[cfg(test)]
mod tests;

use super::{Desktop, ui, visual::strong};
use eremite_core::{decoding::Vocabulary, view::status::Session};
use gpui::{Context, Div, prelude::*};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
use store::{Entry, Locked};

/// A local vocabulary chosen for viewing, independent of saved cache ownership.
struct Tokenizer {
    /// Installed checkpoint folder, stable across inventory reordering.
    folder: PathBuf,
    /// Model family for older indexes without a recorded layout.
    family: String,
    /// Same name as the entry in the model picker.
    name: String,
}

/// The offline list never contains token IDs or transcript text.
#[derive(Default)]
pub(super) struct Saved {
    /// Pending disk selection during server shutdown or a locked refresh.
    pub(super) resume: Option<u64>,
    /// The exact folder the currently displayed list describes.
    folder: Option<PathBuf>,
    /// Valid committed entries under the last lock.
    entries: Vec<Entry>,
    /// Viewing overrides keyed by saved group, kept only in memory.
    choices: HashMap<String, Tokenizer>,
    /// The common model picker is choosing a local tokenizer.
    pub(super) choosing: bool,
    /// One explicit confirmation bound to that inventory.
    armed: Option<u64>,
    /// A background scan or an already confirmed removal.
    pub busy: bool,
    /// Status or reason that actions are unavailable.
    problem: Option<String>,
}

impl Saved {
    /// Entries with the same group key occupy a single range.
    fn groups(&self) -> impl Iterator<Item = &[Entry]> {
        self.entries.chunk_by(|a, b| a.identity == b.identity)
    }
    /// Keep full identities distinct even when two models have similar names.
    fn group(&self, i: usize) -> &[Entry] {
        self.groups().nth(i).unwrap_or_default()
    }
    /// Number of model groups available to the shared model selector.
    pub(super) fn count(&self) -> usize {
        self.groups().count()
    }
    /// Show the model name when known, and a stable distinct label otherwise.
    pub(super) fn label(&self, slot: usize) -> String {
        if let Some(p) = self.group(slot).first().and_then(|s| s.profile.as_ref()) {
            if p.model == p.tag {
                return p.model.clone();
            }
            return format!("{} ({})", p.model, p.tag);
        }
        format!("Unidentified {}", slot + 1)
    }
    /// Only a named record knows the original context capacity.
    pub(super) fn capacity(&self, model: usize, session: usize) -> u64 {
        self.group(model)
            .get(session)
            .and_then(|e| e.profile.as_ref())
            .map_or(0, |p| p.context_length)
    }
    /// The decoder belongs to the viewing control. It never renames the saved group.
    pub(super) fn picker_label(&self, slot: usize, failed: bool) -> Option<&str> {
        let entry = self.group(slot).first()?;
        self.choices
            .get(&entry.identity)
            .map(|choice| choice.name.as_str())
            .or_else(|| (entry.profile.is_none() || failed).then_some("Choose tokenizer…"))
    }

    /// Match the chosen folder even if the inventory order has changed.
    pub(super) fn chosen_folder(&self, slot: usize) -> Option<&Path> {
        let entry = self.group(slot).first()?;
        Some(&self.choices.get(&entry.identity)?.folder)
    }
    /// Project local records onto the same model sessions as the status endpoint.
    pub(super) fn sessions(&self, slot: usize) -> Vec<Session> {
        self.group(slot).iter().map(Entry::session).collect()
    }
    /// First click arms the exact row. A second click takes the checked plan.
    fn confirm(&mut self, id: u64) -> Option<Entry> {
        if self.busy || self.problem.is_some() {
            return None;
        }
        let item = self.entries.iter().find(|item| item.id == id)?;
        if self.armed.take() != Some(id) {
            self.armed = Some(id);
            return None;
        }
        Some(item.clone())
    }
    /// Navigation, refresh and reconnection cancel a pending confirmation.
    pub fn cancel(&mut self) {
        self.armed = None;
    }
    /// Escape consumes the armed state before leaving the page.
    pub fn cancel_armed(&mut self) -> bool {
        self.armed.take().is_some()
    }
}
impl Desktop {
    /// Offline access requires an explicitly stopped server and a saved configuration.
    pub(super) fn saved_available(&self) -> bool {
        use eremite_app::server_run::ServerRun;
        !self.running
            && self.live.as_ref().is_none_or(|l| {
                matches!(l.run, ServerRun::Stopped | ServerRun::Failed { .. }) && !l.owns_child()
            })
    }
    /// A disk ID is scoped to its store. Never carry it to a different directory.
    pub(super) fn selected_disk(&self) -> Option<u64> {
        if !self.canvas.reader_open {
            return None;
        }
        if self.page == super::SAVED {
            return self
                .saved
                .group(self.model)
                .get(self.session)
                .map(|entry| entry.id);
        }
        if self.page != super::MODELS {
            return None;
        }
        let status = &self
            .live
            .as_ref()?
            .monitor
            .status
            .models
            .get(self.model)?
            .status;
        if !self.same_store(status) {
            return None;
        }
        status.sessions.get(self.session)?.saved_id
    }
    /// A different server profile may reuse a disk number.
    pub(super) fn same_store(&self, status: &eremite_core::view::status::ModelStatus) -> bool {
        let Some(root) = self
            .saved
            .folder
            .clone()
            .or_else(|| self.saved_folder().ok())
        else {
            return false;
        };
        status
            .state_disk
            .as_ref()
            .is_some_and(|disk| Path::new(&disk.dir) == root)
    }
    /// Follow an exact saved ID only after a new inventory is ready.
    fn restore_disk_selection(&mut self) {
        let Some(id) = self.saved.resume.take() else {
            return;
        };
        if self.page != super::SAVED {
            return;
        }
        let location = self.saved.groups().enumerate().find_map(|(model, group)| {
            group
                .iter()
                .position(|entry| entry.id == id)
                .map(|session| (model, session))
        });
        if let Some((model, session)) = location {
            self.model = model;
            self.session = session;
            self.canvas.reader_open = true;
        }
    }
    /// Wait for the server to release ownership before switching to local reads.
    pub(super) fn resume_saved(&mut self, cx: &mut Context<Self>) {
        if self.saved.resume.is_some() && self.saved_available() && !self.saved.busy {
            self.go(super::SAVED);
            self.refresh_saved(cx);
        }
    }
    /// Read the persisted location. Unsaved edits must never redirect a deletion.
    fn saved_folder(&self) -> Result<PathBuf, String> {
        let settings = self
            .forms
            .loaded
            .as_ref()
            .ok_or("No saved server settings")?;
        let name = match settings.get("state_dir") {
            None => "~/.eremite/states",
            Some(value) => value.as_str().ok_or("Invalid state folder")?,
        };
        let folder = eremite_app::connection::expand_home(name);
        if !folder.is_absolute() {
            return Err("Use an absolute saved-state folder".into());
        }
        Ok(folder)
    }
    /// Explicit refresh and confirmed deletion use exactly the same locked reader.
    pub(super) fn refresh_saved(&mut self, cx: &mut Context<Self>) {
        self.read_saved(None, cx)
    }
    /// Reacquire the directory lock after confirmation and recheck every reference.
    fn read_saved(&mut self, remove: Option<Entry>, cx: &mut Context<Self>) {
        if self.saved.busy || !self.saved_available() {
            return;
        }
        if remove.is_none() {
            self.saved.resume = self.selected_disk().or(self.saved.resume);
        }
        self.reset_saved_canvas();
        let folder = match self.saved_folder() {
            Ok(dir) => dir,
            Err(e) => {
                self.saved = Saved {
                    problem: Some(e),
                    ..Default::default()
                };
                return;
            }
        };
        if remove.is_some() && self.saved.folder.as_ref() != Some(&folder) {
            self.saved = Saved {
                problem: Some("The state folder changed. Refresh first.".into()),
                ..Default::default()
            };
            return;
        }
        let deleted = remove.is_some();
        self.saved = Saved {
            choices: std::mem::take(&mut self.saved.choices),
            resume: self.saved.resume,
            folder: Some(folder.clone()),
            busy: true,
            ..Default::default()
        };
        let job = cx.background_spawn(async move {
            if !deleted && !folder.try_exists().map_err(|e| e.to_string())? {
                return Ok(Vec::new());
            }
            let store = Locked::acquire(&folder)?;
            if let Some(entry) = remove {
                store.remove(&entry)?;
            }
            store.inventory()
        });
        cx.spawn(async move |weak, cx| {
            let result = job.await;
            let _ = weak.update(cx, |s, cx| {
                s.saved.busy = false;
                if s.saved_available() {
                    match result {
                        Ok(entries) => {
                            s.saved.entries = entries;
                            s.model = s.model.min(s.saved.count().saturating_sub(1));
                            s.restore_disk_selection();
                            if deleted {
                                s.message = Some("Saved state removed".into());
                            }
                        }
                        Err(e) => s.saved.problem = Some(e),
                    }
                }
                cx.notify()
            });
        })
        .detach();
    }

    /// A new checkpoint or a new scan invalidates the old selection and confirmation.
    fn reset_saved_canvas(&mut self) {
        self.saved.cancel();
        self.invalidate_session();
        self.close_reader();
        self.canvas = Default::default();
        self.session = 0;
    }

    /// An empty store or a failed lock never displays stale tree data.
    pub(super) fn saved_status(&self, w: f32) -> (Div, f32) {
        let m = ui();
        let message = if self.saved.busy {
            "Checking saved states…"
        } else {
            self.saved
                .problem
                .as_deref()
                .unwrap_or("No saved states in this folder")
        };
        let width = w - 2. * m.margin;
        let h = m.band + 2. * m.margin;
        let path = self
            .saved
            .folder
            .as_ref()
            .map_or_else(|| "Saved KV cache".into(), |p| p.display().to_string());
        let card = self
            .card([0., 0., w, h])
            .child(strong(
                [m.margin, m.margin, width, m.content],
                message.to_owned(),
                m.body,
                if self.saved.problem.is_some() {
                    self.colors.error
                } else {
                    self.colors.ink
                },
            ))
            .child(self.typography.literal(
                [m.margin, m.margin + m.content, width, m.line],
                path,
                self.colors.sub,
            ));
        (card, h)
    }
    /// A manual choice is for viewing only and cannot reassign a cache.
    pub(super) fn choose_tokenizer(&mut self, index: usize, cx: &mut Context<Self>) {
        let Some(item) = self
            .library
            .entries
            .get(index)
            .filter(|m| m.ready() && m.kind == "Chat")
        else {
            return;
        };
        let Some(entry) = self.saved.group(self.model).first() else {
            return;
        };
        self.saved.choices.insert(
            entry.identity.clone(),
            Tokenizer {
                folder: self.library.root.join(&item.dir),
                family: item.model_type.clone().unwrap_or_default(),
                name: item.name.clone(),
            },
        );
        self.invalidate_session();
        self.load_saved_text(cx)
    }

    /// Prefer the chosen vocabulary. A recorded family always determines the role syntax.
    fn decoder(&self, entry: &Entry) -> Option<(PathBuf, String)> {
        let profile = entry.profile.as_ref();
        if let Some(choice) = self.saved.choices.get(&entry.identity) {
            let family = profile.map_or(&choice.family, |p| &p.layout.family);
            return Some((choice.folder.clone(), family.clone()));
        }
        let p = profile?;
        let (_, model) = self
            .library
            .installed()
            .find(|(_, m)| self.library.root.join(&m.dir) == Path::new(&p.checkpoint))
            .or_else(|| {
                self.library
                    .installed()
                    .find(|(_, m)| self.forms.model_id(m) == p.model)
            })?;
        Some((self.library.root.join(&model.dir), p.layout.family.clone()))
    }

    /// Verify the selected file under the lock, then decode off the window thread.
    pub(super) fn load_saved_text(&mut self, cx: &mut Context<Self>) {
        if self.page != super::SAVED || !self.canvas.reader_open || self.session_data.started() {
            return;
        }
        let Some(entry) = self.saved.group(self.model).get(self.session) else {
            return;
        };
        let id = entry.id;
        let digest = entry.digest;
        let mapping = entry.profile.as_ref().map(|profile| profile.token_map);
        let Some((path, family)) = self.decoder(entry) else {
            self.session_data
                .failure("Choose an installed tokenizer to view this state.");
            return;
        };
        let Some(folder) = self.saved.folder.clone() else {
            return;
        };
        let task = cx.background_spawn(async move {
            let ids = Locked::acquire(&folder)?.tokens(id, digest)?;
            let vocab = Vocabulary::open(&path)?;
            if mapping.is_some_and(|expected| expected != vocab.mapping()) {
                return Err("Token mapping differs. Choose a matching tokenizer.".into());
            }
            vocab.read(id, &ids, &family)
        });
        self.fetch_text((entry.identity.clone(), id), entry.tokens, task, cx);
    }
    /// Extra information is subordinate to the common conversation reader.
    pub(super) fn storage_caption(&self) -> String {
        let Some(entry) = self.saved.group(self.model).get(self.session) else {
            return String::new();
        };
        format!(
            "{} reclaimable ({} snapshots, {} shared files)",
            eremite_app::catalog::format_disk_bytes(entry.exclusive()),
            entry.snapshots.len(),
            entry.shared.len()
        )
    }
    /// Never infer a deletion target from a runtime session number.
    pub(super) fn remove_saved(&mut self, id: u64, cx: &mut Context<Self>) {
        if self.page == super::SAVED
            && self.saved_available()
            && self
                .saved
                .group(self.model)
                .get(self.session)
                .is_some_and(|e| e.id == id)
            && let Some(plan) = self.saved.confirm(id)
        {
            self.read_saved(Some(plan), cx)
        }
    }
    /// The confirmation belongs only to the highlighted disk state.
    pub(super) fn removal_pending(&self, id: u64) -> bool {
        self.saved.armed == Some(id)
    }
}
