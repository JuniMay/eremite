//! Explicit user choices. An editor receives a path, never the contents of the file.
use super::*;

/// Destination bound to the control that opened the chooser.
#[derive(Clone)]
pub(super) enum Target {
    /// Scan metadata in the selected models directory.
    Library,
    /// Replace a single file field.
    File(Entity<TextField>),
    /// Replace a single directory field.
    Folder(Entity<TextField>),
}
impl Target {
    /// Use the platform's single-selection dialog with the correct item type.
    fn options(&self) -> gpui::PathPromptOptions {
        let files = matches!(self, Self::File(_));
        gpui::PathPromptOptions {
            files,
            directories: !files,
            multiple: false,
            prompt: Some(
                match self {
                    Self::File(_) => "Choose file",
                    Self::Folder(_) => "Choose folder",
                    Self::Library => "Add folder",
                }
                .into(),
            ),
        }
    }
}
/// A single outstanding dialog or metadata scan per window.
#[derive(Default)]
pub(super) struct Chooser {
    /// Prevent overlapping scans and late results.
    pub busy: bool,
    /// Only consumed by self-closing replays. Cancellation is the default.
    #[cfg(any(test, feature = "snapshots"))]
    pub answer: Option<Result<Option<PathBuf>, ()>>,
    /// The kind of chooser requested during a replay.
    #[cfg(any(test, feature = "snapshots"))]
    pub asked_for_file: Option<bool>,
}
impl Desktop {
    /// Launch only in response to a user action. Replays cannot open a system panel.
    pub(super) fn choose_path(&mut self, target: Target, cx: &mut Context<Self>) {
        if self.chooser.busy {
            return;
        }
        let options = target.options();
        #[cfg(any(test, feature = "snapshots"))]
        if self.replay_copy.is_some() {
            self.chooser.asked_for_file = Some(options.files);
            let response = self.chooser.answer.take().unwrap_or(Ok(None));
            self.receive_path(target, response, cx);
            return;
        }
        self.chooser.busy = true;
        let dialog = cx.prompt_for_paths(options);
        cx.spawn(async move |entity, cx| {
            let response = match dialog.await {
                Ok(Ok(paths)) => Ok(paths.and_then(|p| p.into_iter().next())),
                _ => Err(()),
            };
            let _ = entity.update(cx, |s, cx| {
                s.chooser.busy = false;
                s.receive_path(target, response, cx);
                cx.notify()
            });
        })
        .detach();
    }
    /// Cancellation leaves the previous selection intact.
    fn receive_path(
        &mut self,
        target: Target,
        response: Result<Option<PathBuf>, ()>,
        cx: &mut Context<Self>,
    ) {
        let path = match response {
            Ok(Some(path)) => path,
            Ok(None) => return,
            Err(()) => {
                self.message = Some("Could not open the chooser. Try again.".into());
                return;
            }
        };
        match target {
            Target::File(field) | Target::Folder(field) => {
                let Some(text) = path.to_str() else {
                    self.message = Some("This path cannot be shown as text.".into());
                    return;
                };
                field.update(cx, |f, cx| f.set(text, cx));
            }
            Target::Library => self.scan_folder(path, cx),
        }
    }
    /// Retain the full list when changing only the destination for new transfers.
    pub(super) fn select_destination(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.library.folders.contains(&path) && path != self.library.root {
            self.reconcile(self.library.folders.clone(), path, false, cx);
        }
    }
    /// Removing a reference never changes files or the configured server models.
    pub(super) fn forget_folder(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        if path == self.library.root {
            return;
        }
        let mut folders = self.library.folders.clone();
        folders.retain(|p| p != path);
        self.reconcile(folders, self.library.root.clone(), false, cx);
    }
    /// Refresh all known folders or inspect just the one newly added.
    pub(super) fn scan_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let mut folders = self.library.folders.clone();
        let refresh = folders.contains(&path);
        if !refresh {
            folders.push(path);
        }
        self.reconcile(folders, self.library.root.clone(), refresh, cx)
    }
    /// Changes of membership and destination reuse existing directory indexes.
    fn reconcile(
        &mut self,
        folders: Vec<PathBuf>,
        root: PathBuf,
        refresh: bool,
        cx: &mut Context<Self>,
    ) {
        if self.chooser.busy {
            return;
        }
        if !self.downloads.is_empty()
            && (root != self.library.root || folders.len() < self.library.folders.len())
        {
            self.message = Some("Pause active downloads before changing folders.".into());
            return;
        }
        #[cfg(any(test, feature = "snapshots"))]
        if self.replay_copy.is_some() {
            self.use_library(Library {
                root,
                folders,
                entries: self.library.entries.clone(),
                ..Default::default()
            });
            return;
        }
        self.chooser.busy = true;
        let index = self.library.index.clone();
        let job =
            cx.background_spawn(async move { Library::indexed(folders, root, index, refresh) });
        cx.spawn(async move |entity, cx| {
            let result = job.await;
            let _ = entity.update(cx, |s, cx| {
                s.chooser.busy = false;
                s.use_library(result);
                cx.notify();
            });
        })
        .detach();
    }
}
