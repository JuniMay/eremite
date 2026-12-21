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
                if files {
                    "Choose file"
                } else {
                    "Choose folder"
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
    pub answer: Option<Result<Option<PathBuf>, ()>>,
    /// The kind of chooser requested during a replay.
    pub asked_for_file: Option<bool>,
}
impl Desktop {
    /// Launch only in response to a user action. Replays cannot open a system panel.
    pub(super) fn choose_path(&mut self, target: Target, cx: &mut Context<Self>) {
        if self.chooser.busy {
            return;
        }
        let options = target.options();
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
    /// Use the same read-only scan on refresh and when switching model folders.
    pub(super) fn scan_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.chooser.busy {
            return;
        }
        if self.replay_copy.is_some() && path != self.library.root {
            self.use_library(Library {
                root: path,
                entries: self.library.entries.clone(),
                error: None,
            });
            return;
        }
        self.chooser.busy = true;
        let job = cx.background_spawn(async move { Library::open(path) });
        cx.spawn(async move |entity, cx| {
            let library = job.await;
            let _ = entity.update(cx, |s, cx| {
                s.chooser.busy = false;
                s.use_library(library);
                cx.notify()
            });
        })
        .detach()
    }
}
