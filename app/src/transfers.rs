//! A single verified downloader for each catalog part, even when models share it.
use super::*;
use eremite_app::download::{DownloadState, PartDownload, describe_pace};
use futures::StreamExt;
/// Dropping a worker closes its event loop and reaps its subprocess.
pub(super) struct Worker {
    /// Owns exactly one download subprocess.
    process: PartDownload,
    /// Stop stale notifications on cancellation or retry.
    _events: gpui::Task<()>,
}
/// Keys include the folder so choosing another library cannot redirect a transfer.
pub(super) type Downloads = HashMap<String, Worker>;
impl Desktop {
    /// The button controls the process associated with this part.
    pub(super) fn transfer(
        &mut self,
        key: String,
        target: Option<(String, String)>,
        cx: &mut Context<Self>,
    ) {
        let progress = self.transfers.entry(key.clone()).or_default();
        if self.live.is_none() {
            if progress.fraction >= 1. {
                progress.fraction = 0.
            }
            progress.active = !progress.active;
            return;
        }
        if let Some(mut worker) = self.downloads.remove(&key) {
            worker.process.stop();
            progress.active = false;
            progress.note = Some("Paused".into());
            return;
        }
        let Some((family, part)) = target else { return };
        let (tx, mut rx) = futures::channel::mpsc::unbounded();
        let process = PartDownload::start((&family, &part), &self.library.root, tx);
        if let DownloadState::Failed(reason) = &process.state {
            self.message = Some(reason.clone());
            progress.note = Some("Could not start".into());
            return;
        }
        progress.active = true;
        progress.note = Some("Checking files".into());
        let token = key.clone();
        let root = self.library.root.clone();
        let events = cx.spawn(async move |weak, cx| {
            while let Some(event) = rx.next().await {
                let more = weak.update(cx, |s, cx| {
                    let Some(worker) = s.downloads.get_mut(&token) else {
                        return false;
                    };
                    let finished = worker.process.take_news(event);
                    let progress = s.transfers.entry(token.clone()).or_default();
                    let mut failed = false;
                    match &worker.process.state {
                        DownloadState::Checking => {}
                        DownloadState::Fetching {
                            bytes,
                            total,
                            done,
                            since,
                        } => {
                            let held = total.saturating_sub(*bytes).saturating_add(*done);
                            progress.fraction = (held as f32 / (*total).max(1) as f32).min(1.);
                            progress.note = describe_pace(*bytes, *done, since.elapsed());
                        }
                        DownloadState::Failed(reason) => {
                            progress.note = Some("Download failed".into());
                            s.message = Some(reason.clone());
                            failed = true;
                        }
                    }
                    if finished || failed {
                        progress.active = false;
                        s.downloads.remove(&token);
                        if finished {
                            s.transfers.remove(&token);
                            if s.library.root == root {
                                s.scan_folder(root.clone(), cx)
                            }
                        }
                    }
                    cx.notify();
                    !finished && !failed
                });
                if !matches!(more, Ok(true)) {
                    break;
                }
            }
        });
        self.downloads.insert(
            key,
            Worker {
                process,
                _events: events,
            },
        );
    }
}
