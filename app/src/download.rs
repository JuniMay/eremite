//! The Library's downloads: the files that a part of the catalog fetches
//! from Hugging Face, which of them lie whole on disk, and the fetch itself,
//! with Hugging Face's own client. A download runs in a process of its own,
//! the app's program with --download, so that a stop ends every transfer at
//! once. The process tells its news on its output, a line of JSON each.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use globset::Glob;
use hf_hub::HFClient;
use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use hf_hub::repository::RepoTreeEntry;
use serde::{Deserialize, Serialize};

use crate::library::{Fetch, Part, find_models_argument, read_catalog};

/// The argument before the family's name and the part's id of the part to
/// download.
pub const DOWNLOAD_ARGUMENT: &str = "--download";
/// The end of the name under which hf-hub fetches a file by Xet, before
/// its whole batch is done and the file takes its own name.
const INCOMPLETE_SUFFIX: &str = ".incomplete";
/// The exit code of a download that cannot tell its news, as when the app
/// that started it is gone: it stops.
const LOST_OUTPUT_EXIT: i32 = 2;

/// A file of a repository on the Hub: its path in the repository and its
/// size.
#[derive(Clone, Debug, PartialEq)]
pub struct HubFile {
    /// Its path in the repository.
    pub path: String,
    /// Its size in bytes.
    pub bytes: u64,
}

/// What a download does with the files of a fetch, as they lie on disk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FetchPlan {
    /// The files that lie whole on disk, as long as the Hub's: kept.
    pub whole: Vec<String>,
    /// The files shorter on disk than the Hub's, as a stop leaves them:
    /// deleted, then fetched again whole.
    pub cut_off: Vec<String>,
    /// The files longer on disk than the Hub's, or that are not files:
    /// left as they are, and named when the download ends.
    pub differ: Vec<String>,
    /// The files missing from disk: fetched.
    pub missing: Vec<String>,
    /// hf-hub's files of an earlier fetch that stopped before its Xet batch
    /// was done, beside the files: deleted.
    pub leftovers: Vec<PathBuf>,
    /// The bytes to fetch: those of the cut-off and missing files.
    pub bytes: u64,
}

/// What a download tells the app, a line of JSON on its output each.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DownloadNews {
    /// The files on disk are checked: the download fetches `bytes` of the
    /// part's `total` in `files` files.
    Started {
        /// The bytes of all the part's files on the Hub, those on disk
        /// among them.
        total: u64,
        /// The bytes to fetch.
        bytes: u64,
        /// The files to fetch.
        files: usize,
    },
    /// The bytes fetched so far.
    Progress {
        /// The bytes fetched so far.
        done: u64,
    },
    /// Every file is fetched.
    Finished {
        /// The files kept on disk that differ from the Hub's, by their paths
        /// under the models folder.
        differ: Vec<String>,
    },
    /// The download stopped before its end.
    Failed {
        /// Why it stopped.
        why: String,
    },
}

/// Returns whether any of `patterns` matches `path`, as hf-hub matches its
/// include and exclude patterns: a * stands for any text, slashes too.
fn match_any(patterns: &[String], path: &str) -> bool {
    patterns
        .iter()
        .any(|pattern| Glob::new(pattern).is_ok_and(|glob| glob.compile_matcher().is_match(path)))
}

/// Returns the files of `listing` that `fetch` takes: those that its
/// include patterns match, or all of them, less those that its exclude
/// patterns match.
pub fn select_files(fetch: &Fetch, listing: &[HubFile]) -> Vec<HubFile> {
    listing
        .iter()
        .filter(|file| fetch.include.is_empty() || match_any(&fetch.include, &file.path))
        .filter(|file| !match_any(&fetch.exclude, &file.path))
        .cloned()
        .collect()
}

/// Returns whether `path`, a path in a repository, names a file under the
/// repository's folder: relative, with no step up.
fn stays_inside(path: &str) -> bool {
    Path::new(path)
        .components()
        .all(|component| matches!(component, Component::Normal(_)))
}

/// Returns the path of hf-hub's file of `path` while its Xet batch runs.
fn find_incomplete_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(INCOMPLETE_SUFFIX);
    PathBuf::from(name)
}

/// Returns what a download does with `files`, the files of a fetch, in
/// `folder`, their repository's folder, as they lie on disk. A file whose
/// path would step out of the folder takes no part.
pub fn plan_fetch(folder: &Path, files: &[HubFile]) -> FetchPlan {
    let mut plan = FetchPlan::default();
    for file in files.iter().filter(|file| stays_inside(&file.path)) {
        let path = folder.join(&file.path);
        let leftover = find_incomplete_path(&path);
        if leftover.is_file() {
            plan.leftovers.push(leftover);
        }
        match std::fs::metadata(&path) {
            Err(_) => {
                plan.missing.push(file.path.clone());
                plan.bytes += file.bytes;
            }
            Ok(found) if !found.is_file() || found.len() > file.bytes => {
                plan.differ.push(file.path.clone());
            }
            Ok(found) if found.len() < file.bytes => {
                plan.cut_off.push(file.path.clone());
                plan.bytes += file.bytes;
            }
            Ok(_) => plan.whole.push(file.path.clone()),
        }
    }
    plan
}

/// Deletes in `folder` what `plan` takes away: its cut-off files and
/// hf-hub's leftovers. Returns why a file could not go, if one could not.
pub fn clear_plan(folder: &Path, plan: &FetchPlan) -> Result<(), String> {
    let cut_off = plan.cut_off.iter().map(|path| folder.join(path));
    for path in cut_off.chain(plan.leftovers.iter().cloned()) {
        std::fs::remove_file(&path)
            .map_err(|error| format!("cannot delete {}: {error}", path.display()))?;
    }
    Ok(())
}

/// Writes `news` on the output, as one line of JSON. A download whose
/// output is gone stops, as the app that reads it is gone.
fn tell(news: &DownloadNews) {
    let Ok(line) = serde_json::to_string(news) else {
        return;
    };
    let mut out = std::io::stdout().lock();
    if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
        std::process::exit(LOST_OUTPUT_EXIT);
    }
}

/// The progress of one fetch, from hf-hub's events, which it tells on the
/// output.
struct Reporter {
    /// The bytes fetched before this fetch, by the part's earlier fetches.
    before: u64,
    /// The bytes fetched of each file, by its path in the repository.
    fetched: Mutex<HashMap<String, u64>>,
    /// Held while a line is written. An event that finds it held tells
    /// nothing, as a newer one follows.
    telling: Mutex<()>,
}

impl ProgressHandler for Reporter {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(DownloadEvent::Progress { files }) = event else {
            return;
        };
        let done = {
            let Ok(mut fetched) = self.fetched.lock() else {
                return;
            };
            for file in files {
                fetched.insert(file.filename.clone(), file.bytes_completed);
            }
            self.before + fetched.values().sum::<u64>()
        };
        if let Ok(_turn) = self.telling.try_lock() {
            tell(&DownloadNews::Progress { done });
        }
    }
}

/// Returns the family's name and the part's id that `arguments` name after
/// --download.
pub fn find_download_argument(arguments: &[String]) -> Option<(String, String)> {
    let at = arguments
        .iter()
        .position(|argument| argument == DOWNLOAD_ARGUMENT)?;
    Some((
        arguments.get(at + 1)?.clone(),
        arguments.get(at + 2)?.clone(),
    ))
}

/// Returns `error`, one of hf-hub's, as the news says it.
fn describe_error(error: hf_hub::HFError) -> String {
    error.to_string()
}

/// Returns the files of `repository`, by their paths and sizes.
async fn list_hub_files(client: &HFClient, repository: &str) -> Result<Vec<HubFile>, String> {
    let (maker, model) = repository
        .split_once('/')
        .ok_or_else(|| format!("{repository} names no maker"))?;
    let repo = client.model(maker, model);
    let listing = repo
        .list_tree()
        .recursive(true)
        .send()
        .map_err(describe_error)?;
    futures::pin_mut!(listing);
    let mut files = Vec::new();
    while let Some(entry) = listing.next().await {
        if let RepoTreeEntry::File { path, size, .. } = entry.map_err(describe_error)? {
            files.push(HubFile { path, bytes: size });
        }
    }
    Ok(files)
}

/// Downloads `part` into `models`, the models folder: checks each fetch's
/// files on disk first, so that the news tells the bytes to fetch, then
/// clears the cut-off files and fetches them and the missing ones, one at
/// a time. Returns the files kept that differ from the Hub's.
async fn download_part(part: &Part, models: &Path) -> Result<Vec<String>, String> {
    let client = HFClient::new().map_err(describe_error)?;
    let mut plans = Vec::new();
    let mut total = 0;
    for fetch in &part.download {
        let listing = list_hub_files(&client, &fetch.repository).await?;
        let folder = models.join(&fetch.repository);
        let files = select_files(fetch, &listing);
        total += files.iter().map(|file| file.bytes).sum::<u64>();
        let plan = plan_fetch(&folder, &files);
        plans.push((fetch, folder, plan));
    }
    tell(&DownloadNews::Started {
        total,
        bytes: plans.iter().map(|(_, _, plan)| plan.bytes).sum(),
        files: plans
            .iter()
            .map(|(_, _, plan)| plan.cut_off.len() + plan.missing.len())
            .sum(),
    });
    let mut before = 0;
    let mut differ = Vec::new();
    for (fetch, folder, plan) in &plans {
        clear_plan(folder, plan)?;
        let (maker, model) = fetch.repository.split_once('/').unwrap_or_default();
        let reporter = Arc::new(Reporter {
            before,
            fetched: Mutex::default(),
            telling: Mutex::default(),
        });
        let repo = client.model(maker, model);
        // One file at a time, each written under its own name: a batch of
        // Xet files takes its names only once the whole batch is done, so a
        // stop would lose every file of it. A stop leaves at most one file
        // short, which the next download fetches again.
        for file in plan.cut_off.iter().chain(&plan.missing) {
            repo.download_file()
                .filename(file.clone())
                .local_dir(folder.clone())
                .progress(Arc::clone(&reporter))
                .send()
                .await
                .map_err(describe_error)?;
        }
        before += plan.bytes;
        let named = plan
            .differ
            .iter()
            .map(|path| format!("{}/{path}", fetch.repository));
        differ.extend(named);
    }
    Ok(differ)
}

/// Downloads the part of the catalog that `arguments` name after
/// --download into the models folder that they name after --models,
/// telling its news on the output. Returns the process's exit code.
pub fn run_download(arguments: &[String]) -> ExitCode {
    let outcome = find_part_to_download(arguments).and_then(|(part, models)| {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|error| format!("cannot start the download: {error}"))?;
        runtime.block_on(download_part(&part, &models))
    });
    match outcome {
        Ok(differ) => {
            tell(&DownloadNews::Finished { differ });
            ExitCode::SUCCESS
        }
        Err(why) => {
            tell(&DownloadNews::Failed { why });
            ExitCode::FAILURE
        }
    }
}

/// Returns the part of the catalog that `arguments` name after --download,
/// and the models folder that they name after --models.
fn find_part_to_download(arguments: &[String]) -> Result<(Part, PathBuf), String> {
    let (family, id) = find_download_argument(arguments)
        .ok_or_else(|| format!("{DOWNLOAD_ARGUMENT} takes a family's name and a part's id"))?;
    let models = find_models_argument(arguments)
        .ok_or_else(|| "--models names no folder to download into".to_string())?;
    let catalog = read_catalog()?;
    let part = catalog
        .families
        .into_iter()
        .filter(|candidate| candidate.name == family)
        .flat_map(|candidate| candidate.parts)
        .find(|part| part.id == id)
        .ok_or_else(|| format!("the catalog has no part {id} of {family}"))?;
    Ok((part, models))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns a folder of its own for the test named `name`, empty.
    fn make_test_folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("eremite-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    /// Writes a file of `bytes` zero bytes at `path`.
    fn write_bytes(path: &Path, bytes: usize) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, vec![0u8; bytes]).unwrap();
    }

    /// A routed experts part fetches its set's shards, but not the last
    /// shard of a set of two to nine, as the download script does.
    #[test]
    fn an_experts_part_leaves_out_its_sets_last_shard() {
        let catalog = read_catalog().unwrap();
        let part = catalog
            .families
            .iter()
            .flat_map(|family| &family.parts)
            .find(|part| part.id == "experts-ud-iq2-xxs")
            .unwrap();
        let shard = |path: &str| HubFile {
            path: path.into(),
            bytes: 1,
        };
        let listing = [
            shard("UD-IQ2_XXS/set-00001-of-00003.gguf"),
            shard("UD-IQ2_XXS/set-00002-of-00003.gguf"),
            shard("UD-IQ2_XXS/set-00003-of-00003.gguf"),
            shard("UD-IQ1_M/set-00001-of-00002.gguf"),
            shard("README.md"),
        ];
        let taken: Vec<String> = select_files(&part.download[0], &listing)
            .into_iter()
            .map(|file| file.path)
            .collect();
        assert_eq!(
            taken,
            [
                "UD-IQ2_XXS/set-00001-of-00003.gguf",
                "UD-IQ2_XXS/set-00002-of-00003.gguf"
            ]
        );
    }

    /// A download keeps whole files and files longer than the Hub's, fetches
    /// missing ones, and fetches cut-off ones again after it deletes them
    /// and hf-hub's leftovers; nothing else goes.
    #[test]
    fn a_download_keeps_whole_files_and_fetches_the_rest() {
        let folder = make_test_folder("download-plan");
        write_bytes(&folder.join("whole.bin"), 4);
        write_bytes(&folder.join("cut.bin"), 2);
        write_bytes(&folder.join("long.bin"), 6);
        write_bytes(&folder.join("missing.bin.incomplete"), 3);
        let file = |path: &str| HubFile {
            path: path.into(),
            bytes: 4,
        };
        let files = [
            file("whole.bin"),
            file("cut.bin"),
            file("long.bin"),
            file("missing.bin"),
            file("../outside.bin"),
        ];
        let plan = plan_fetch(&folder, &files);
        assert_eq!(plan.whole, ["whole.bin"]);
        assert_eq!(plan.cut_off, ["cut.bin"]);
        assert_eq!(plan.differ, ["long.bin"]);
        assert_eq!(plan.missing, ["missing.bin"]);
        assert_eq!(plan.leftovers, [folder.join("missing.bin.incomplete")]);
        assert_eq!(plan.bytes, 8);
        clear_plan(&folder, &plan).unwrap();
        let left: Vec<bool> = ["whole.bin", "cut.bin", "long.bin", "missing.bin.incomplete"]
            .iter()
            .map(|name| folder.join(name).exists())
            .collect();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(left, [true, false, true, false]);
    }

    /// Each piece of news reads back from its line as it was written.
    #[test]
    fn news_reads_back_from_its_line() {
        let news = [
            DownloadNews::Started {
                total: 12,
                bytes: 8,
                files: 2,
            },
            DownloadNews::Progress { done: 3 },
            DownloadNews::Finished {
                differ: vec!["maker/model/long.bin".into()],
            },
            DownloadNews::Failed {
                why: "no network".into(),
            },
        ];
        for piece in news {
            let line = serde_json::to_string(&piece).unwrap();
            let read: DownloadNews = serde_json::from_str(&line).unwrap();
            assert_eq!(read, piece);
        }
    }

    /// The arguments name the part to download by its family's name and its
    /// id, which may hold spaces.
    #[test]
    fn the_arguments_name_the_part_to_download() {
        let arguments: Vec<String> = [
            "eremite-app",
            "--download",
            "A Family",
            "part",
            "--models",
            "/m",
        ]
        .iter()
        .map(|argument| argument.to_string())
        .collect();
        assert_eq!(
            find_download_argument(&arguments),
            Some(("A Family".into(), "part".into()))
        );
        assert_eq!(find_download_argument(&arguments[..3]), None);
    }
}
