//! The Library's downloads: the files that a part of the catalog fetches
//! from Hugging Face, which of them lie whole on disk, and the fetch itself,
//! with Hugging Face's own client. A download runs in a process of its own,
//! the app's program with --download, so that a stop ends every transfer at
//! once. The process tells its news on its output, a line of JSON each,
//! which the app reads to show the download in the Library.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt;
use futures::channel::mpsc::UnboundedSender;
use globset::Glob;
use hf_hub::HFClient;
use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use hf_hub::repository::{BlobLfsInfo, RepoTreeEntry};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::library::{
    Fetch, MODELS_ARGUMENT, Part, find_models_argument, format_disk_bytes, read_catalog,
};
use crate::text::format_duration;

/// The argument before the family's name and the part's id of the part to
/// download.
pub const DOWNLOAD_ARGUMENT: &str = "--download";
/// The end of the name under which hf-hub fetches a file by Xet, before
/// its whole batch is done and the file takes its own name.
const INCOMPLETE_SUFFIX: &str = ".incomplete";
/// Hidden folder inside a repository folder where downloads are staged and
/// verified before replacing working files.
const STAGING_DIR: &str = ".eremite-staging";
/// The exit code of a download that cannot tell its news, as when the app
/// that started it is gone: it stops.
const LOST_OUTPUT_EXIT: i32 = 2;
/// Hexadecimal length of a SHA-256 content digest.
const SHA256_HEX_LEN: usize = 64;
/// Hexadecimal length of a Git blob SHA-1 digest.
const SHA1_HEX_LEN: usize = 40;
/// Streaming buffer size in bytes used when hashing files on disk.
const HASH_BUFFER_BYTES: usize = 256 * 1024;
/// SHA-1 message block length in bytes (512 bits).
const SHA1_BLOCK_BYTES: usize = 64;
/// Offset of the 64-bit big-endian bit length inside the final SHA-1 block.
const SHA1_LENGTH_OFFSET: usize = 56;
/// FIPS 180-4 SHA-1 initial digest state words.
const SHA1_INIT_STATE: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
/// FIPS 180-4 SHA-1 round constants for rounds 0..80.
const SHA1_ROUND_K: [u32; 4] = [0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6];

/// Content digest reported by the Hub for one repository file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileDigest {
    /// Lowercase hexadecimal SHA-256 of the file's raw bytes (LFS/Xet files).
    Sha256(String),
    /// Lowercase hexadecimal Git blob SHA-1 (`blob <len>\0<bytes>`) for Git files.
    GitBlobSha1(String),
}

/// A file of a repository on the Hub: its path in the repository, its size,
/// and its expected content digest at the resolved revision.
#[derive(Clone, Debug, PartialEq)]
pub struct HubFile {
    /// Its path in the repository.
    pub path: String,
    /// Its size in bytes.
    pub bytes: u64,
    /// Expected content digest reported by the Hub, when available.
    pub digest: Option<FileDigest>,
}

/// What a download does with the files of a fetch, as they lie on disk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FetchPlan {
    /// The files that lie whole on disk and match the pinned digest: kept.
    pub whole: Vec<String>,
    /// The files shorter on disk than the Hub's: kept until staged replacements
    /// are verified, then moved into place.
    pub cut_off: Vec<String>,
    /// The files as long as the Hub's whose content digest differs: kept until
    /// staged replacements are verified, then moved into place.
    pub replace: Vec<String>,
    /// The files longer on disk than the Hub's, or that are not files:
    /// left as they are, and named when the download ends.
    pub differ: Vec<String>,
    /// The files missing from disk: staged, verified, and moved into place.
    pub missing: Vec<String>,
    /// hf-hub's files of an earlier fetch that stopped before its Xet batch
    /// was done, beside the files: deleted.
    pub leftovers: Vec<PathBuf>,
    /// The bytes to fetch: those of the cut-off, replaced, and missing files.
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

/// Returns the staging directory inside a repository's local folder.
fn staging_dir(folder: &Path) -> PathBuf {
    folder.join(STAGING_DIR)
}

/// Removes `staging` if present, without following a symlink at that path.
fn remove_staging_dir(staging: &Path) -> Result<(), String> {
    let meta = match std::fs::symlink_metadata(staging) {
        Ok(meta) => meta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("cannot inspect {}: {error}", staging.display())),
    };
    if meta.is_dir() {
        std::fs::remove_dir_all(staging)
            .map_err(|error| format!("cannot delete {}: {error}", staging.display()))
    } else {
        std::fs::remove_file(staging)
            .map_err(|error| format!("cannot delete {}: {error}", staging.display()))
    }
}

/// Incremental FIPS 180-4 SHA-1 hasher used solely to verify Git blob object
/// identifiers reported by the Hub for non-LFS text files.
struct Sha1Hasher {
    /// Five 32-bit digest state words.
    state: [u32; 5],
    /// Partial 64-byte message block awaiting completion.
    block: [u8; SHA1_BLOCK_BYTES],
    /// Valid bytes currently buffered in `block`.
    buffered: usize,
    /// Total input bytes hashed so far.
    total_bytes: u64,
}

impl Sha1Hasher {
    /// Creates a new SHA-1 hasher initialized to the FIPS 180-4 IV.
    fn new() -> Sha1Hasher {
        Sha1Hasher {
            state: SHA1_INIT_STATE,
            block: [0; SHA1_BLOCK_BYTES],
            buffered: 0,
            total_bytes: 0,
        }
    }

    /// Compresses one 64-byte message block into `self.state`.
    fn compress_block(state: &mut [u32; 5], block: &[u8; SHA1_BLOCK_BYTES]) {
        let mut w = [0u32; 80];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(chunk);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = *state;
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), SHA1_ROUND_K[0]),
                20..=39 => (b ^ c ^ d, SHA1_ROUND_K[1]),
                40..=59 => ((b & c) | (b & d) | (c & d), SHA1_ROUND_K[2]),
                _ => (b ^ c ^ d, SHA1_ROUND_K[3]),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }

    /// Feeds `data` into the SHA-1 stream.
    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buffered > 0 {
            let take = (SHA1_BLOCK_BYTES - self.buffered).min(data.len());
            self.block[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered == SHA1_BLOCK_BYTES {
                Self::compress_block(&mut self.state, &self.block);
                self.buffered = 0;
            }
        }
        while data.len() >= SHA1_BLOCK_BYTES {
            let mut full = [0u8; SHA1_BLOCK_BYTES];
            full.copy_from_slice(&data[..SHA1_BLOCK_BYTES]);
            Self::compress_block(&mut self.state, &full);
            data = &data[SHA1_BLOCK_BYTES..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.buffered = data.len();
        }
    }

    /// Finalizes padding and returns the 20-byte SHA-1 digest.
    fn finalize(mut self) -> [u8; 20] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.buffered] = 0x80;
        self.buffered += 1;
        if self.buffered > SHA1_LENGTH_OFFSET {
            self.block[self.buffered..].fill(0);
            Self::compress_block(&mut self.state, &self.block);
            self.block.fill(0);
        } else {
            self.block[self.buffered..SHA1_LENGTH_OFFSET].fill(0);
        }
        self.block[SHA1_LENGTH_OFFSET..].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.state, &self.block);
        let mut out = [0u8; 20];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Returns whether `text` consists of `len` ASCII hexadecimal characters.
fn is_hex_of_len(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Formats `bytes` as lowercase hexadecimal text.
fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Extracts a content digest from a Hub tree entry. LFS entries without an
/// explicit SHA-256 return None so callers fetch the real LFS ETag instead of
/// confusing the Git LFS pointer's SHA-1 with the payload's digest.
fn digest_from_tree_entry(oid: &str, lfs: Option<&BlobLfsInfo>) -> Option<FileDigest> {
    if let Some(info) = lfs {
        return info
            .sha256
            .as_deref()
            .filter(|s| is_hex_of_len(s, SHA256_HEX_LEN))
            .map(|s| FileDigest::Sha256(s.to_ascii_lowercase()));
    }
    if is_hex_of_len(oid, SHA256_HEX_LEN) {
        return Some(FileDigest::Sha256(oid.to_ascii_lowercase()));
    }
    if is_hex_of_len(oid, SHA1_HEX_LEN) {
        return Some(FileDigest::GitBlobSha1(oid.to_ascii_lowercase()));
    }
    None
}

/// Extracts a SHA-256 or Git blob SHA-1 content digest from a Hub ETag header.
fn digest_from_etag(etag: &str) -> Option<FileDigest> {
    let clean = etag
        .trim()
        .strip_prefix("W/")
        .unwrap_or(etag.trim())
        .trim_matches('"');
    if is_hex_of_len(clean, SHA256_HEX_LEN) {
        return Some(FileDigest::Sha256(clean.to_ascii_lowercase()));
    }
    if is_hex_of_len(clean, SHA1_HEX_LEN) {
        return Some(FileDigest::GitBlobSha1(clean.to_ascii_lowercase()));
    }
    None
}

/// Computes the lowercase hexadecimal SHA-256 digest of `path` and returns it
/// together with the total bytes read.
fn hash_file_sha256(path: &Path) -> std::io::Result<(String, u64)> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUFFER_BYTES];
    let mut read_total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        read_total += n as u64;
    }
    Ok((encode_hex(&hasher.finalize()), read_total))
}

/// Computes the lowercase hexadecimal Git blob SHA-1 digest of `path` with
/// header `blob <expected_bytes>\0`, returning the digest and total bytes read.
fn hash_file_git_blob_sha1(path: &Path, expected_bytes: u64) -> std::io::Result<(String, u64)> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha1Hasher::new();
    let header = format!("blob {expected_bytes}\0");
    hasher.update(header.as_bytes());
    let mut buf = vec![0u8; HASH_BUFFER_BYTES];
    let mut read_total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        read_total += n as u64;
    }
    Ok((encode_hex(&hasher.finalize()), read_total))
}

/// Returns whether the file at `path` has length `expected_bytes` and matches
/// `digest`. Returns false when no expected digest is available.
fn file_matches_digest(path: &Path, expected_bytes: u64, digest: Option<&FileDigest>) -> bool {
    let Some(expected) = digest else {
        return false;
    };
    match expected {
        FileDigest::Sha256(want) => hash_file_sha256(path)
            .is_ok_and(|(got, read)| read == expected_bytes && got.eq_ignore_ascii_case(want)),
        FileDigest::GitBlobSha1(want) => hash_file_git_blob_sha1(path, expected_bytes)
            .is_ok_and(|(got, read)| read == expected_bytes && got.eq_ignore_ascii_case(want)),
    }
}

/// Verifies a freshly downloaded staged file against its expected byte length
/// and required Hub content digest. Removes `path` before returning an error if
/// verification fails or no verifiable digest is available.
fn verify_downloaded_file(path: &Path, expected: &HubFile) -> Result<(), String> {
    let Some(digest) = expected.digest.as_ref() else {
        let _ = std::fs::remove_file(path);
        return Err(format!(
            "{} has no verifiable content digest from the Hub",
            expected.path
        ));
    };
    let meta = std::fs::symlink_metadata(path)
        .map_err(|error| format!("cannot inspect downloaded file {}: {error}", expected.path))?;
    if !meta.is_file() || meta.len() != expected.bytes {
        let _ = std::fs::remove_file(path);
        return Err(format!(
            "{} has {} bytes after download, expected {}",
            expected.path,
            meta.len(),
            expected.bytes
        ));
    }
    if !file_matches_digest(path, expected.bytes, Some(digest)) {
        let _ = std::fs::remove_file(path);
        return Err(format!(
            "{} failed content digest verification after download",
            expected.path
        ));
    }
    Ok(())
}

/// Moves a verified staged file atomically to its destination path, creating
/// parent folders as needed.
fn move_staged_file(staged: &Path, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
    }
    std::fs::rename(staged, dest).map_err(|error| {
        format!(
            "cannot move {} into {}: {error}",
            staged.display(),
            dest.display()
        )
    })
}

/// Verifies `staged` against `expected` and atomically moves it into `dest`.
/// Leaves `dest` untouched if verification fails.
fn promote_staged_file(staged: &Path, dest: &Path, expected: &HubFile) -> Result<(), String> {
    verify_downloaded_file(staged, expected)?;
    move_staged_file(staged, dest)
}

/// Returns an error if any selected file under `repository` still lacks a
/// verifiable Hub content digest.
fn ensure_all_digests_present(repository: &str, files: &[HubFile]) -> Result<(), String> {
    for file in files.iter().filter(|file| stays_inside(&file.path)) {
        if file.digest.is_none() {
            return Err(format!(
                "{repository}/{} reported no verifiable content digest",
                file.path
            ));
        }
    }
    Ok(())
}

/// Returns what a download does with `files`, the files of a fetch, in
/// `folder`, their repository's folder, as they lie on disk. A file whose
/// path would step out of the folder takes no part. A same-length file is kept
/// as whole only after its content digest matches the Hub's; otherwise it is
/// scheduled for staged replacement without removing the working file first.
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
            Ok(_) if file_matches_digest(&path, file.bytes, file.digest.as_ref()) => {
                plan.whole.push(file.path.clone());
            }
            Ok(_) => {
                plan.replace.push(file.path.clone());
                plan.bytes += file.bytes;
            }
        }
    }
    plan
}

/// Deletes incomplete download artifacts in `folder`: hf-hub's `.incomplete`
/// leftovers and any stale staging folder from an interrupted run. Existing
/// working files stay on disk until verified replacements move into place.
pub fn clear_plan(folder: &Path, plan: &FetchPlan) -> Result<(), String> {
    for path in &plan.leftovers {
        std::fs::remove_file(path)
            .map_err(|error| format!("cannot delete {}: {error}", path.display()))?;
    }
    remove_staging_dir(&staging_dir(folder))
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

/// Returns the news of `line`, a line of a download's output, if it is news.
pub fn read_news(line: &str) -> Option<DownloadNews> {
    serde_json::from_str(line).ok()
}

/// What a part's download does, as the Library shows it.
#[derive(Clone, Debug, PartialEq)]
pub enum DownloadState {
    /// It checks the part's files on disk against the Hub's.
    Checking,
    /// It fetches files.
    Fetching {
        /// The bytes of all the part's files, those on disk among them.
        total: u64,
        /// The bytes to fetch.
        bytes: u64,
        /// The bytes fetched so far.
        done: u64,
        /// When it began to fetch.
        since: Instant,
    },
    /// It stopped before its end.
    Failed(String),
}

/// A part's download in the app: what it does, and its process while it
/// runs. Its process ends when it is dropped, as when the app quits.
pub struct PartDownload {
    /// What it does.
    pub state: DownloadState,
    /// Its process, while it runs.
    process: Option<Child>,
    /// Whether the user stopped it.
    stopped: bool,
}

impl PartDownload {
    /// Starts downloading the part `id` of the family named `family` into
    /// `models`, the models folder, in a process of its own: the app's
    /// program with --download. A thread reads the process's output and
    /// sends each piece of news to `news`, then None once the output ends.
    /// A download that cannot start shows why.
    pub fn start(
        (family, id): (&str, &str),
        models: &Path,
        news: UnboundedSender<Option<DownloadNews>>,
    ) -> PartDownload {
        match start_download_process((family, id), models, news) {
            Ok(process) => PartDownload {
                state: DownloadState::Checking,
                process: Some(process),
                stopped: false,
            },
            Err(why) => PartDownload {
                state: DownloadState::Failed(why),
                process: None,
                stopped: false,
            },
        }
    }

    /// Returns a download in `state` with no process, as the tests follow
    /// one.
    #[cfg(test)]
    pub fn with_state(state: DownloadState) -> PartDownload {
        PartDownload {
            state,
            process: None,
            stopped: false,
        }
    }

    /// Stops the download: ends its process, whose output then ends.
    pub fn stop(&mut self) {
        self.stopped = true;
        if let Some(process) = &mut self.process {
            let _ = process.kill();
        }
    }

    /// Takes `news` from the download's process, None once its output
    /// ended. Returns whether the download is over and its part shows what
    /// lies on disk again: it finished, or the user stopped it.
    pub fn take_news(&mut self, news: Option<DownloadNews>) -> bool {
        match news {
            Some(DownloadNews::Started { total, bytes, .. }) => {
                self.state = DownloadState::Fetching {
                    total,
                    bytes,
                    done: 0,
                    since: Instant::now(),
                };
                false
            }
            Some(DownloadNews::Progress { done }) => {
                if let DownloadState::Fetching { done: shown, .. } = &mut self.state {
                    *shown = done;
                }
                false
            }
            Some(DownloadNews::Finished { .. }) => true,
            Some(DownloadNews::Failed { why }) => {
                self.state = DownloadState::Failed(why);
                false
            }
            None => {
                if let Some(mut process) = self.process.take() {
                    let _ = process.wait();
                }
                if self.stopped {
                    return true;
                }
                if !matches!(self.state, DownloadState::Failed(_)) {
                    let why = "the download ended before its files were fetched".to_string();
                    self.state = DownloadState::Failed(why);
                }
                false
            }
        }
    }
}

impl Drop for PartDownload {
    fn drop(&mut self) {
        if let Some(process) = &mut self.process {
            let _ = process.kill();
            let _ = process.wait();
        }
    }
}

/// Starts the process that downloads the part `id` of the family named
/// `family` into `models`, and the thread that sends its news to `news`.
fn start_download_process(
    (family, id): (&str, &str),
    models: &Path,
    news: UnboundedSender<Option<DownloadNews>>,
) -> Result<Child, String> {
    let program = std::env::current_exe()
        .map_err(|error| format!("cannot find the app's program: {error}"))?;
    let mut process = Command::new(program)
        .arg(DOWNLOAD_ARGUMENT)
        .args([family, id])
        .arg(MODELS_ARGUMENT)
        .arg(models)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("cannot start the download: {error}"))?;
    let Some(output) = process.stdout.take() else {
        let _ = process.kill();
        return Err("the download has no output".to_string());
    };
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            if let Some(piece) = read_news(&line)
                && news.unbounded_send(Some(piece)).is_err()
            {
                return;
            }
        }
        let _ = news.unbounded_send(None);
    });
    Ok(process)
}

/// Returns the bytes of a part on disk, `held`, of all its bytes, `total`.
pub fn describe_held(held: u64, total: u64) -> String {
    format!(
        "{} of {}",
        format_disk_bytes(held),
        format_disk_bytes(total)
    )
}

/// Returns the pace of a fetch of `bytes`, `done` of them fetched over
/// `elapsed`: the speed so far, and the time left at that speed; none
/// before any came.
pub fn describe_pace(bytes: u64, done: u64, elapsed: Duration) -> Option<String> {
    let seconds = elapsed.as_secs_f64();
    if done == 0 || seconds <= 0.0 {
        return None;
    }
    let speed = done as f64 / seconds;
    let left = bytes.saturating_sub(done) as f64 / speed;
    Some(format!(
        "{}/s · {} left",
        format_disk_bytes(speed as u64),
        format_duration(left as u64)
    ))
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

/// Splits a `maker/model` repository string into its maker and model names.
fn split_repository(repository: &str) -> Result<(&str, &str), String> {
    repository
        .split_once('/')
        .ok_or_else(|| format!("{repository} names no maker"))
}

/// Resolves the current commit SHA of `repository` so listing and every file
/// download use one pinned revision.
async fn resolve_revision(client: &HFClient, repository: &str) -> Result<String, String> {
    let (maker, model) = split_repository(repository)?;
    let info = client
        .model(maker, model)
        .info()
        .send()
        .await
        .map_err(describe_error)?;
    info.sha
        .filter(|sha| !sha.trim().is_empty())
        .ok_or_else(|| format!("{repository} reported no commit revision"))
}

/// Returns the files of `repository` at `revision`, with sizes and digests.
async fn list_hub_files(
    client: &HFClient,
    repository: &str,
    revision: &str,
) -> Result<Vec<HubFile>, String> {
    let (maker, model) = split_repository(repository)?;
    let repo = client.model(maker, model);
    let listing = repo
        .list_tree()
        .revision(revision)
        .recursive(true)
        .send()
        .map_err(describe_error)?;
    futures::pin_mut!(listing);
    let mut files = Vec::new();
    while let Some(entry) = listing.next().await {
        if let RepoTreeEntry::File {
            oid,
            size,
            path,
            lfs,
            ..
        } = entry.map_err(describe_error)?
        {
            let digest = digest_from_tree_entry(&oid, lfs.as_ref());
            files.push(HubFile {
                path,
                bytes: size,
                digest,
            });
        }
    }
    Ok(files)
}

/// Populates missing content digests for selected files (such as LFS/Xet files
/// whose tree entry omitted `lfs.sha256`) via HEAD metadata at `revision`, and
/// fails if any selected file still has no verifiable digest.
async fn resolve_missing_digests(
    client: &HFClient,
    repository: &str,
    revision: &str,
    files: &mut [HubFile],
) -> Result<(), String> {
    let (maker, model) = split_repository(repository)?;
    let repo = client.model(maker, model);
    for file in files
        .iter_mut()
        .filter(|f| stays_inside(&f.path) && f.digest.is_none())
    {
        let meta = repo
            .get_file_metadata()
            .filepath(file.path.clone())
            .revision(revision)
            .send()
            .await
            .map_err(describe_error)?;
        if !meta.commit_hash.is_empty() && meta.commit_hash != revision {
            return Err(format!(
                "{repository}/{} resolved to commit {} instead of pinned {revision}",
                file.path, meta.commit_hash
            ));
        }
        file.digest = digest_from_etag(&meta.etag);
    }
    ensure_all_digests_present(repository, files)
}

/// One repository fetch planned against a single resolved Hub commit SHA.
struct PlannedFetch<'a> {
    /// Catalog entry naming the repository and file patterns.
    fetch: &'a Fetch,
    /// Commit SHA pinned for both tree listing and every file download.
    revision: String,
    /// Destination directory under the models folder.
    folder: PathBuf,
    /// Selected repository files with expected sizes and digests at `revision`.
    files: Vec<HubFile>,
    /// On-disk plan deciding which files to keep, delete, or download.
    plan: FetchPlan,
}

/// Downloads `part` into `models`, the models folder: resolves one Hub commit
/// SHA per repository, requires verifiable digests for all selected files,
/// checks each fetch's files on disk against that revision, clears stale
/// staging and `.incomplete` leftovers, stages every transfer under
/// `.eremite-staging`, verifies each file's length and digest, and atomically
/// moves replacements into place only after all transfers for the repository
/// succeed. Returns the files kept that differ from the Hub's.
async fn download_part(part: &Part, models: &Path) -> Result<Vec<String>, String> {
    let client = HFClient::new().map_err(describe_error)?;
    let mut plans = Vec::new();
    let mut total = 0;
    for fetch in &part.download {
        let revision = resolve_revision(&client, &fetch.repository).await?;
        let listing = list_hub_files(&client, &fetch.repository, &revision).await?;
        let folder = models.join(&fetch.repository);
        let mut files = select_files(fetch, &listing);
        resolve_missing_digests(&client, &fetch.repository, &revision, &mut files).await?;
        total += files.iter().map(|file| file.bytes).sum::<u64>();
        let plan = plan_fetch(&folder, &files);
        plans.push(PlannedFetch {
            fetch,
            revision,
            folder,
            files,
            plan,
        });
    }
    tell(&DownloadNews::Started {
        total,
        bytes: plans.iter().map(|planned| planned.plan.bytes).sum(),
        files: plans
            .iter()
            .map(|planned| {
                planned.plan.cut_off.len() + planned.plan.replace.len() + planned.plan.missing.len()
            })
            .sum(),
    });
    let mut before = 0;
    let mut differ = Vec::new();
    for planned in &plans {
        clear_plan(&planned.folder, &planned.plan)?;
        let (maker, model) = split_repository(&planned.fetch.repository)?;
        let reporter = Arc::new(Reporter {
            before,
            fetched: Mutex::default(),
            telling: Mutex::default(),
        });
        let repo = client.model(maker, model);
        let expected_by_path: HashMap<&str, &HubFile> = planned
            .files
            .iter()
            .map(|file| (file.path.as_str(), file))
            .collect();
        let has_work = !planned.plan.missing.is_empty()
            || !planned.plan.cut_off.is_empty()
            || !planned.plan.replace.is_empty();
        if has_work {
            let staging = staging_dir(&planned.folder);
            std::fs::create_dir_all(&staging)
                .map_err(|error| format!("cannot create {}: {error}", staging.display()))?;
            // Missing files download into staging, pass digest verification,
            // and move into place one by one so a stopped initial download
            // keeps completed files without extra disk overhead.
            for file in &planned.plan.missing {
                let expected = expected_by_path.get(file.as_str()).ok_or_else(|| {
                    format!("missing expected metadata for downloaded file {file}")
                })?;
                let staged = repo
                    .download_file()
                    .filename(file.clone())
                    .revision(planned.revision.clone())
                    .local_dir(staging.clone())
                    .progress(Arc::clone(&reporter))
                    .send()
                    .await
                    .map_err(describe_error)?;
                promote_staged_file(&staged, &planned.folder.join(file), expected)?;
            }
            // Replacements for existing files stay staged until every
            // replacement in this repository passes verification, so an
            // interrupted download leaves working files intact.
            let mut verified_replacements = Vec::new();
            for file in planned.plan.cut_off.iter().chain(&planned.plan.replace) {
                let expected = expected_by_path.get(file.as_str()).ok_or_else(|| {
                    format!("missing expected metadata for downloaded file {file}")
                })?;
                let staged = repo
                    .download_file()
                    .filename(file.clone())
                    .revision(planned.revision.clone())
                    .local_dir(staging.clone())
                    .progress(Arc::clone(&reporter))
                    .send()
                    .await
                    .map_err(describe_error)?;
                verify_downloaded_file(&staged, expected)?;
                verified_replacements.push((staged, planned.folder.join(file)));
            }
            for (staged, dest) in verified_replacements {
                move_staged_file(&staged, &dest)?;
            }
            remove_staging_dir(&staging)?;
        }
        before += planned.plan.bytes;
        let named = planned
            .plan
            .differ
            .iter()
            .map(|path| format!("{}/{path}", planned.fetch.repository));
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
        .ok_or_else(|| format!("{MODELS_ARGUMENT} names no folder to download into"))?;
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
    /// shard of a set of two to nine, whose Engram tables eremite reads from
    /// the checkpoint.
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
            digest: None,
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

    /// A download keeps whole files and files longer than the Hub's, stages
    /// missing and cut-off ones, and clears only hf-hub's leftovers and stale
    /// staging folders; nothing else goes before verified replacements arrive.
    #[test]
    fn a_download_keeps_whole_files_and_fetches_the_rest() {
        let folder = make_test_folder("download-plan");
        write_bytes(&folder.join("whole.bin"), 4);
        write_bytes(&folder.join("cut.bin"), 2);
        write_bytes(&folder.join("long.bin"), 6);
        write_bytes(&folder.join("missing.bin.incomplete"), 3);
        write_bytes(&staging_dir(&folder).join("stale.bin"), 1);
        let file = |path: &str| HubFile {
            path: path.into(),
            bytes: 4,
            // SHA-256 of four zero bytes ([0u8; 4]).
            digest: Some(FileDigest::Sha256(
                "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119".into(),
            )),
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
        assert!(plan.replace.is_empty());
        assert_eq!(plan.differ, ["long.bin"]);
        assert_eq!(plan.missing, ["missing.bin"]);
        assert_eq!(plan.leftovers, [folder.join("missing.bin.incomplete")]);
        assert_eq!(plan.bytes, 8);
        clear_plan(&folder, &plan).unwrap();
        let left: Vec<bool> = [
            "whole.bin",
            "cut.bin",
            "long.bin",
            "missing.bin.incomplete",
            STAGING_DIR,
        ]
        .iter()
        .map(|name| folder.join(name).exists())
        .collect();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(left, [true, true, true, false, false]);
    }

    /// A local file whose length matches the Hub's but whose bytes do not
    /// match the expected digest is scheduled for staged replacement rather
    /// than reused as whole or deleted before transfer.
    #[test]
    fn a_corrupt_same_length_file_is_replaced_not_reused() {
        let folder = make_test_folder("download-corrupt-same-len");
        std::fs::write(folder.join("corrupt.bin"), [1u8, 2, 3, 4]).unwrap();
        std::fs::write(folder.join("good.bin"), [0u8; 4]).unwrap();
        std::fs::write(folder.join("good_git.txt"), b"hello\n").unwrap();
        std::fs::write(folder.join("bad_git.txt"), b"world\n").unwrap();

        let zeros_sha256 =
            "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119".to_string();
        // `git hash-object` for "hello\n" (6 bytes).
        let hello_git_sha1 = "ce013625030ba8dba906f756967f9e9ca394464a".to_string();

        let files = [
            HubFile {
                path: "corrupt.bin".into(),
                bytes: 4,
                digest: Some(FileDigest::Sha256(zeros_sha256.clone())),
            },
            HubFile {
                path: "good.bin".into(),
                bytes: 4,
                digest: Some(FileDigest::Sha256(zeros_sha256)),
            },
            HubFile {
                path: "good_git.txt".into(),
                bytes: 6,
                digest: Some(FileDigest::GitBlobSha1(hello_git_sha1.clone())),
            },
            HubFile {
                path: "bad_git.txt".into(),
                bytes: 6,
                digest: Some(FileDigest::GitBlobSha1(hello_git_sha1)),
            },
        ];

        let plan = plan_fetch(&folder, &files);
        assert_eq!(plan.whole, ["good.bin", "good_git.txt"]);
        assert!(plan.cut_off.is_empty());
        assert_eq!(plan.replace, ["corrupt.bin", "bad_git.txt"]);
        assert_eq!(plan.bytes, 10);
        clear_plan(&folder, &plan).unwrap();
        assert!(folder.join("corrupt.bin").exists());
        assert!(folder.join("bad_git.txt").exists());
        assert!(folder.join("good.bin").exists());
        assert!(folder.join("good_git.txt").exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// SHA-1 matches NIST FIPS 180-4 test vectors across empty, short, and
    /// multi-block messages.
    #[test]
    fn sha1_matches_standard_test_vectors() {
        let hash = |input: &[u8]| {
            let mut h = Sha1Hasher::new();
            h.update(input);
            encode_hex(&h.finalize())
        };
        assert_eq!(hash(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hash(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(
            hash(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
    }

    /// Tree-entry and ETag digest parsing distinguishes LFS SHA-256 payloads
    /// from Git blob SHA-1 files and avoids mistaking LFS pointer OIDs for
    /// payload digests.
    #[test]
    fn hub_digest_parsing_handles_lfs_git_and_etags() {
        let sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let sha1 = "0123456789abcdef0123456789abcdef01234567";
        let lfs_with_sha = BlobLfsInfo {
            size: Some(100),
            sha256: Some(sha256.to_uppercase()),
            pointer_size: Some(130),
        };
        assert_eq!(
            digest_from_tree_entry(sha1, Some(&lfs_with_sha)),
            Some(FileDigest::Sha256(sha256.into()))
        );
        let lfs_without_sha = BlobLfsInfo {
            size: Some(100),
            sha256: None,
            pointer_size: Some(130),
        };
        assert_eq!(digest_from_tree_entry(sha1, Some(&lfs_without_sha)), None);
        assert_eq!(
            digest_from_tree_entry(sha1, None),
            Some(FileDigest::GitBlobSha1(sha1.into()))
        );
        assert_eq!(
            digest_from_etag(&format!("W/\"{sha256}\"")),
            Some(FileDigest::Sha256(sha256.into()))
        );
        assert_eq!(
            digest_from_etag(&format!("\"{sha1}\"")),
            Some(FileDigest::GitBlobSha1(sha1.into()))
        );
        assert_eq!(digest_from_etag("not-a-digest"), None);
    }

    /// Post-download verification keeps valid files and removes files whose
    /// byte length or content digest disagrees with the pinned Hub metadata.
    #[test]
    fn post_download_verification_deletes_corrupt_files() {
        let folder = make_test_folder("download-post-verify");
        let good_path = folder.join("ok.bin");
        let bad_path = folder.join("bad.bin");
        std::fs::write(&good_path, [0u8; 4]).unwrap();
        std::fs::write(&bad_path, [9u8; 4]).unwrap();
        let expected = HubFile {
            path: "ok.bin".into(),
            bytes: 4,
            digest: Some(FileDigest::Sha256(
                "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119".into(),
            )),
        };
        verify_downloaded_file(&good_path, &expected).unwrap();
        assert!(good_path.exists());

        let bad_expected = HubFile {
            path: "bad.bin".into(),
            bytes: 4,
            digest: expected.digest.clone(),
        };
        assert!(verify_downloaded_file(&bad_path, &bad_expected).is_err());
        assert!(!bad_path.exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Clearing a plan removes download leftovers but keeps existing working
    /// files on disk until verified replacements are ready.
    #[test]
    fn clear_plan_preserves_working_files_before_replacements_are_verified() {
        let folder = make_test_folder("download-preserve-working");
        let old_weights = [1u8, 2, 3, 4];
        let old_config = b"{}";
        std::fs::write(folder.join("weights.bin"), old_weights).unwrap();
        std::fs::write(folder.join("config.json"), old_config).unwrap();
        write_bytes(&folder.join("missing.bin.incomplete"), 3);

        let zeros_sha256 =
            "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119".to_string();
        let files = [
            HubFile {
                path: "weights.bin".into(),
                bytes: 4,
                digest: Some(FileDigest::Sha256(zeros_sha256.clone())),
            },
            HubFile {
                path: "config.json".into(),
                bytes: 4,
                digest: Some(FileDigest::Sha256(zeros_sha256.clone())),
            },
            HubFile {
                path: "missing.bin".into(),
                bytes: 4,
                digest: Some(FileDigest::Sha256(zeros_sha256)),
            },
        ];

        let plan = plan_fetch(&folder, &files);
        assert_eq!(plan.bytes, 12);
        clear_plan(&folder, &plan).unwrap();
        assert_eq!(
            std::fs::read(folder.join("weights.bin")).unwrap(),
            old_weights
        );
        assert_eq!(
            std::fs::read(folder.join("config.json")).unwrap(),
            old_config
        );
        assert!(!folder.join("missing.bin.incomplete").exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Post-download verification must fail when the Hub provided no verifiable
    /// content digest instead of accepting byte length alone.
    #[test]
    fn verify_downloaded_file_rejects_missing_digest() {
        let folder = make_test_folder("download-missing-digest");
        let path = folder.join("nodigest.bin");
        std::fs::write(&path, [0u8; 4]).unwrap();
        let expected = HubFile {
            path: "nodigest.bin".into(),
            bytes: 4,
            digest: None,
        };
        assert!(verify_downloaded_file(&path, &expected).is_err());
        assert!(!path.exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Staged promotion leaves an existing working file intact when the staged
    /// file fails verification and atomically replaces it when verification
    /// succeeds.
    #[test]
    fn promote_staged_file_keeps_working_file_on_failure_and_replaces_on_success() {
        let folder = make_test_folder("download-promote-staged");
        let staging = staging_dir(&folder);
        std::fs::create_dir_all(&staging).unwrap();
        let dest = folder.join("sub/weights.bin");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(&dest, [7u8, 8, 9, 10]).unwrap();

        let expected = HubFile {
            path: "sub/weights.bin".into(),
            bytes: 4,
            digest: Some(FileDigest::Sha256(
                "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119".into(),
            )),
        };

        let bad_staged = staging.join("sub/weights.bin");
        std::fs::create_dir_all(bad_staged.parent().unwrap()).unwrap();
        std::fs::write(&bad_staged, [5u8, 5, 5, 5]).unwrap();
        assert!(promote_staged_file(&bad_staged, &dest, &expected).is_err());
        assert!(!bad_staged.exists());
        assert_eq!(std::fs::read(&dest).unwrap(), [7u8, 8, 9, 10]);

        let good_staged = staging.join("sub/weights.bin");
        std::fs::write(&good_staged, [0u8; 4]).unwrap();
        promote_staged_file(&good_staged, &dest, &expected).unwrap();
        assert!(!good_staged.exists());
        assert_eq!(std::fs::read(&dest).unwrap(), [0u8; 4]);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Digest preflight rejects any in-tree selected file that lacks a
    /// verifiable Hub content digest.
    #[test]
    fn ensure_all_digests_present_rejects_missing_digest() {
        let with_digest = HubFile {
            path: "ok.bin".into(),
            bytes: 4,
            digest: Some(FileDigest::Sha256(
                "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119".into(),
            )),
        };
        let without_digest = HubFile {
            path: "missing_digest.bin".into(),
            bytes: 4,
            digest: None,
        };
        assert!(
            ensure_all_digests_present("maker/model", std::slice::from_ref(&with_digest)).is_ok()
        );
        assert!(ensure_all_digests_present("maker/model", &[with_digest, without_digest]).is_err());
    }

    /// A download follows its news: it fetches once started, counts what
    /// came, and is over when it finishes, or when the user stopped it and
    /// its output ended. An output that ends early shows a failure, and a
    /// failure keeps its reason.
    #[test]
    fn a_download_follows_its_news() {
        let fresh = || PartDownload::with_state(DownloadState::Checking);
        let mut download = fresh();
        let started = DownloadNews::Started {
            total: 12,
            bytes: 8,
            files: 2,
        };
        assert!(!download.take_news(Some(started)));
        assert!(!download.take_news(Some(DownloadNews::Progress { done: 3 })));
        assert!(matches!(
            download.state,
            DownloadState::Fetching {
                total: 12,
                bytes: 8,
                done: 3,
                ..
            }
        ));
        assert!(download.take_news(Some(DownloadNews::Finished { differ: Vec::new() })));
        let mut ended = fresh();
        assert!(!ended.take_news(None));
        assert!(matches!(ended.state, DownloadState::Failed(_)));
        let mut failed = fresh();
        failed.take_news(Some(DownloadNews::Failed {
            why: "no network".into(),
        }));
        assert!(!failed.take_news(None));
        assert_eq!(failed.state, DownloadState::Failed("no network".into()));
        let mut stopped = fresh();
        stopped.stop();
        assert!(stopped.take_news(None));
    }

    /// A part shows its bytes on disk of all its bytes; a fetch shows, once
    /// some came, its speed so far and the time left at that speed.
    #[test]
    fn a_fetch_shows_its_bytes_speed_and_time_left() {
        let elapsed = Duration::from_secs(10);
        assert_eq!(
            describe_held(1_000_000_000, 4_000_000_000),
            "1.0 GB of 4.0 GB"
        );
        assert_eq!(describe_pace(4_000_000_000, 0, elapsed), None);
        assert_eq!(
            describe_pace(4_000_000_000, 1_000_000_000, elapsed).as_deref(),
            Some("100 MB/s · 30 s left")
        );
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
            assert_eq!(read_news(&line), Some(piece));
        }
        assert_eq!(read_news("a line of hf-hub's own"), None);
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
