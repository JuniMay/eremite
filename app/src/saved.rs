//! Metadata-only access to a stopped server's saved KV cache.
//! Opening the server store also performs recovery. This reader never does.
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File, Metadata},
    io::{self, Read},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

/// Fixed fields of an EREMITEI version 2 index.
const HEADER: usize = 112;
/// Both row references and snapshot records occupy this many bytes.
const RECORD: usize = 32;
/// The token array contains one little-endian 32-bit ID per position.
const TOKEN: usize = 4;
/// Bound untrusted metadata before allocating. Token IDs are only streamed into the checksum.
const MAX_RECORDS: usize = 1 << 20;
/// The supported context limit in positions.
const MAX_TOKENS: u64 = 1 << 20;

/// Filesystem identity used to reject a replaced directory or file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    /// Filesystem number.
    device: u64,
    /// File number within that filesystem.
    inode: u64,
    /// Physical length of this file in bytes.
    bytes: u64,
    /// Last content change, including subsecond precision.
    modified: (i64, i64),
}
impl From<&Metadata> for Stamp {
    fn from(m: &Metadata) -> Self {
        Self {
            device: m.dev(),
            inode: m.ino(),
            bytes: m.len(),
            modified: (m.mtime(), m.mtime_nsec()),
        }
    }
}
/// Only generated basenames may enter the deletion plan.
#[derive(Debug, PartialEq, Eq, Clone)]
struct Entry {
    /// Number on disk, independent of session numbers assigned by a running server.
    id: u64,
    /// Saved format checksum including the model identity and token stream.
    digest: [u8; 32],
    /// Short checkpoint identity. It does not encode a human-readable model name.
    identity: String,
    /// Number of token positions in this saved state.
    tokens: u64,
    /// Count of branch and continuation snapshots.
    snapshots: usize,
    /// The committed index and its required files.
    files: BTreeMap<String, Stamp>,
    /// Data files that another index still needs.
    shared: HashSet<String>,
}
impl Entry {
    /// Bytes no other state references, including this index.
    fn exclusive(&self) -> u64 {
        self.files
            .iter()
            .filter(|(k, _)| !self.shared.contains(*k))
            .map(|(_, s)| s.bytes)
            .sum()
    }
}
/// A private, already initialized folder with an exclusive, nonblocking server-compatible lock.
struct Locked {
    /// The user-visible cache location.
    dir: PathBuf,
    /// Directory identity from before the scan.
    stamp: Stamp,
    /// Held across both the final scan and any confirmed removal.
    lock: File,
}
/// Reject symlinks, hard links and special files before reading any contents.
fn regular(path: &Path) -> Result<Stamp, String> {
    let m = fs::symlink_metadata(path).map_err(|e| format!("Missing cache file · {e}"))?;
    if !m.is_file() || m.nlink() != 1 {
        return Err("A saved-state file is a link or special file".into());
    }
    Ok(Stamp::from(&m))
}
/// Check that opening the path resolved to the same file.
fn open_file(path: &Path) -> Result<(File, Stamp), String> {
    let before = regular(path)?;
    let file = File::open(path).map_err(|e| e.to_string())?;
    let after = Stamp::from(&file.metadata().map_err(|e| e.to_string())?);
    if before != after {
        return Err("Cache file changed while opening it".into());
    }
    Ok((file, before))
}
impl Locked {
    /// Do not create a directory, repair an index, or replace a missing lock.
    fn acquire(path: &Path) -> Result<Self, String> {
        if !path.is_absolute() {
            return Err("Use an absolute saved-state folder".into());
        }
        let m =
            fs::symlink_metadata(path).map_err(|e| format!("Cannot inspect saved states · {e}"))?;
        if !m.is_dir() || m.mode() & 0o022 != 0 {
            return Err("The saved-state folder must be a private directory".into());
        }
        let (lock, _) = open_file(&path.join("lock"))?;
        lock.try_lock()
            .map_err(|_| "Saved states are locked. Wait for the server to stop.")?;
        let value = Self {
            dir: path.to_owned(),
            stamp: Stamp::from(&m),
            lock,
        };
        value.verify()?;
        Ok(value)
    }
    /// Refuse a path that was swapped out after the lock was acquired.
    fn verify(&self) -> Result<(), String> {
        let m = fs::symlink_metadata(&self.dir).map_err(|e| e.to_string())?;
        let lock = self.lock.metadata().map_err(|e| e.to_string())?;
        if !m.is_dir()
            || m.dev() != self.stamp.device
            || m.ino() != self.stamp.inode
            || regular(&self.dir.join("lock"))? != Stamp::from(&lock)
        {
            return Err("Saved-state folder changed. Refresh the list.".into());
        }
        Ok(())
    }

    /// Count references across the entire store, including other checkpoint identities.
    fn inventory(&self) -> Result<Vec<Entry>, String> {
        let mut entries = Vec::new();
        let mut references = HashMap::new();
        for item in fs::read_dir(&self.dir).map_err(|e| e.to_string())? {
            let name = item.map_err(|e| e.to_string())?.file_name();
            let name = name.to_string_lossy();
            let Some(stem) = name.strip_suffix(".state") else {
                continue;
            };
            let id = stem
                .parse::<u64>()
                .ok()
                .filter(|id| stem.len() <= 19 && id.to_string() == stem)
                .ok_or("Unexpected saved-state name. No files changed.")?;
            let entry = read_index(&self.dir, id)
                .map_err(|e| format!("State {id} is incomplete or unsupported · {e}"))?;
            for path in entry.files.keys() {
                *references.entry(path.clone()).or_insert(0usize) += 1;
            }
            entries.push(entry);
        }
        for item in &mut entries {
            item.shared = item
                .files
                .keys()
                .filter(|name| references[*name] > 1)
                .cloned()
                .collect();
        }
        entries.sort_unstable_by_key(|e| std::cmp::Reverse(e.id));
        self.verify()?;
        Ok(entries)
    }

    /// A confirmation applies to one exact index and the same set of shared files.
    fn remove(&self, expected: &Entry) -> Result<(), String> {
        let entries = self.inventory()?;
        let current = entries.iter().find(|item| item.id == expected.id);
        if current != Some(expected) {
            return Err("State changed. Refresh and confirm again.".into());
        }
        let index = format!("{}.state", expected.id);
        self.verify()?;
        for (name, stamp) in &expected.files {
            if regular(&self.dir.join(name))? != *stamp {
                return Err("State changed. Refresh the list.".into());
            }
        }
        // Removing the index first keeps every other committed state usable if interrupted.
        fs::remove_file(self.dir.join(&index))
            .map_err(|e| format!("Could not remove index · {e}"))?;
        for (name, stamp) in &expected.files {
            if name == &index || expected.shared.contains(name) {
                continue;
            }
            let path = self.dir.join(name);
            if self.verify().is_err()
                || regular(&path).as_ref() != Ok(stamp)
                || fs::remove_file(path).is_err()
            {
                return Err("Index removed. Some unreferenced data could not be removed.".into());
            }
        }
        Ok(())
    }
}

/// Read metadata from one version 2 index. Fixed-size records never supply paths.
fn read_index(dir: &Path, id: u64) -> Result<Entry, String> {
    let name = format!("{id}.state");
    let (mut file, stamp) = open_file(&dir.join(&name))?;
    let mut head = [0u8; HEADER];
    file.read_exact(&mut head).map_err(|e| e.to_string())?;
    if &head[..8] != b"EREMITEI" || u32_at(&head, 8) != 2 || u32_at(&head, 12) != 0 {
        return Err("Unknown format".into());
    }
    let tokens = u64_at(&head, 96);
    let parts = u32_at(&head, 104) as usize;
    let snapshots = u32_at(&head, 108) as usize;
    let records = parts + snapshots;
    if parts == 0
        || records > MAX_RECORDS
        || tokens > MAX_TOKENS
        || stamp.bytes != (HEADER + RECORD * records) as u64 + TOKEN as u64 * tokens
    {
        return Err("Invalid record counts".into());
    }
    let mut hash = Sha256::new();
    hash.update(&head[48..]);
    let mut files = BTreeMap::from([(name, stamp)]);
    let mut end = 0;
    let mut positions = HashSet::new();
    let mut record = [0u8; RECORD];
    for i in 0..records {
        file.read_exact(&mut record).map_err(|e| e.to_string())?;
        hash.update(record);
        let start = u32_at(&record, 0);
        let (name, size) = if i < parts {
            let to = u32_at(&record, 4);
            if start > end || start > to || u32_at(&record, 28) != 0 {
                return Err("Invalid row span".into());
            }
            end = to;
            (
                format!("{}-{}.rows", u64_at(&record, 16), u32_at(&record, 24)),
                u64_at(&record, 8),
            )
        } else {
            if u64::from(start) > tokens
                || !positions.insert(start)
                || u32_at(&record, 4) > 2
                || u32_at(&record, 12) != 0
            {
                return Err("Invalid snapshot".into());
            }
            (
                format!("{id}-{}-{start}.snap", u64_at(&record, 24)),
                u64_at(&record, 16),
            )
        };
        let data = regular(&dir.join(&name))?;
        if data.bytes != size {
            return Err("Wrong data length".into());
        }
        files.insert(name, data);
    }
    let expected = tokens * TOKEN as u64;
    let copied = io::copy(&mut file.take(expected), &mut hash).map_err(|e| e.to_string())?;
    let digest: [u8; 32] = hash.finalize().into();
    if u64::from(end) != tokens || copied != expected || digest[..] != head[16..48] {
        return Err("Invalid index checksum or row count".into());
    }
    let identity = head[48..54].iter().map(|b| format!("{b:02x}")).collect();
    Ok(Entry {
        id,
        digest,
        identity,
        tokens,
        snapshots,
        files,
        shared: HashSet::new(),
    })
}
/// Read one little-endian word in a fixed-size header or record.
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("fixed record"))
}
/// Read a little-endian counter in a fixed-size header or record.
fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("fixed record"))
}

use super::{
    Desktop, Frame, ui,
    visual::{caption, readings, text},
    widgets,
};
use gpui::{Context, Div, prelude::*};

/// The offline list never contains token IDs or transcript text.
#[derive(Default)]
pub(super) struct Saved {
    /// The exact folder the currently displayed list describes.
    folder: Option<PathBuf>,
    /// Valid committed entries under the last lock.
    entries: Vec<Entry>,
    /// One explicit confirmation bound to that inventory.
    armed: Option<u64>,
    /// A background scan or an already confirmed removal.
    pub busy: bool,
    /// Status or reason that actions are unavailable.
    problem: Option<String>,
}

impl Saved {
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
        self.saved.cancel();
        if self.live.is_none() || self.replay_copy.is_some() {
            return;
        }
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

    /// An offline snapshot shows only what can be proven from saved indexes.
    pub(super) fn saved_page(&self, f: Frame, cx: &Context<Self>) -> (Div, f32) {
        let m = ui();
        let path = self
            .saved
            .folder
            .as_ref()
            .map_or_else(|| "Saved KV cache".into(), |dir| dir.display().to_string());
        let mut root = widgets::group().child(self.typography.literal(
            [0., 0., f.w, m.line],
            path,
            self.colors.sub,
        ));
        let mut top = m.row;
        if self.saved.entries.is_empty() {
            let message = if self.saved.busy {
                "Checking saved states…"
            } else {
                self.saved
                    .problem
                    .as_deref()
                    .unwrap_or("No saved states in this folder")
            };
            let color = if self.saved.problem.is_some() {
                self.colors.error
            } else {
                self.colors.sub
            };
            return (
                root.child(text(
                    [0., top, f.w, m.row],
                    message.to_string(),
                    m.body,
                    color,
                )),
                top + m.row,
            );
        }
        for (index, item) in self.saved.entries.iter().enumerate() {
            let id = item.id;
            let confirm = self.saved.armed == Some(id);
            let h = m.part_row;
            let width = m.long_action();
            let label = f.w - width - 2. * m.margin;
            let card = self.card([0., top, f.w, h]);
            let action = m.part_action(f.w, width);
            let [first, second] = m.part_lines(label, false);
            let state = format!("State {id}");
            let identity = format!("Checkpoint {}", item.identity);
            let reclaim = format!(
                "{:.1} MiB exclusive",
                item.exclusive() as f64 / (1u64 << 20) as f64
            );
            let mut card = card.child(readings(
                first,
                [
                    caption(state, self.colors.ink),
                    caption(identity, self.colors.sub),
                    caption(reclaim, self.colors.sub),
                ],
            ));
            card = if confirm {
                card.child(text(
                    second,
                    format!(
                        "Remove state {id}? Keep {} shared files.",
                        item.shared.len()
                    ),
                    m.caption,
                    self.colors.error,
                ))
            } else {
                card.child(readings(
                    second,
                    [
                        caption(format!("{} tokens", item.tokens), self.colors.sub),
                        caption(format!("{} snapshots", item.snapshots), self.colors.sub),
                        caption(
                            format!("{} shared files", item.shared.len()),
                            self.colors.sub,
                        ),
                    ],
                ))
            };
            let title = if confirm { "Confirm removal" } else { "Remove" };
            card = card.child(self.button(
                action,
                ("remove-saved", index),
                title,
                confirm,
                move |s, cx| {
                    if s.page == super::SAVED
                        && s.saved_available()
                        && let Some(plan) = s.saved.confirm(id)
                    {
                        s.read_saved(Some(plan), cx)
                    }
                },
                cx,
            ));
            root = root.child(card);
            top += h + m.margin;
        }
        (root, top - m.margin)
    }
}

/// Synthetic indexes share an ordinary row file and retain their own snapshots.
#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{DirBuilderExt, symlink};
    /// One independent folder per test, never a real state directory.
    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    impl Fixture {
        /// Create only a fresh private folder and a server-style lock.
        fn new(case: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("eremite-offline-{case}-{}", std::process::id()));
            fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
            let dir = Self(path);
            File::create(dir.0.join("lock")).unwrap();
            fs::write(dir.0.join("1-0.rows"), [1, 2, 3]).unwrap();
            dir.index(1);
            dir
        }
        /// A one-position state, a shared row reference, and a private snapshot.
        fn index(&self, id: u64) {
            let mut bytes = vec![0u8; 180];
            bytes[..8].copy_from_slice(b"EREMITEI");
            bytes[8] = 2;
            bytes[48] = id as u8;
            bytes[80] = 1;
            bytes[96] = 1;
            bytes[104] = 1;
            bytes[108] = 1;
            bytes[116] = 1;
            bytes[120] = 3;
            bytes[128] = 1;
            bytes[144] = 1;
            bytes[160] = 2;
            bytes[168] = 1;
            bytes[176] = 32;
            let hash = Sha256::digest(&bytes[48..]);
            bytes[16..48].copy_from_slice(&hash);
            fs::write(self.0.join(format!("{id}-1-1.snap")), [0, 1]).unwrap();
            fs::write(self.0.join(format!("{id}.state")), bytes).unwrap();
        }
    }

    /// The same nonblocking flock is required for reading and for a subsequent deletion.
    #[test]
    fn a_held_lock_or_missing_lock_blocks_access() {
        let dir = Fixture::new("lock");
        let lock = File::open(dir.0.join("lock")).unwrap();
        lock.try_lock().unwrap();
        assert!(Locked::acquire(&dir.0).is_err());
        drop(lock);
        assert_eq!(
            Locked::acquire(&dir.0).unwrap().inventory().unwrap().len(),
            1
        );
        fs::remove_file(dir.0.join("lock")).unwrap();
        assert!(Locked::acquire(&dir.0).is_err());
        assert!(!dir.0.join("lock").exists());
    }
    /// A changed selection, Escape or pending operation requires another confirmation.
    #[test]
    fn removal_requires_two_clicks_on_the_same_current_item() {
        let dir = Fixture::new("confirm");
        dir.index(2);
        let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
        let mut page = Saved {
            entries,
            ..Default::default()
        };
        assert!(page.confirm(1).is_none());
        assert!(page.confirm(2).is_none());
        assert!(page.cancel_armed());
        assert!(page.confirm(2).is_none());
        assert_eq!(page.confirm(2).unwrap().id, 2);
        page.busy = true;
        assert!(page.confirm(1).is_none() && page.confirm(1).is_none());
    }
    /// Only the last reference can reclaim the prefix.
    #[test]
    fn shared_data_outlives_its_original_index() {
        let dir = Fixture::new("branch");
        dir.index(2);
        let locked = Locked::acquire(&dir.0).unwrap();
        let entries = locked.inventory().unwrap();
        let original = &entries[1];
        assert_eq!(original.shared.len(), 1);
        assert_eq!(original.exclusive(), 182);
        locked.remove(original).unwrap();
        assert!(!dir.0.join("1.state").exists());
        assert!(!dir.0.join("1-1-1.snap").exists());
        assert!(dir.0.join("1-0.rows").exists());
        let rest = locked.inventory().unwrap();
        assert_eq!(rest[0].exclusive(), 185);
        locked.remove(&rest[0]).unwrap();
        assert!(!dir.0.join("1-0.rows").exists());
        assert!(dir.0.join("lock").exists());
    }
    /// A new dependent, unknown index or truncated file invalidates a confirmation.
    #[test]
    fn rescan_is_mandatory_before_any_removal() {
        let dir = Fixture::new("invalid");
        let stale = Locked::acquire(&dir.0)
            .unwrap()
            .inventory()
            .unwrap()
            .pop()
            .unwrap();
        dir.index(2);
        let locked = Locked::acquire(&dir.0).unwrap();
        assert!(locked.remove(&stale).is_err());
        let current = locked.inventory().unwrap().pop().unwrap();
        let path = dir.0.join("2.state");
        let original = fs::read(&path).unwrap();
        for offset in [0, 8, 16, 96, 112, 176] {
            let mut data = original.clone();
            data[offset] ^= 1;
            fs::write(&path, &data).unwrap();
            assert!(locked.remove(&current).is_err());
            assert_eq!(fs::read(&path).unwrap(), data);
            assert!(dir.0.join("1.state").exists());
        }
        fs::write(&path, original).unwrap();
        fs::write(dir.0.join("1-0.rows"), [1]).unwrap();
        assert!(locked.remove(&current).is_err());
        assert!(dir.0.join("1.state").exists());
    }
    /// A symlink must not redirect the planner or cause an outside file to be removed.
    #[test]
    fn links_and_file_replacements_require_a_new_inventory() {
        let dir = Fixture::new("links");
        let lock = Locked::acquire(&dir.0).unwrap();
        let old = lock.inventory().unwrap().pop().unwrap();
        let part = dir.0.join("1-0.rows");
        let kept = dir.0.join("protected");
        fs::rename(&part, &kept).unwrap();
        symlink(&kept, &part).unwrap();
        assert!(lock.remove(&old).is_err());
        fs::remove_file(&part).unwrap();
        fs::copy(&kept, &part).unwrap();
        assert!(lock.remove(&old).is_err());
        assert_eq!(fs::read(kept).unwrap(), [1, 2, 3]);
        assert!(dir.0.join("1.state").exists());
    }
}
