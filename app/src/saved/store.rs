//! Local disk access for the shared States page. Reading never triggers recovery.
use eremite_core::saved::{self as index, order_by_tokens};
use eremite_core::view::status::{Place, Session, Snapshot, SnapshotKind};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File, Metadata},
    io::Read,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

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
#[derive(Debug, PartialEq, Clone)]
pub(super) struct Entry {
    /// Number on disk, independent of session numbers assigned by a running server.
    pub(super) id: u64,
    /// Saved format checksum including the model identity and token stream.
    pub(super) digest: [u8; 32],
    /// Group by tag, token mapping and row layout. Archived groups retain their source.
    pub(super) identity: String,
    /// Readable provenance when a named index was written.
    pub(super) profile: Option<index::Profile>,
    /// Number of token positions in this saved state.
    pub(super) tokens: u64,
    /// Snapshot positions and kinds, without the tensor data.
    pub(super) snapshots: Vec<Snapshot>,
    /// Exact common prefix with the next state in this checkpoint.
    shared_with_next: u64,
    /// The committed index and its required files.
    files: BTreeMap<String, Stamp>,
    /// Data files that another index still needs.
    pub(super) shared: HashSet<String>,
}
impl Entry {
    /// Provide the same tree data as a disk session returned by the status endpoint.
    pub(super) fn session(&self) -> Session {
        Session {
            number: self.id,
            saved_id: Some(self.id),
            place: Place::Ssd,
            tokens: self.tokens,
            shared_with_next: self.shared_with_next,
            snapshots: self.snapshots.clone(),
            bytes: self.files.values().map(|f| f.bytes).sum(),
            ..Default::default()
        }
    }
    /// Bytes no other state references, including this index.
    pub(super) fn exclusive(&self) -> u64 {
        self.files
            .iter()
            .filter(|(k, _)| !self.shared.contains(*k))
            .map(|(_, s)| s.bytes)
            .sum()
    }
}
/// A private, already initialized folder with an exclusive, nonblocking server-compatible lock.
pub(super) struct Locked {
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
    /// Recheck the selected index under the directory lock before decoding its tokens.
    pub(super) fn tokens(&self, id: u64, digest: [u8; 32]) -> Result<Vec<i32>, String> {
        let (current, ids) = read_index(&self.dir, id)?;
        if current.digest != digest {
            return Err("Saved state changed. Refresh before reading.".into());
        }
        self.verify()?;
        Ok(ids)
    }

    /// Do not create a directory, repair an index, or replace a missing lock.
    pub(super) fn acquire(path: &Path) -> Result<Self, String> {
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
    pub(super) fn inventory(&self) -> Result<Vec<Entry>, String> {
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
            let (entry, ids) = read_index(&self.dir, id)
                .map_err(|e| format!("State {id} is incomplete or unsupported · {e}"))?;
            for path in entry.files.keys() {
                *references.entry(path.clone()).or_insert(0usize) += 1;
            }
            entries.push((entry, ids));
        }
        entries.sort_unstable_by(|a, b| {
            b.0.identity
                .cmp(&a.0.identity)
                .then_with(|| b.0.id.cmp(&a.0.id))
        });
        let mut rows = Vec::with_capacity(entries.len());
        for group in entries.chunk_by(|a, b| a.0.identity == b.0.identity) {
            let lists = group
                .iter()
                .map(|(_, tokens)| tokens.as_slice())
                .collect::<Vec<_>>();
            for (i, prefix) in order_by_tokens(&lists) {
                let mut entry = group[i].0.clone();
                entry.shared = entry
                    .files
                    .keys()
                    .filter(|name| references[*name] > 1)
                    .cloned()
                    .collect();
                entry.shared_with_next = prefix as u64;
                rows.push(entry);
            }
        }
        self.verify()?;
        Ok(rows)
    }

    /// A confirmation applies to one exact index and the same set of shared files.
    pub(super) fn remove(&self, expected: &Entry) -> Result<(), String> {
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

/// Verify the same index, part sizes and snapshot set as the server. Never open row data.
fn read_index(dir: &Path, id: u64) -> Result<(Entry, Vec<i32>), String> {
    let name = format!("{id}.state");
    let (mut file, stamp) = open_file(&dir.join(&name))?;
    if stamp.bytes > index::MAX_INDEX_BYTES as u64 {
        return Err("Oversized saved index".into());
    }
    let mut bytes = vec![0; stamp.bytes as usize];
    file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    let (key, state) = index::decode_index(&bytes).ok_or("Invalid or unsupported saved index")?;
    let mut files = BTreeMap::from([(name, stamp)]);
    let mut check = |name: String, expected: u64| -> Result<(), String> {
        let data = regular(&dir.join(&name))?;
        if data.bytes != expected {
            return Err("Wrong data length".into());
        }
        files.insert(name, data);
        Ok(())
    };
    for p in state.parts {
        check(format!("{}-{}.rows", p.owner, p.file_number), p.bytes)?;
    }
    let mut snapshots = Vec::with_capacity(state.snapshots.len());
    for point in state.snapshots {
        let s = point.snapshot;
        check(format!("{id}-{}-{}.snap", point.version, s.pos), s.bytes)?;
        let kind = match s.kind {
            index::SnapshotKind::PromptEnd => SnapshotKind::PromptEnd,
            index::SnapshotKind::GenerationEnd => SnapshotKind::GenerationEnd,
            index::SnapshotKind::Branch => SnapshotKind::Branch,
        };
        snapshots.push(Snapshot {
            position: s.pos as u64,
            kind,
        });
    }
    snapshots.sort_unstable_by_key(|s| s.position);
    let isolated = matches!(key, index::Owner::Isolated(_));
    let (identity, profile) = match key {
        index::Owner::Legacy(bytes) => (bytes.iter().map(|b| format!("{b:02x}")).collect(), None),
        index::Owner::Named(profile) | index::Owner::Isolated(profile) => {
            let source = isolated.then_some((&profile.checkpoint, &profile.experts));
            let id = serde_json::to_string(&(
                &profile.tag,
                &profile.layout.family,
                profile.layout.row_descriptor(),
                profile.token_map,
                source,
            ))
            .expect("cache key");
            (id, Some(profile))
        }
    };
    Ok((
        Entry {
            id,
            digest: Sha256::digest(&bytes).into(),
            identity,
            profile,
            tokens: state.tokens.len() as u64,
            snapshots,
            shared_with_next: 0,
            files,
            shared: HashSet::new(),
        },
        state.tokens,
    ))
}
