//! The next web turn of each session.
use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::disk::Store;

/// Compacted checkpoint file holding session IDs and their next turn numbers.
const COUNTER_FILE: &str = "turns.json";
/// Append-only journal holding single-session turn updates since the last checkpoint.
const JOURNAL_FILE: &str = "turns.log";
/// Rotated journal awaiting completion of an off-lock checkpoint compaction.
const COMPACTING_JOURNAL_FILE: &str = "turns.log.compacting";
/// Journal entry count after which the journal rotates for off-lock compaction.
const COMPACT_AFTER_ENTRIES: usize = 1024;
/// Only the owner may list or change the search folder.
const FOLDER_MODE: u32 = 0o700;

/// Exclusive advisory lock on the search folder that unlocks on drop so a
/// duplicated descriptor from a concurrent subprocess spawn cannot pin it.
struct FolderLock(
    /// Locked open directory handle.
    File,
);

impl FolderLock {
    /// Flushes directory entry updates to storage.
    fn sync_all(&self) -> io::Result<()> {
        self.0.sync_all()
    }

    /// Duplicates the underlying descriptor sharing the same open file description.
    #[cfg(test)]
    fn try_clone(&self) -> io::Result<File> {
        self.0.try_clone()
    }
}

impl Drop for FolderLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Clears the single-flight compaction flag when dropped.
struct CompactionGuard(Arc<AtomicBool>);

impl Drop for CompactionGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Deferred checkpoint write executed outside the shared `TurnCounters` lock.
pub(super) struct CompactionJob {
    /// Search folder holding `turns.json` and `turns.log.compacting`.
    folder: PathBuf,
    /// Shared folder lock held while writing `turns.json` and removing the
    /// rotated journal.
    lock: Arc<FolderLock>,
    /// Counter snapshot captured at rotation time.
    snapshot: BTreeMap<String, u64>,
    /// Releases the single-flight compaction gate once this job ends.
    _guard: CompactionGuard,
}

impl CompactionJob {
    /// Writes `turns.json` atomically, syncs the folder, and removes
    /// `turns.log.compacting` without holding the reserve lock.
    pub(super) fn run(self) -> io::Result<()> {
        write_checkpoint(&self.folder, &self.lock, &self.snapshot)?;
        match fs::remove_file(self.folder.join(COMPACTING_JOURNAL_FILE)) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        self.lock.sync_all()
    }
}

/// The next turn of each session, kept after its pages expire.
#[derive(Default)]
pub(super) struct TurnCounters {
    /// The next unused turn by session ID.
    next: BTreeMap<String, u64>,
    /// Highest next turn recorded across all sessions for O(1) unseen-parent forks.
    max_next: u64,
    /// The folder for counters that must survive a restart.
    folder: Option<PathBuf>,
    /// The open folder. Its lock keeps other writers out.
    lock: Option<Arc<FolderLock>>,
    /// Open append-only journal file positioned at its durable end.
    journal: Option<File>,
    /// Number of updates appended to `journal` since the last rotation.
    journal_entries: usize,
    /// Durable byte length of `journal`.
    journal_bytes: u64,
    /// True while a background `CompactionJob` is writing `turns.json`.
    compacting: Arc<AtomicBool>,
}

/// Atomically writes `next` to `turns.json` inside `folder` and syncs `lock`.
fn write_checkpoint(
    folder: &Path,
    lock: &FolderLock,
    next: &BTreeMap<String, u64>,
) -> io::Result<()> {
    let bytes = serde_json::to_vec(next)?;
    let temporary = Store::create_temporary_file(folder, COUNTER_FILE).map_err(io::Error::other)?;
    Store::replace_file(temporary, &bytes).map_err(io::Error::other)?;
    lock.sync_all()
}

impl TurnCounters {
    /// Keeps the counters in the given folder.
    pub(super) fn in_folder(folder: PathBuf) -> Self {
        Self {
            folder: Some(folder),
            ..Self::default()
        }
    }

    /// Reopens `turns.log` at its current end after a failed rotation attempt.
    fn reopen_journal(&mut self) -> io::Result<()> {
        let Some(folder) = &self.folder else {
            return Ok(());
        };
        let mut journal = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(folder.join(JOURNAL_FILE))?;
        let end = journal.seek(SeekFrom::End(0))?;
        self.journal = Some(journal);
        self.journal_bytes = end;
        Ok(())
    }

    /// Locks the search folder, loads `turns.json`, replays any interrupted
    /// `turns.log.compacting` and `turns.log`, and folds crash-leftover
    /// compaction logs back into `turns.json`.
    fn open_storage(&mut self) -> io::Result<()> {
        let Some(folder) = self.folder.clone() else {
            return Ok(());
        };
        DirBuilder::new()
            .recursive(true)
            .mode(FOLDER_MODE)
            .create(&folder)?;
        let lock = File::open(&folder)?;
        lock.try_lock().map_err(|error| match error {
            fs::TryLockError::WouldBlock => io::Error::new(
                ErrorKind::WouldBlock,
                format!("another server uses search_dir {}", folder.display()),
            ),
            fs::TryLockError::Error(error) => error,
        })?;
        let lock = Arc::new(FolderLock(lock));
        let mut next: BTreeMap<String, u64> = match fs::read(folder.join(COUNTER_FILE)) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(e) if e.kind() == ErrorKind::NotFound => BTreeMap::new(),
            Err(e) => return Err(e),
        };

        let compacting_path = folder.join(COMPACTING_JOURNAL_FILE);
        let had_compacting = match fs::read(&compacting_path) {
            Ok(raw) => {
                let _ = replay_journal(&raw, &mut next)?;
                true
            }
            Err(e) if e.kind() == ErrorKind::NotFound => false,
            Err(e) => return Err(e),
        };

        let journal_path = folder.join(JOURNAL_FILE);
        let existed = journal_path.exists();
        let mut journal = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&journal_path)?;
        if !existed {
            lock.sync_all()?;
        }

        let mut raw = Vec::new();
        journal.read_to_end(&mut raw)?;
        let (mut valid_len, mut entries) = replay_journal(&raw, &mut next)?;
        if had_compacting {
            write_checkpoint(&folder, &lock, &next)?;
            fs::remove_file(&compacting_path)?;
            lock.sync_all()?;
            journal.set_len(0)?;
            journal.seek(SeekFrom::Start(0))?;
            journal.sync_data()?;
            valid_len = 0;
            entries = 0;
        } else {
            if valid_len < raw.len() as u64 {
                journal.set_len(valid_len)?;
                journal.sync_data()?;
            }
            journal.seek(SeekFrom::Start(valid_len))?;
        }

        self.max_next = next.values().copied().max().unwrap_or(0);
        self.next = next;
        self.lock = Some(lock);
        self.journal = Some(journal);
        self.journal_entries = entries;
        self.journal_bytes = valid_len;
        Ok(())
    }

    /// Rotates `turns.log` to `turns.log.compacting`, opens a fresh `turns.log`,
    /// and returns a `CompactionJob` that writes `turns.json` outside the lock.
    fn start_compaction(&mut self, guard: CompactionGuard) -> io::Result<Option<CompactionJob>> {
        let (Some(folder), Some(lock)) = (self.folder.clone(), self.lock.clone()) else {
            return Ok(None);
        };
        let compacting_path = folder.join(COMPACTING_JOURNAL_FILE);
        if !compacting_path.exists() {
            let journal_path = folder.join(JOURNAL_FILE);
            self.journal = None;
            if let Err(err) = fs::rename(&journal_path, &compacting_path) {
                let _ = self.reopen_journal();
                return Err(err);
            }
            let fresh = match OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&journal_path)
            {
                Ok(file) => file,
                Err(err) => {
                    let _ = fs::rename(&compacting_path, &journal_path);
                    let _ = self.reopen_journal();
                    return Err(err);
                }
            };
            lock.sync_all()?;
            self.journal = Some(fresh);
            self.journal_bytes = 0;
        }
        self.journal_entries = 0;
        Ok(Some(CompactionJob {
            folder,
            lock,
            snapshot: self.next.clone(),
            _guard: guard,
        }))
    }

    /// Reserves one turn, past any turns copied from the parent, returning an
    /// optional `CompactionJob` to run outside the lock when the journal rotates.
    pub(super) fn reserve(
        &mut self,
        id: &str,
        parent: Option<&str>,
    ) -> io::Result<(u64, Option<CompactionJob>)> {
        if self.folder.is_some() && self.lock.is_none() {
            self.open_storage()?;
        } else if self.folder.is_some() && self.journal.is_none() {
            self.reopen_journal()?;
        }
        // A fork with an unseen parent may have copied any earlier web turn.
        let turn = self
            .next
            .get(id)
            .copied()
            .or_else(|| {
                let parent = parent?;
                Some(self.next.get(parent).copied().unwrap_or(self.max_next))
            })
            .unwrap_or(0);
        let next = turn
            .checked_add(1)
            .ok_or_else(|| io::Error::other("web turn counter is full"))?;
        if let Some(journal) = &mut self.journal {
            let mut record = serde_json::to_vec(&(id, next))?;
            record.push(b'\n');
            if let Err(err) = journal
                .write_all(&record)
                .and_then(|()| journal.sync_data())
            {
                let _ = journal.set_len(self.journal_bytes);
                let _ = journal.seek(SeekFrom::Start(self.journal_bytes));
                return Err(err);
            }
            self.journal_bytes += record.len() as u64;
            self.journal_entries += 1;
        }
        self.next.insert(id.to_owned(), next);
        self.max_next = self.max_next.max(next);
        let compaction = if self.journal_entries >= COMPACT_AFTER_ENTRIES
            && self
                .compacting
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let guard = CompactionGuard(Arc::clone(&self.compacting));
            // The update is already durable in `turns.log`; if rotation fails,
            // keep it intact and retry on a later call.
            self.start_compaction(guard).ok().flatten()
        } else {
            None
        };
        Ok((turn, compaction))
    }
}

/// Replays newline-delimited `[session_id, next_turn]` journal records into
/// `next` monotonically (keeping the maximum per session). Discards an
/// incomplete trailing record left by a crash at EOF and returns
/// `(durable_byte_length, replayed_entry_count)`.
fn replay_journal(raw: &[u8], next: &mut BTreeMap<String, u64>) -> io::Result<(u64, usize)> {
    let mut offset = 0usize;
    let mut entries = 0usize;
    while offset < raw.len() {
        let Some(rel_end) = raw[offset..].iter().position(|&b| b == b'\n') else {
            break;
        };
        let line = &raw[offset..offset + rel_end];
        let next_offset = offset + rel_end + 1;
        if line.is_empty() {
            offset = next_offset;
            continue;
        }
        match serde_json::from_slice::<(String, u64)>(line) {
            Ok((id, value)) => {
                next.entry(id)
                    .and_modify(|existing| *existing = (*existing).max(value))
                    .or_insert(value);
                entries += 1;
                offset = next_offset;
            }
            Err(err) if next_offset == raw.len() => {
                let _ = err;
                break;
            }
            Err(err) => {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("corrupt web turn journal entry: {err}"),
                ));
            }
        }
    }
    Ok((offset as u64, entries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TestDir;

    /// Session and fork turns survive a reload.
    #[test]
    fn reserves_session_and_fork_turns_across_restarts() -> io::Result<()> {
        let dir = TestDir::new("fork-turns");
        let open = || TurnCounters::in_folder(dir.0.clone());
        let mut turns = open();
        assert_eq!(turns.reserve("parent", None)?.0, 0);
        assert_eq!(turns.reserve("child", Some("parent"))?.0, 1);
        assert_eq!(turns.reserve("child", Some("parent"))?.0, 2);
        drop(turns);
        let mut turns = open();
        assert_eq!(turns.reserve("sibling", Some("parent"))?.0, 1);
        assert_eq!(turns.reserve("nested", Some("unseen"))?.0, 3);
        assert_eq!(turns.reserve("independent", None)?.0, 0);
        assert_eq!(turns.reserve("independent", Some("nested"))?.0, 1);
        assert_eq!(turns.reserve("child", None)?.0, 3);
        let error = open().reserve("other writer", None).err().unwrap();
        assert!(
            error.to_string().contains("another server uses search_dir"),
            "{error}"
        );
        Ok(())
    }

    /// Reserving one turn with thousands of historical sessions appends a small
    /// constant-size journal record instead of rewriting all history in turns.json.
    #[test]
    fn reserve_writes_constant_size_update_with_large_history() -> io::Result<()> {
        let dir = TestDir::new("turns-large-history");
        let mut history = BTreeMap::new();
        for i in 0..2_000u64 {
            history.insert(format!("historical-session-{i:04}"), i + 1);
        }
        let initial_json = serde_json::to_vec(&history)?;
        assert!(initial_json.len() > 40_000);
        fs::write(dir.0.join(COUNTER_FILE), &initial_json)?;

        let mut turns = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(turns.reserve("active-session", None)?.0, 0);
        assert_eq!(turns.reserve("active-session", None)?.0, 1);

        // turns.json stays untouched while turns.log holds only the two small records.
        assert_eq!(fs::read(dir.0.join(COUNTER_FILE))?, initial_json);
        let log_len = fs::metadata(dir.0.join(JOURNAL_FILE))?.len();
        assert!(
            log_len > 0 && log_len < 256,
            "expected small journal append, got {log_len} bytes"
        );
        drop(turns);

        // Reloading replays the journal on top of turns.json and preserves fork max.
        let mut reloaded = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(reloaded.reserve("active-session", None)?.0, 2);
        assert_eq!(reloaded.reserve("forked-unknown", Some("gone"))?.0, 2_000);
        assert_eq!(reloaded.reserve("historical-session-0042", None)?.0, 43);
        Ok(())
    }

    /// Compaction rotates the journal, folds entries into `turns.json` via the
    /// deferred job, and a partial trailing crash line is discarded on reload.
    #[test]
    fn compacts_journal_and_recovers_truncated_tail() -> io::Result<()> {
        let dir = TestDir::new("turns-compact-and-tail");
        {
            let mut turns = TurnCounters::in_folder(dir.0.clone());
            let mut job = None;
            for expected in 0..COMPACT_AFTER_ENTRIES as u64 {
                let (turn, maybe_job) = turns.reserve("steady", None)?;
                assert_eq!(turn, expected);
                if maybe_job.is_some() {
                    job = maybe_job;
                }
            }
            let job = job.expect("compaction job scheduled at threshold");
            assert_eq!(fs::metadata(dir.0.join(JOURNAL_FILE))?.len(), 0);
            assert!(dir.0.join(COMPACTING_JOURNAL_FILE).exists());
            job.run()?;
            assert!(!dir.0.join(COMPACTING_JOURNAL_FILE).exists());
            let checkpoint: BTreeMap<String, u64> =
                serde_json::from_slice(&fs::read(dir.0.join(COUNTER_FILE))?)?;
            assert_eq!(
                checkpoint.get("steady"),
                Some(&(COMPACT_AFTER_ENTRIES as u64))
            );

            // Append one more record after compaction.
            assert_eq!(turns.reserve("after", None)?.0, 0);
        }

        // Simulate a mid-write crash leaving an unterminated trailing line.
        let mut log = OpenOptions::new()
            .append(true)
            .open(dir.0.join(JOURNAL_FILE))?;
        log.write_all(b"[\"crashed\", 99")?;
        drop(log);

        let mut recovered = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(
            recovered.reserve("steady", None)?.0,
            COMPACT_AFTER_ENTRIES as u64
        );
        assert_eq!(recovered.reserve("after", None)?.0, 1);
        assert_eq!(recovered.reserve("crashed", None)?.0, 0);
        Ok(())
    }

    /// Reaching the compaction threshold rotates the journal without rewriting
    /// `turns.json` inside `reserve`, allows concurrent reservations into the
    /// fresh `turns.log` before the job runs, and preserves all updates.
    #[test]
    fn compaction_does_not_rewrite_checkpoint_inside_reserve() -> io::Result<()> {
        let dir = TestDir::new("turns-deferred-compact");
        let mut history = BTreeMap::new();
        history.insert("seed".to_string(), 1u64);
        let initial_json = serde_json::to_vec(&history)?;
        fs::write(dir.0.join(COUNTER_FILE), &initial_json)?;

        let mut turns = TurnCounters::in_folder(dir.0.clone());
        let mut job = None;
        for expected in 0..COMPACT_AFTER_ENTRIES as u64 {
            let (turn, maybe_job) = turns.reserve("steady", None)?;
            assert_eq!(turn, expected);
            if maybe_job.is_some() {
                assert!(job.is_none(), "at most one compaction job scheduled");
                job = maybe_job;
            }
        }
        assert_eq!(
            fs::read(dir.0.join(COUNTER_FILE))?,
            initial_json,
            "turns.json was rewritten synchronously inside reserve under the shared lock"
        );
        let job = job.expect("compaction job returned at threshold");

        // New reservations proceed immediately into the fresh turns.log while
        // the CompactionJob has not finished writing turns.json yet.
        assert_eq!(turns.reserve("during-compaction", None)?.0, 0);
        assert_eq!(
            turns.reserve("steady", None)?.0,
            COMPACT_AFTER_ENTRIES as u64
        );
        assert!(fs::metadata(dir.0.join(JOURNAL_FILE))?.len() > 0);

        job.run()?;
        assert!(!dir.0.join(COMPACTING_JOURNAL_FILE).exists());
        drop(turns);

        let mut reloaded = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(reloaded.reserve("seed", None)?.0, 1);
        assert_eq!(
            reloaded.reserve("steady", None)?.0,
            COMPACT_AFTER_ENTRIES as u64 + 1
        );
        assert_eq!(reloaded.reserve("during-compaction", None)?.0, 1);
        Ok(())
    }

    /// Crash recovery replays `turns.log.compacting` and `turns.log`
    /// monotonically over `turns.json` whether the crash happened before or
    /// after replacing `turns.json`.
    #[test]
    fn recovers_crash_before_and_after_checkpoint_with_compacting_journal() -> io::Result<()> {
        // Case 1: crash after rotating turns.log -> turns.log.compacting, before
        // replacing turns.json.
        let dir1 = TestDir::new("turns-crash-before-checkpoint");
        fs::write(dir1.0.join(COUNTER_FILE), br#"{"steady":5}"#)?;
        fs::write(
            dir1.0.join(COMPACTING_JOURNAL_FILE),
            b"[\"steady\",10]\n[\"from-compacting\",2]\n",
        )?;
        fs::write(
            dir1.0.join(JOURNAL_FILE),
            b"[\"steady\",11]\n[\"from-new-log\",1]\n",
        )?;
        let mut r1 = TurnCounters::in_folder(dir1.0.clone());
        assert_eq!(r1.reserve("steady", None)?.0, 11);
        assert_eq!(r1.reserve("from-compacting", None)?.0, 2);
        assert_eq!(r1.reserve("from-new-log", None)?.0, 1);
        assert!(!dir1.0.join(COMPACTING_JOURNAL_FILE).exists());

        // Case 2: crash after replacing turns.json (already at steady=20), before
        // removing stale turns.log.compacting (holding older steady=10).
        let dir2 = TestDir::new("turns-crash-after-checkpoint");
        fs::write(dir2.0.join(COUNTER_FILE), br#"{"steady":20}"#)?;
        fs::write(dir2.0.join(COMPACTING_JOURNAL_FILE), b"[\"steady\",10]\n")?;
        fs::write(dir2.0.join(JOURNAL_FILE), b"[\"steady\",21]\n")?;
        let mut r2 = TurnCounters::in_folder(dir2.0.clone());
        assert_eq!(r2.reserve("steady", None)?.0, 21);
        assert!(!dir2.0.join(COMPACTING_JOURNAL_FILE).exists());
        Ok(())
    }

    /// Dropping `TurnCounters` releases the advisory folder lock explicitly so
    /// a duplicated descriptor sharing the same open file description (such as
    /// one briefly held across a concurrent `fork` or `posix_spawn`) does not
    /// cause an immediate reopen to fail with `WouldBlock`.
    #[test]
    fn drop_unlocks_folder_when_open_file_description_is_duplicated() -> io::Result<()> {
        let dir = TestDir::new("turns-drop-unlock");
        let mut turns = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(turns.reserve("active", None)?.0, 0);
        let duplicated = turns
            .lock
            .as_ref()
            .expect("folder lock acquired after reserve")
            .try_clone()?;
        drop(turns);

        let mut reopened = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(reopened.reserve("active", None)?.0, 1);
        drop(duplicated);
        Ok(())
    }

    /// Holding a pending `CompactionJob` keeps the folder locked until the job
    /// finishes even if `TurnCounters` itself is dropped first.
    #[test]
    fn compaction_job_retains_folder_lock_until_finished() -> io::Result<()> {
        let dir = TestDir::new("turns-job-holds-lock");
        let mut turns = TurnCounters::in_folder(dir.0.clone());
        let mut job = None;
        for _ in 0..COMPACT_AFTER_ENTRIES {
            let (_, maybe_job) = turns.reserve("steady", None)?;
            if maybe_job.is_some() {
                job = maybe_job;
            }
        }
        let job = job.expect("compaction job scheduled");
        let duplicated = turns.lock.as_ref().expect("lock held").try_clone()?;
        drop(turns);

        let blocked = TurnCounters::in_folder(dir.0.clone())
            .reserve("other", None)
            .err()
            .expect("lock must stay held while CompactionJob is alive");
        assert_eq!(blocked.kind(), ErrorKind::WouldBlock);

        job.run()?;
        let mut reopened = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(
            reopened.reserve("steady", None)?.0,
            COMPACT_AFTER_ENTRIES as u64
        );
        drop(duplicated);
        Ok(())
    }
}
