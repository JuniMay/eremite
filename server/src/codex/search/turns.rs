//! The next web turn of each session.
use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;

use crate::disk::Store;

/// Compacted checkpoint file holding session IDs and their next turn numbers.
const COUNTER_FILE: &str = "turns.json";
/// Append-only journal holding single-session turn updates since the last checkpoint.
const JOURNAL_FILE: &str = "turns.log";
/// Journal entry count after which the journal is compacted into `turns.json`.
const COMPACT_AFTER_ENTRIES: usize = 1024;
/// Only the owner may list or change the search folder.
const FOLDER_MODE: u32 = 0o700;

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
    lock: Option<File>,
    /// Open append-only journal file positioned at its durable end.
    journal: Option<File>,
    /// Number of updates appended to `journal` since the last checkpoint.
    journal_entries: usize,
    /// Durable byte length of `journal`.
    journal_bytes: u64,
}

impl TurnCounters {
    /// Keeps the counters in the given folder.
    pub(super) fn in_folder(folder: PathBuf) -> Self {
        Self {
            folder: Some(folder),
            ..Self::default()
        }
    }

    /// Locks the search folder, loads `turns.json`, and replays `turns.log`.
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
        let mut next: BTreeMap<String, u64> = match fs::read(folder.join(COUNTER_FILE)) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(e) if e.kind() == ErrorKind::NotFound => BTreeMap::new(),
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
        let (valid_len, entries) = replay_journal(&raw, &mut next)?;
        if valid_len < raw.len() as u64 {
            journal.set_len(valid_len)?;
            journal.sync_data()?;
        }
        journal.seek(SeekFrom::Start(valid_len))?;

        self.max_next = next.values().copied().max().unwrap_or(0);
        self.next = next;
        self.lock = Some(lock);
        self.journal = Some(journal);
        self.journal_entries = entries;
        self.journal_bytes = valid_len;
        Ok(())
    }

    /// Compacts all in-memory counters into `turns.json` and truncates
    /// `turns.log` once `turns.json` and the folder are synced.
    fn compact(&mut self) -> io::Result<()> {
        let (Some(folder), Some(lock), Some(journal)) =
            (&self.folder, &self.lock, &mut self.journal)
        else {
            return Ok(());
        };
        let bytes = serde_json::to_vec(&self.next)?;
        let temporary =
            Store::create_temporary_file(folder, COUNTER_FILE).map_err(io::Error::other)?;
        Store::replace_file(temporary, &bytes).map_err(io::Error::other)?;
        lock.sync_all()?;
        journal.set_len(0)?;
        journal.seek(SeekFrom::Start(0))?;
        journal.sync_data()?;
        self.journal_bytes = 0;
        self.journal_entries = 0;
        Ok(())
    }

    /// Reserves one turn, past any turns copied from the parent.
    pub(super) fn reserve(&mut self, id: &str, parent: Option<&str>) -> io::Result<u64> {
        if self.folder.is_some() && self.lock.is_none() {
            self.open_storage()?;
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
        if self.journal_entries >= COMPACT_AFTER_ENTRIES {
            // The update is already durable in `turns.log`; keep it intact if
            // compaction fails and retry on a later call.
            let _ = self.compact();
        }
        Ok(turn)
    }
}

/// Replays newline-delimited `[session_id, next_turn]` journal records into
/// `next`. Discards an incomplete trailing record left by a crash at EOF and
/// returns `(durable_byte_length, replayed_entry_count)`.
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
                next.insert(id, value);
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
        assert_eq!(turns.reserve("parent", None)?, 0);
        assert_eq!(turns.reserve("child", Some("parent"))?, 1);
        assert_eq!(turns.reserve("child", Some("parent"))?, 2);
        drop(turns);
        let mut turns = open();
        assert_eq!(turns.reserve("sibling", Some("parent"))?, 1);
        assert_eq!(turns.reserve("nested", Some("unseen"))?, 3);
        assert_eq!(turns.reserve("independent", None)?, 0);
        assert_eq!(turns.reserve("independent", Some("nested"))?, 1);
        assert_eq!(turns.reserve("child", None)?, 3);
        let error = open().reserve("other writer", None).unwrap_err();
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
        assert_eq!(turns.reserve("active-session", None)?, 0);
        assert_eq!(turns.reserve("active-session", None)?, 1);

        // turns.json stays untouched while turns.log holds only the two small records.
        assert_eq!(fs::read(dir.0.join(COUNTER_FILE))?, initial_json);
        let log_len = fs::metadata(dir.0.join("turns.log"))?.len();
        assert!(
            log_len > 0 && log_len < 256,
            "expected small journal append, got {log_len} bytes"
        );
        drop(turns);

        // Reloading replays the journal on top of turns.json and preserves fork max.
        let mut reloaded = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(reloaded.reserve("active-session", None)?, 2);
        assert_eq!(reloaded.reserve("forked-unknown", Some("gone"))?, 2_000);
        assert_eq!(reloaded.reserve("historical-session-0042", None)?, 43);
        Ok(())
    }

    /// Compaction folds journal entries into `turns.json` and truncates
    /// `turns.log`; a partial trailing crash line is discarded on reload.
    #[test]
    fn compacts_journal_and_recovers_truncated_tail() -> io::Result<()> {
        let dir = TestDir::new("turns-compact-and-tail");
        {
            let mut turns = TurnCounters::in_folder(dir.0.clone());
            for expected in 0..COMPACT_AFTER_ENTRIES as u64 {
                assert_eq!(turns.reserve("steady", None)?, expected);
            }
            // Compaction ran on the COMPACT_AFTER_ENTRIES-th append.
            assert_eq!(fs::metadata(dir.0.join(JOURNAL_FILE))?.len(), 0);
            let checkpoint: BTreeMap<String, u64> =
                serde_json::from_slice(&fs::read(dir.0.join(COUNTER_FILE))?)?;
            assert_eq!(
                checkpoint.get("steady"),
                Some(&(COMPACT_AFTER_ENTRIES as u64))
            );

            // Append one more record after compaction.
            assert_eq!(turns.reserve("after", None)?, 0);
        }

        // Simulate a mid-write crash leaving an unterminated trailing line.
        let mut log = OpenOptions::new()
            .append(true)
            .open(dir.0.join(JOURNAL_FILE))?;
        log.write_all(b"[\"crashed\", 99")?;
        drop(log);

        let mut recovered = TurnCounters::in_folder(dir.0.clone());
        assert_eq!(
            recovered.reserve("steady", None)?,
            COMPACT_AFTER_ENTRIES as u64
        );
        assert_eq!(recovered.reserve("after", None)?, 1);
        assert_eq!(recovered.reserve("crashed", None)?, 0);
        Ok(())
    }
}
