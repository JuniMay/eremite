//! Shared binary state index, snapshot metadata and session ordering.
//! The server owns writes. A disconnected client can inspect a checked index
//! without opening the engine or invoking store recovery.
use std::time::SystemTime;

mod index;
pub use index::{
    FORMAT_VERSION_AT, IDENTITY_BYTES, INDEX_FORMAT_VERSION, INDEX_HEAD_BYTES, LEGACY_VERSION,
    MAX_INDEX_BYTES, decode_index, encode_index, is_other_format_version,
};

pub mod tag;

/// The id of a saved state. Its files' names start with it.
pub type SavedStateId = u64;

/// Where a snapshot was taken. Saved states' index files store these numbers.
/// They never change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SnapshotKind {
    /// At a prompt's end, with the logits its next token is sampled from.
    PromptEnd = 0,
    /// At a generation's end.
    GenerationEnd = 1,
    /// At a branch point, taken during a prefill. The branch point is where a
    /// replay starts, or the end of the longest prefix that the prompt shares
    /// with any state.
    Branch = 2,
}

impl SnapshotKind {
    /// Returns the kind's name in the server's status: prompt_end,
    /// generation_end or branch.
    pub fn name(self) -> &'static str {
        match self {
            SnapshotKind::PromptEnd => "prompt_end",
            SnapshotKind::GenerationEnd => "generation_end",
            SnapshotKind::Branch => "branch",
        }
    }
}

/// A snapshot as the cache sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snapshot {
    /// The position whose rolling rows the snapshot holds.
    pub pos: usize,
    /// Where the snapshot was taken.
    pub kind: SnapshotKind,
    /// The bytes the snapshot takes.
    pub bytes: u64,
    /// The stale rows in the snapshot's rings at `pos`.
    pub stale_rows: usize,
}

impl Snapshot {
    /// Returns whether the snapshot has logits. Only a prompt-end snapshot has
    /// them.
    pub fn has_logits(&self) -> bool {
        self.kind == SnapshotKind::PromptEnd
    }
}

/// One part of a saved state: one file of rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    /// The first position whose rows the part holds.
    pub from: usize,
    /// The position after the last one.
    pub to: usize,
    /// The bytes of the part's file.
    pub bytes: u64,
    /// The saved state that created the part's file: the ID in `ID-N.rows`.
    pub owner: SavedStateId,
    /// The N in the part's file name, `ID-N.rows`.
    pub file_number: u32,
}

impl Part {
    /// Returns the owner and file number that identify the part's file.
    pub fn file_key(&self) -> (SavedStateId, u32) {
        (self.owner, self.file_number)
    }
}

/// A snapshot of a saved state, in its own file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedSnapshot {
    /// The snapshot. Its bytes are its file's bytes.
    pub snapshot: Snapshot,
    /// The save that wrote the snapshot's file: the V in `ID-V-POS.snap`.
    pub version: u64,
}

/// A state on the SSD, as the cache sees it.
#[derive(Clone, Debug)]
pub struct SavedState {
    /// The model whose identity the saved state has. It is None when no model
    /// here has that identity. Such a saved state is never loaded. It is
    /// deleted first when room is needed.
    pub model: Option<usize>,
    /// The tokens whose rows it holds, from position 0.
    pub tokens: Vec<i32>,
    /// The saved state's parts, in the order they were written. The last part
    /// ends at the saved state's end.
    pub parts: Vec<Part>,
    /// The saved state's snapshots, at most one at each position.
    pub snapshots: Vec<SavedSnapshot>,
    /// How many positions a later part wrote again. Their old rows still take
    /// room in earlier parts.
    pub replaced_positions: usize,
    /// The saved state's last load or save, on the cache's use clock. When room
    /// is needed, the least recently used saved state is deleted first.
    pub last_used: u64,
    /// The saved state's version: 1 after its first save, and one more after
    /// each append.
    pub version: u64,
    /// The number of the session whose tokens it holds: the number of the
    /// state that it was last saved from, or a number of its own for a saved
    /// state found at the start. Only memory keeps it.
    pub session: u64,
    /// When a request last used its session: at the state's last use before
    /// its save, or at its last load. Its index's modification time keeps it
    /// on the SSD.
    pub last_used_time: SystemTime,
}

impl SavedState {
    /// Counts the bytes of the saved state's snapshot files.
    pub fn count_snapshot_bytes(&self) -> u64 {
        self.snapshots
            .iter()
            .map(|saved_snapshot| saved_snapshot.snapshot.bytes)
            .sum()
    }

    /// Counts the bytes of the saved state's files.
    pub fn count_bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.bytes).sum::<u64>() + self.count_snapshot_bytes()
    }
}

/// How many tokens one slice comparison takes. Slices compare faster than
/// single tokens.
const SHARED_PREFIX_BLOCK: usize = 1024;

/// Counts the positions that two token sequences share from the start.
pub fn count_shared_prefix(tokens: &[i32], other: &[i32]) -> usize {
    let len = tokens.len().min(other.len());
    let mut shared = 0;
    while shared + SHARED_PREFIX_BLOCK <= len
        && tokens[shared..shared + SHARED_PREFIX_BLOCK]
            == other[shared..shared + SHARED_PREFIX_BLOCK]
    {
        shared += SHARED_PREFIX_BLOCK;
    }
    while shared < len && tokens[shared] == other[shared] {
        shared += 1;
    }
    shared
}

/// Orders `token_lists` by their tokens, as words are ordered by their letters.
/// Returns each list's index in that order, with the number of tokens that the
/// list shares from position 0 with the next one. The last one shares 0.
pub fn order_by_tokens(token_lists: &[&[i32]]) -> Vec<(usize, usize)> {
    let mut order: Vec<usize> = (0..token_lists.len()).collect();
    order.sort_by(|&a, &b| token_lists[a].cmp(token_lists[b]));
    order
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            let shared = order.get(k + 1).map_or(0, |&next| {
                count_shared_prefix(token_lists[i], token_lists[next])
            });
            (i, shared)
        })
        .collect()
}

/// Old identities can be grouped for display, never matched to a running model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Owner {
    /// Legacy opaque ID for manual viewing.
    Legacy([u8; IDENTITY_BYTES]),
    /// Confirmed model metadata.
    Named(Profile),
    /// A formerly separate group can be read offline but never joined by a tag alone.
    Isolated(Profile),
}

/// A visible cache name is bounded independently of the file path limits.
pub const MAX_TAG: usize = 256;

/// Physical layout reported by the registered model. The serialized KV rows
/// and rolling snapshot have independent requirements.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Layout {
    /// Model architecture, independent of its serving alias.
    pub family: String,
    /// Revision of the family's serialized state layout.
    pub version: i32,
    /// Native packed KV rows.
    pub packed: bool,
    /// Eight-bit KV rows with scale data.
    pub fp8: bool,
    /// An additional paged multi-token prediction cache.
    pub mtp_rows: bool,
    /// Rolling buffer capacity in positions, or zero when fixed by the family.
    pub ring_rows: u32,
    /// Rolling snapshot includes draft state.
    pub draft_buffers: bool,
}

impl Layout {
    /// Fixed-width layout description for the engine interface. No files are opened.
    pub fn row_descriptor(&self) -> [u8; 32] {
        let mut bytes = [0; 32];
        bytes[..4].copy_from_slice(&self.version.to_le_bytes());
        bytes[4] = self.packed.into();
        bytes[5] = self.fp8.into();
        bytes[6] = self.mtp_rows.into();
        let name = self.family.as_bytes();
        let length = name.len().min(bytes.len() - 7);
        bytes[7..7 + length].copy_from_slice(&name[..length]);
        bytes
    }
    /// Check every property needed to interpret the persistent row data.
    fn same_rows(&self, other: &Self) -> bool {
        self.family == other.family
            && self.version == other.version
            && self.packed == other.packed
            && self.fp8 == other.fp8
            && self.mtp_rows == other.mtp_rows
    }
}

/// Named owner recorded with each committed state. No sampled weights.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Profile {
    /// Display ID of the originating model.
    pub model: String,
    /// Context window as displayed at the time of the save. Does not govern cache reuse.
    pub context_length: u64,
    /// User-controlled cache namespace.
    pub tag: String,
    /// Origin of this state, for tokenizer selection and snapshot reconstruction.
    pub checkpoint: String,
    /// Expert override in use, or native weights.
    pub experts: Option<String>,
    /// Checksum of token ID spellings and added-token boundaries only.
    #[serde(skip)]
    pub token_map: [u8; 32],
    /// Actual storage requirements at save time.
    pub layout: Layout,
}

/// What can be restored without treating a format change as corruption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reuse {
    /// No match or no supported reconstruction path.
    Cold,
    /// Load compatible rows and reconstruct the rolling state from tokens.
    Replay,
    /// Both row and snapshot layouts match.
    Full,
}
impl Profile {
    /// Detect an ambiguous automatic name before allowing a different source to use it.
    pub fn automatic_collision(&self, other: &Self) -> bool {
        self.tag == other.tag
            && self.layout.family == other.layout.family
            && !self.same_source(other)
    }

    /// A changed source can require a fresh rolling snapshot even when the rows are reusable.
    fn same_source(&self, other: &Self) -> bool {
        self.checkpoint == other.checkpoint && self.experts == other.experts
    }

    /// The resolved tag and storage constraints determine eligibility.
    pub fn reuse(&self, next: &Self, can_replay: bool) -> Reuse {
        if self.tag.trim().is_empty()
            || self.tag != next.tag
            || self.token_map != next.token_map
            || !self.layout.same_rows(&next.layout)
        {
            return Reuse::Cold;
        }
        if self.layout != next.layout {
            return if can_replay {
                Reuse::Replay
            } else {
                Reuse::Cold
            };
        }
        // A different weight set must predict its own next token. DeepSeek
        // can recover rolling state using just the shared rows.
        if !self.same_source(next) && can_replay {
            return Reuse::Replay;
        }
        Reuse::Full
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// An explicit group works across aliases and checkpoint folders without another option.
    #[test]
    fn single_tag_allows_compatible_restarts() {
        let saved = Profile {
            model: "first".into(),
            checkpoint: "Qwen4-35B-A3B-FP8".into(),
            tag: "work".into(),
            ..Default::default()
        };
        let mut next = Profile {
            model: "second".into(),
            checkpoint: "Qwen4-35B-A3B-NVFP4".into(),
            ..saved.clone()
        };
        assert_eq!(saved.reuse(&next, false), Reuse::Full);
        next.layout.fp8 = true;
        assert_eq!(saved.reuse(&next, false), Reuse::Cold);
    }

    /// A readable tag permits reuse only for matching maps and row formats.
    #[test]
    fn state_tags_explicit_choice_and_layout() {
        let shared = Profile {
            tag: "work".into(),
            checkpoint: "base".into(),
            model: "chat".into(),
            ..Default::default()
        };
        let mut other = shared.clone();
        other.experts = Some("another-quant".into());
        assert_eq!(shared.reuse(&other, true), Reuse::Replay);
        other.tag = "separate".into();
        assert_eq!(shared.reuse(&other, true), Reuse::Cold);
        other.tag = shared.tag.clone();
        other.token_map[0] = 1;
        assert_eq!(shared.reuse(&other, true), Reuse::Cold);
        other.token_map = shared.token_map;
        other.layout.fp8 = true;
        assert_eq!(shared.reuse(&other, true), Reuse::Cold);
        other.layout = shared.layout.clone();
        other.layout.ring_rows = 1;
        assert_eq!(shared.reuse(&other, true), Reuse::Replay);
        assert_eq!(shared.reuse(&other, false), Reuse::Cold);
        other.layout.family = "unrelated".into();
        assert_eq!(shared.reuse(&other, true), Reuse::Cold);
        assert_eq!(shared.reuse(&shared, true), Reuse::Full);
        let expert = Profile {
            experts: Some("other".into()),
            ..shared.clone()
        };
        assert!(shared.automatic_collision(&expert));
        assert!(!shared.automatic_collision(&shared));
        assert_eq!(shared.reuse(&expert, true), Reuse::Replay);
    }
}
