//! Binary index format shared by the server and offline reader.
use super::{Owner, Part, Profile, SavedSnapshot, SavedState, Snapshot, SnapshotKind};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, time::SystemTime};

/// Read the retired policy only on old indexes. New indexes contain the profile alone.
#[derive(serde::Deserialize)]
struct IndexedProfile {
    /// Model and layout captured at save time.
    #[serde(flatten)]
    profile: Profile,
    /// An absent field marks a single-tag index.
    sharing: Option<String>,
}

/// The first bytes of every index.
const INDEX_MAGIC: &[u8; 8] = b"EREMITEI";
/// The index format's version. A server loads only indexes of its own format
/// version.
pub const INDEX_FORMAT_VERSION: u32 = 3;
/// Existing opaque indexes are available to the reader only.
pub const LEGACY_VERSION: u32 = 2;
/// Room for the model names, user label, origin and layout fields.
const PROFILE_LIMIT: usize = 64 * 1024;
/// The bytes of an index's head, before its parts. The head holds the magic,
/// the format version, a reserved word, the SHA-256 sum, the identity, the
/// save's version, the replaced positions, and the counts of tokens, parts and
/// snapshots. It is 8 + 4 + 4 + 32 + 32 + 8 + 8 + 8 + 4 + 4, in the order of
/// the head's fields.
pub const INDEX_HEAD_BYTES: usize = 112;

// Where each field of an index's head starts. The sum covers the bytes from
// IDENTITY_AT on.
pub const FORMAT_VERSION_AT: usize = 8;
const SUM_AT: usize = 16;
const IDENTITY_AT: usize = 48;
const SAVE_VERSION_AT: usize = 80;
const REPLACED_AT: usize = 88;
const TOKEN_COUNT_AT: usize = 96;
const PART_COUNT_AT: usize = 104;
const SNAPSHOT_COUNT_AT: usize = 108;

/// Width of the tokenizer mapping checksum, previously the opaque identity.
pub const IDENTITY_BYTES: usize = 32;
/// The bytes of the index's SHA-256 sum.
const SUM_BYTES: usize = 32;
/// A part's record: from, to, bytes, owner, file number and a reserved word.
const PART_RECORD_BYTES: usize = 32;
/// A snapshot's record: position, kind, 3 reserved bytes, stale rows, a
/// reserved word, bytes and version.
const SNAPSHOT_RECORD_BYTES: usize = 32;
/// A token: one i32.
const TOKEN_BYTES: usize = 4;

/// Bound counts before allocating from an untrusted index.
const MAX_RECORDS: usize = 1 << 20;
/// Largest supported index for the current maximum token count and record limit.
pub const MAX_INDEX_BYTES: usize = INDEX_HEAD_BYTES
    + PROFILE_LIMIT
    + MAX_RECORDS * PART_RECORD_BYTES
    + crate::limits::MAX_CONTEXT_TOKENS as usize * TOKEN_BYTES;
/// Encodes a snapshot kind as its code in the index. The codes are part of the
/// format.
fn encode_snapshot_kind(kind: SnapshotKind) -> u8 {
    kind as u8
}

/// Decodes a snapshot kind from its code in the index. Returns None for any
/// other code.
fn decode_snapshot_kind(code: u8) -> Option<SnapshotKind> {
    [
        SnapshotKind::PromptEnd,
        SnapshotKind::GenerationEnd,
        SnapshotKind::Branch,
    ]
    .into_iter()
    .find(|&kind| encode_snapshot_kind(kind) == code)
}

/// Encodes the index of `saved_state`, with the model's `identity`.
pub fn encode_index(profile: &Profile, saved_state: &SavedState) -> Vec<u8> {
    let mut index = Vec::with_capacity(
        INDEX_HEAD_BYTES
            + PART_RECORD_BYTES * saved_state.parts.len()
            + SNAPSHOT_RECORD_BYTES * saved_state.snapshots.len()
            + TOKEN_BYTES * saved_state.tokens.len(),
    );
    index.extend_from_slice(INDEX_MAGIC);
    index.extend_from_slice(&INDEX_FORMAT_VERSION.to_le_bytes());
    index.extend_from_slice(&0u32.to_le_bytes()); // a reserved word, 0
    // the sum: written as zeros, then filled in
    index.extend_from_slice(&[0u8; SUM_BYTES]);
    index.extend_from_slice(&profile.token_map);
    index.extend_from_slice(&saved_state.version.to_le_bytes());
    index.extend_from_slice(&(saved_state.replaced_positions as u64).to_le_bytes());
    index.extend_from_slice(&(saved_state.tokens.len() as u64).to_le_bytes());
    index.extend_from_slice(&(saved_state.parts.len() as u32).to_le_bytes());
    index.extend_from_slice(&(saved_state.snapshots.len() as u32).to_le_bytes());
    for part in &saved_state.parts {
        index.extend_from_slice(&(part.from as u32).to_le_bytes());
        index.extend_from_slice(&(part.to as u32).to_le_bytes());
        index.extend_from_slice(&part.bytes.to_le_bytes());
        index.extend_from_slice(&part.owner.to_le_bytes());
        index.extend_from_slice(&part.file_number.to_le_bytes());
        index.extend_from_slice(&0u32.to_le_bytes()); // a reserved word, 0
    }
    for saved_snapshot in &saved_state.snapshots {
        index.extend_from_slice(&(saved_snapshot.snapshot.pos as u32).to_le_bytes());
        // the kind's code and 3 reserved bytes
        index.extend_from_slice(&[encode_snapshot_kind(saved_snapshot.snapshot.kind), 0, 0, 0]);
        index.extend_from_slice(&(saved_snapshot.snapshot.stale_rows as u32).to_le_bytes());
        index.extend_from_slice(&0u32.to_le_bytes()); // a reserved word, 0
        index.extend_from_slice(&saved_snapshot.snapshot.bytes.to_le_bytes());
        index.extend_from_slice(&saved_snapshot.version.to_le_bytes());
    }
    for token in &saved_state.tokens {
        index.extend_from_slice(&token.to_le_bytes());
    }
    // The profile is covered by the same integrity check as the rows and token IDs.
    serde_json::to_writer(&mut index, profile).expect("serializing owned state metadata");
    let sum = Sha256::digest(&index[IDENTITY_AT..]);
    index[SUM_AT..SUM_AT + SUM_BYTES].copy_from_slice(&sum);
    index
}

/// Returns whether `index` is an index of another format version. A server of
/// that version wrote it. Only such a server loads it.
pub fn is_other_format_version(index: &[u8]) -> bool {
    let version_end = FORMAT_VERSION_AT + size_of::<u32>();
    index.len() >= version_end
        && &index[..INDEX_MAGIC.len()] == INDEX_MAGIC
        && index[FORMAT_VERSION_AT..version_end] != INDEX_FORMAT_VERSION.to_le_bytes()
}

/// Decodes an index into the model's identity and the saved state. The saved
/// state's model is None until the caller matches the identity. Returns None
/// when the index is damaged, of another format version, or inconsistent.
pub fn decode_index(index: &[u8]) -> Option<(Owner, SavedState)> {
    let read_u32_at = |at: usize| {
        let bytes = index.get(at..at + size_of::<u32>())?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    let read_u64_at = |at: usize| {
        let bytes = index.get(at..at + size_of::<u64>())?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    };
    let format = read_u32_at(FORMAT_VERSION_AT)?;
    if index.len() < INDEX_HEAD_BYTES
        || &index[..INDEX_MAGIC.len()] != INDEX_MAGIC
        || !matches!(format, LEGACY_VERSION | INDEX_FORMAT_VERSION)
        || read_u32_at(12)? != 0
        || Sha256::digest(&index[IDENTITY_AT..])[..] != index[SUM_AT..SUM_AT + SUM_BYTES]
    {
        return None;
    }
    let identity: [u8; IDENTITY_BYTES] = index[IDENTITY_AT..IDENTITY_AT + IDENTITY_BYTES]
        .try_into()
        .ok()?;
    let version = read_u64_at(SAVE_VERSION_AT)?;
    let replaced_positions = read_u64_at(REPLACED_AT)? as usize;
    let token_count = read_u64_at(TOKEN_COUNT_AT)? as usize;
    let part_count = read_u32_at(PART_COUNT_AT)? as usize;
    let snapshot_count = read_u32_at(SNAPSHOT_COUNT_AT)? as usize;
    if token_count > crate::limits::MAX_CONTEXT_TOKENS as usize
        || part_count + snapshot_count > MAX_RECORDS
    {
        return None;
    }
    let end = INDEX_HEAD_BYTES
        + PART_RECORD_BYTES * part_count
        + SNAPSHOT_RECORD_BYTES * snapshot_count
        + TOKEN_BYTES * token_count;
    let tail = index.get(end..)?;
    let owner = if format == LEGACY_VERSION {
        if !tail.is_empty() {
            return None;
        }
        Owner::Legacy(identity)
    } else {
        if tail.len() > PROFILE_LIMIT {
            return None;
        }
        let IndexedProfile {
            mut profile,
            sharing,
        } = serde_json::from_slice(tail).ok()?;
        if profile.tag.trim().is_empty() || profile.model.is_empty() {
            return None;
        }
        profile.token_map = identity;
        match sharing.as_deref() {
            None | Some("shared") => Owner::Named(profile),
            _ => Owner::Isolated(profile),
        }
    };
    let mut at = INDEX_HEAD_BYTES;
    let mut saved_state = SavedState {
        model: None,
        tokens: Vec::with_capacity(token_count),
        parts: Vec::with_capacity(part_count),
        snapshots: Vec::with_capacity(snapshot_count),
        replaced_positions,
        // the cache sets it when it adds the saved state
        last_used: 0,
        version,
        // the worker gives it a number when it adds the saved state
        session: 0,
        // the store sets it from the index's modification time
        last_used_time: SystemTime::UNIX_EPOCH,
    };
    // a part's record: from at 0, to at 4, bytes at 8, owner at 16, file
    // number at 24, a reserved word at 28
    for _ in 0..part_count {
        if read_u32_at(at + 28)? != 0 {
            return None;
        }
        saved_state.parts.push(Part {
            from: read_u32_at(at)? as usize,
            to: read_u32_at(at + 4)? as usize,
            bytes: read_u64_at(at + 8)?,
            owner: read_u64_at(at + 16)?,
            file_number: read_u32_at(at + 24)?,
        });
        at += PART_RECORD_BYTES;
    }
    // a snapshot's record: position at 0, kind at 4, stale rows at 8, a
    // reserved word at 12, bytes at 16, version at 24
    for _ in 0..snapshot_count {
        if read_u32_at(at + 12)? != 0 {
            return None;
        }
        let kind = decode_snapshot_kind(u8::try_from(read_u32_at(at + 4)?).ok()?)?;
        saved_state.snapshots.push(SavedSnapshot {
            snapshot: Snapshot {
                pos: read_u32_at(at)? as usize,
                kind,
                bytes: read_u64_at(at + 16)?,
                stale_rows: read_u32_at(at + 8)? as usize,
            },
            version: read_u64_at(at + 24)?,
        });
        at += SNAPSHOT_RECORD_BYTES;
    }
    for _ in 0..token_count {
        saved_state.tokens.push(read_u32_at(at)? as i32);
        at += TOKEN_BYTES;
    }
    // The parts must continue each other up to the state's end. The snapshots
    // must lie within it, at most one at each position.
    let parts_continue = saved_state.parts.first().is_some_and(|part| part.from == 0)
        && saved_state
            .parts
            .windows(2)
            .all(|pair| pair[1].from <= pair[0].to)
        && saved_state.parts.iter().all(|part| part.from <= part.to)
        && saved_state
            .parts
            .last()
            .is_some_and(|part| part.to == token_count);
    let mut positions = HashSet::new();
    let snapshots_fit = saved_state.snapshots.iter().all(|saved_snapshot| {
        saved_snapshot.snapshot.pos <= token_count && positions.insert(saved_snapshot.snapshot.pos)
    });
    (parts_continue && snapshots_fit).then_some((owner, saved_state))
}
