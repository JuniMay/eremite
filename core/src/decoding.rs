//! Decode persisted token IDs without registering a model or loading its weights.
use crate::view::session::{SessionText, is_media_key, split_session_text};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

/// Length of the inverse GPT-2 byte-level alphabet table (`256 + 68` remapped bytes).
const UNBYTE_LEN: usize = 324;
/// Number of distinct single-byte values that a byte-level vocabulary must cover.
const BYTE_COUNT: usize = 256;
/// Sentinel value marking an invalid byte inside the base64 decode table.
const BASE64_INVALID: u8 = 0xff;
/// Sentinel value marking the base64 padding character `=`.
const BASE64_PAD: u8 = 0xfe;
/// Number of ASCII characters in one base64 quantum.
const BASE64_GROUP_LEN: usize = 4;
/// Number of payload bits carried by one base64 digit.
const BASE64_BITS: u32 = 6;
/// Lookup table mapping ASCII bytes to 6-bit base64 values or sentinels.
const BASE64_TABLE: [u8; BYTE_COUNT] = build_base64_table();

/// Builds the base64 decode lookup table at compile time.
const fn build_base64_table() -> [u8; BYTE_COUNT] {
    let mut table = [BASE64_INVALID; BYTE_COUNT];
    let mut i = 0u8;
    while i < 26 {
        table[(b'A' + i) as usize] = i;
        table[(b'a' + i) as usize] = i + 26;
        i += 1;
    }
    let mut d = 0u8;
    while d < 10 {
        table[(b'0' + d) as usize] = d + 52;
        d += 1;
    }
    table[b'+' as usize] = 62;
    table[b'/' as usize] = 63;
    table[b'=' as usize] = BASE64_PAD;
    table
}

/// Inverse GPT-2 byte-level alphabet mapping Unicode code points to raw bytes.
const UNBYTE: [u8; UNBYTE_LEN] = build_unbyte();

/// Builds the inverse GPT-2 byte-level alphabet table at compile time.
const fn build_unbyte() -> [u8; UNBYTE_LEN] {
    let mut table = [0u8; UNBYTE_LEN];
    let mut byte: usize = 0;
    let mut extra: usize = 0;
    while byte < BYTE_COUNT {
        let keep = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        if keep {
            table[byte] = byte as u8;
        } else {
            table[BYTE_COUNT + extra] = byte as u8;
            extra += 1;
        }
        byte += 1;
    }
    table
}

/// Decodes one standard base64 token spelling into raw bytes.
pub(crate) fn decode_base64(text: &str) -> Result<Vec<u8>, &'static str> {
    let raw = text.as_bytes();
    if raw.is_empty() || !raw.len().is_multiple_of(BASE64_GROUP_LEN) {
        return Err("invalid base64 token length");
    }
    let mut out = Vec::with_capacity((raw.len() / BASE64_GROUP_LEN) * 3);
    let groups = raw.len() / BASE64_GROUP_LEN;
    let (chunks, _) = raw.as_chunks::<BASE64_GROUP_LEN>();
    for (gi, chunk) in chunks.iter().enumerate() {
        let a = BASE64_TABLE[usize::from(chunk[0])];
        let b = BASE64_TABLE[usize::from(chunk[1])];
        let c = BASE64_TABLE[usize::from(chunk[2])];
        let d = BASE64_TABLE[usize::from(chunk[3])];
        let is_last = gi + 1 == groups;
        if a >= BASE64_PAD || b >= BASE64_PAD || c == BASE64_INVALID || d == BASE64_INVALID {
            return Err("invalid base64 character");
        }
        if (c == BASE64_PAD || d == BASE64_PAD) && !is_last {
            return Err("unexpected base64 padding");
        }
        if c == BASE64_PAD && d != BASE64_PAD {
            return Err("invalid base64 padding");
        }
        let c_val = if c == BASE64_PAD { 0 } else { u32::from(c) };
        let d_val = if d == BASE64_PAD { 0 } else { u32::from(d) };
        let triple = (u32::from(a) << (3 * BASE64_BITS))
            | (u32::from(b) << (2 * BASE64_BITS))
            | (c_val << BASE64_BITS)
            | d_val;
        out.push(((triple >> 16) & 0xff) as u8);
        if c != BASE64_PAD {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if d != BASE64_PAD {
            out.push((triple & 0xff) as u8);
        }
    }
    Ok(out)
}

/// Decodes a GPT-2 byte-level token spelling into raw bytes.
pub(crate) fn decode_byte_alphabet(text: &str) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let cp = ch as usize;
        if cp >= UNBYTE_LEN {
            return Err("tokenizer: invalid byte-alphabet token");
        }
        out.push(UNBYTE[cp]);
    }
    Ok(out)
}

/// Upper bound for a tokenizer's entry table, including unused IDs.
const MAX_PIECES: usize = 1 << 20;
/// Model-specific delimiters. Other added tokens stay visible in the raw text.
pub fn deepseek_role(token: &str) -> Option<&'static str> {
    match token {
        "<｜System｜>" => Some("system"),
        "<｜User｜>" => Some("user"),
        "<｜Assistant｜>" => Some("assistant"),
        _ => None,
    }
}
/// Qwen encodes the role in the text that follows the turn marker.
pub fn qwen_role(token: &str) -> Option<&'static str> {
    (token == "<|im_start|>").then_some("turn")
}

/// Both the live endpoint and offline reader use the same message and byte assembly.
pub fn transcript<'a>(
    session: u64,
    context_length: u64,
    ids: &[i32],
    lookup: impl Fn(i32) -> (&'a [u8], bool),
    role: fn(&str) -> Option<&'static str>,
) -> SessionText {
    SessionText {
        session,
        context_length,
        tokens: ids.len() as u64,
        messages: split_session_text(ids, lookup, role),
    }
}

/// Check only the actual ID-to-byte mapping, including added-token boundaries.
/// Weights and paths never participate in this check.
pub fn mapping_sum<'a>(count: usize, lookup: impl Fn(i32) -> (&'a [u8], bool)) -> [u8; 32] {
    let mut sum = Sha256::new();
    for id in 0..count {
        let (bytes, added) = lookup(id as i32);
        sum.update([u8::from(added)]);
        sum.update((bytes.len() as u64).to_le_bytes());
        sum.update(bytes);
    }
    sum.finalize().into()
}

/// Just the token spellings, independent of the tokenizer's encoding pipeline.
#[derive(Default)]
pub struct Vocabulary {
    /// UTF-8 fragments and their added-token flags, indexed by token ID.
    pieces: Vec<(Vec<u8>, bool)>,
}

impl Vocabulary {
    /// Bound a sparse table before growing it.
    fn set(&mut self, id: usize, bytes: Vec<u8>, added: bool) -> Result<(), String> {
        if id >= MAX_PIECES || bytes.is_empty() {
            return Err("Invalid tokenizer entry".into());
        }
        if self.pieces.len() <= id {
            self.pieces.resize_with(id + 1, Default::default);
        }
        self.pieces[id] = (bytes, added);
        Ok(())
    }
    /// Prefer the model root, then its bundled tokenizer or processor.
    pub fn open(folder: &Path) -> Result<Self, String> {
        for dir in [
            folder.to_path_buf(),
            folder.join("tokenizer"),
            folder.join("processor"),
        ] {
            let json = dir.join("tokenizer.json");
            if json.is_file() {
                return Self::json(&document(&json)?);
            }
            let ranks = dir.join("tiktoken.model");
            if ranks.is_file() {
                let config = document(&dir.join("tokenizer_config.json"))?;
                let options = document(&dir.join("config.json")).ok();
                let size = options
                    .as_ref()
                    .and_then(|o| {
                        o.pointer("/text_config/vocab_size")
                            .or_else(|| o.get("vocab_size"))
                    })
                    .and_then(Value::as_u64)
                    .unwrap_or_default();
                return Self::ranks(
                    &fs::read_to_string(ranks).map_err(|e| e.to_string())?,
                    &config,
                    size as usize,
                );
            }
        }
        Err("Tokenizer unavailable. Choose an installed model to view this state.".into())
    }
    /// Load the byte vocabulary and preserve any added-token overrides.
    fn json(root: &Value) -> Result<Self, String> {
        let mut vocab = Self::default();
        let id = |v: &Value| {
            v.as_u64()
                .and_then(|id| usize::try_from(id).ok())
                .ok_or("Invalid token ID")
        };
        let words = root
            .pointer("/model/vocab")
            .and_then(Value::as_object)
            .ok_or("Missing byte vocabulary")?;
        for entry in root["added_tokens"].as_array().into_iter().flatten() {
            let content = entry["content"].as_str().ok_or("Missing added token")?;
            vocab.set(id(&entry["id"])?, content.as_bytes().to_vec(), true)?;
        }
        for (word, rank) in words {
            let i = id(rank)?;
            if vocab.pieces.get(i).is_some_and(|p| p.1) {
                continue;
            }
            vocab.set(i, decode_byte_alphabet(word)?, false)?;
        }
        Ok(vocab)
    }
    /// Read tiktoken ranks and the reserved IDs used by the engine.
    fn ranks(lines: &str, config: &Value, size: usize) -> Result<Self, String> {
        let mut vocab = Self::default();
        for row in lines.lines().filter(|s| !s.is_empty()) {
            let (word, rank) = row.split_once(' ').ok_or("Invalid token rank")?;
            vocab.set(
                rank.parse().map_err(|_| "Invalid token rank")?,
                decode_base64(word)?,
                false,
            )?;
        }
        let base = vocab.pieces.len();
        if let Some(entries) = config["added_tokens_decoder"].as_object() {
            for (rank, entry) in entries {
                let content = entry["content"].as_str().ok_or("Missing added token")?;
                vocab.set(
                    rank.parse().map_err(|_| "Invalid added token")?,
                    content.as_bytes().to_vec(),
                    true,
                )?;
            }
        }
        if size > MAX_PIECES {
            return Err("Invalid vocabulary size".into());
        }
        for i in base..size.max(vocab.pieces.len()) {
            if vocab.pieces.get(i).is_none_or(|p| p.0.is_empty()) {
                vocab.set(i, format!("<|reserved_token_{i}|>").into_bytes(), true)?;
            }
        }
        Ok(vocab)
    }
    /// Missing pieces are rejected before decoding the conversation.
    fn piece(&self, id: i32) -> (&[u8], bool) {
        self.pieces
            .get(id as usize)
            .map_or((&[], false), |(bytes, added)| (bytes.as_slice(), *added))
    }
    /// Validate the installed tokenizer against the writer's mapping.
    pub fn mapping(&self) -> [u8; 32] {
        mapping_sum(self.pieces.len(), |id| self.piece(id))
    }
    /// Only an explicitly selected or verified tokenizer can decode an index.
    pub fn read(&self, id: u64, ids: &[i32], family: &str) -> Result<SessionText, String> {
        if ids
            .iter()
            .any(|&n| !is_media_key(n) && self.piece(n).0.is_empty())
        {
            return Err("A text token is missing. Try another tokenizer.".into());
        }
        let role: fn(&str) -> Option<&'static str> = match family {
            "deepseek_v41" | "DeepSeek V4.1" => deepseek_role,
            "qwen4_moe" | "Qwen4" => qwen_role,
            _ => |_| None,
        };
        Ok(transcript(id, 0, ids, |n| self.piece(n), role))
    }
}

/// Read one tokenizer metadata document without the engine's fatal-error path.
fn document(file: &Path) -> Result<Value, String> {
    serde_json::from_slice(&fs::read(file).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A long saved conversation with one media span keeps its original role offsets.
    #[test]
    fn saved_media_preserves_the_original_token_positions() {
        let vocab = Vocabulary::json(&serde_json::json!({
            "model": {"vocab": {"x": 0, "y": 2}},
            "added_tokens": [{"id": 3, "content": "<｜Assistant｜>"}]
        }))
        .unwrap();
        // Match the length and media span of a long saved conversation with synthetic IDs.
        const MEDIA_POSITIONS: usize = 994;
        let assistant = 1 + MEDIA_POSITIONS;
        let mut ids = vec![0; 122_815];
        for (index, token) in ids[1..assistant].iter_mut().enumerate() {
            *token = -1 - index as i32;
        }
        ids[assistant] = 3;
        let text = vocab.read(2, &ids, "deepseek_v41").unwrap();
        assert_eq!(text.tokens, 122_815);
        assert_eq!(text.messages.len(), 2);
        assert_eq!(text.messages[0].end, assistant as u64);
        assert_eq!(text.messages[1].start, assistant as u64);
        assert_eq!(text.messages[1].end, text.tokens);
        let raw = text.write_raw_text();
        assert!(raw.starts_with("x[Media]<｜Assistant｜>x"));
        assert_eq!(raw.matches("[Media]").count(), 1);
        for missing in [1, 4, -1_073_741_825, i32::MIN] {
            assert!(vocab.read(2, &[-1, missing], "deepseek_v41").is_err());
        }
    }

    /// A character split across three tokens must survive both views.
    #[test]
    fn shared_states_formats_and_unicode() {
        let a=Vocabulary::json(&serde_json::json!({"model":{"vocab":{"ä":0,"½":1,"ł":2}},"added_tokens":[{"id":3,"content":"<｜User｜>"}]})).unwrap();
        let b = Vocabulary::ranks(
            "5A== 0\nvQ== 1\noA== 2\n",
            &serde_json::json!({"added_tokens_decoder":{"3":{"content":"<｜User｜>"}}}),
            4,
        )
        .unwrap();
        assert_eq!(a.mapping(), b.mapping());
        let text = a.read(1, &[3, 0, 1, 2], "deepseek_v41").unwrap();
        assert_eq!(text.write_raw_text(), "<｜User｜>你");
        assert_eq!(text.messages[0].role, "user");
        assert!(b.read(2, &[4], "qwen4_moe").is_err());
        assert!(Vocabulary::ranks("!! 1", &Value::Null, 0).is_err());
    }
}
