//! A session's text, as its state holds it: its messages, each from the
//! special token that starts its role, with the token positions that it
//! spans, and its parts: runs of text, and every other special token as a
//! tag. The server splits a session's tokens so, and the desktop app shows
//! the messages, or the text as its tokens read.

use serde::{Deserialize, Serialize};

/// The writer stores each media position as -1 minus a 30-bit offset.
pub(crate) const MEDIA_KEY_MASK: u64 = 0x3fff_ffff;

/// Only reserved negative keys represent media positions.
pub(crate) fn is_media_key(token: i32) -> bool {
    (-1 - MEDIA_KEY_MASK as i32..=-1).contains(&token)
}

/// A part of a message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Part {
    /// A run of text.
    Text(String),
    /// A special token that starts no role: a tag, such as the start of
    /// thinking or of a tool's result.
    Tag(String),
}

/// A message of a session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    /// The role that the message's first token starts, such as user or
    /// assistant. Empty for the tokens before the first role.
    pub role: String,
    /// The special token that starts the role, as it reads. Empty for the
    /// tokens before the first role.
    pub role_token: String,
    /// The position of the message's first token.
    pub start: u64,
    /// The position after its last token.
    pub end: u64,
    /// Its parts, in order.
    pub parts: Vec<Part>,
}

/// A session's text, as the server answers it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SessionText {
    /// The session's number.
    pub session: u64,
    /// The tokens that its state holds.
    pub tokens: u64,
    /// The tokens that the model's context holds.
    pub context_length: u64,
    /// Its messages, in order.
    pub messages: Vec<Message>,
}

impl SessionText {
    /// Returns the session's text as its tokens read: each message's role
    /// token, then its runs of text and its tags, in order.
    pub fn write_raw_text(&self) -> String {
        let mut raw = String::new();
        for message in &self.messages {
            raw.push_str(&message.role_token);
            for part in &message.parts {
                let (Part::Text(text) | Part::Tag(text)) = part;
                raw.push_str(text);
            }
        }
        raw
    }
}

/// Splits `tokens` into messages. `token_text` gives a token's bytes, and
/// whether it is a special token. `find_role` gives the role whose message a
/// special token starts. Every other special token becomes a tag. The text of
/// the tokens between two special tokens is one run, so that a character that
/// spans two tokens stays whole.
pub fn split_session_text<'a>(
    tokens: &[i32],
    token_text: impl Fn(i32) -> (&'a [u8], bool),
    find_role: impl Fn(&str) -> Option<&'static str>,
) -> Vec<Message> {
    let mut messages = Vec::new();
    let mut message = Message::default();
    let mut bytes = Vec::new();
    // Ends the run of text in `bytes`, as a part of `message`.
    let end_run = |message: &mut Message, bytes: &mut Vec<u8>| {
        if !bytes.is_empty() {
            let text = String::from_utf8_lossy(bytes).into_owned();
            message.parts.push(Part::Text(text));
            bytes.clear();
        }
    };
    for (position, &token) in tokens.iter().enumerate() {
        // Adjacent keys have no recorded item boundaries. Keep the original
        // positions for message ranges and render one marker for the whole run.
        if is_media_key(token) {
            if position == 0 || !is_media_key(tokens[position - 1]) {
                bytes.extend_from_slice(b"[Media]");
            }
            continue;
        }
        let (piece, special) = token_text(token);
        if !special {
            bytes.extend_from_slice(piece);
            continue;
        }
        end_run(&mut message, &mut bytes);
        let tag = String::from_utf8_lossy(piece).into_owned();
        match find_role(&tag) {
            Some(role) => {
                message.end = position as u64;
                if !message.parts.is_empty() || !message.role.is_empty() {
                    messages.push(std::mem::take(&mut message));
                }
                message = Message {
                    role: role.to_string(),
                    role_token: tag,
                    start: position as u64,
                    ..Message::default()
                };
            }
            None => message.parts.push(Part::Tag(tag)),
        }
    }
    end_run(&mut message, &mut bytes);
    message.end = tokens.len() as u64;
    if !message.parts.is_empty() || !message.role.is_empty() {
        messages.push(message);
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tokens of a test: each token's text, and whether it is special.
    const TOKENS: [(&str, bool); 11] = [
        ("<bos>", true),
        ("<user>", true),
        ("Read the note ", false),
        ("and list the jobs.", false),
        ("<assistant>", true),
        ("<think>", true),
        ("Two jobs.", false),
        ("</think>", true),
        ("1. Stake the tomatoes.\n", false),
        ("2. Fix the tap.", false),
        ("<end>", true),
    ];

    /// The role whose message a test token starts.
    fn find_role(token: &str) -> Option<&'static str> {
        match token {
            "<user>" => Some("user"),
            "<assistant>" => Some("assistant"),
            _ => None,
        }
    }

    /// Returns the text of the test token `id`, and whether it is special.
    fn token_text(id: i32) -> (&'static [u8], bool) {
        let (text, special) = TOKENS[id as usize];
        (text.as_bytes(), special)
    }

    /// Media runs at either edge and between words never enter the vocabulary.
    #[test]
    fn media_ranges_are_text_in_both_views_without_tokenizer_lookup() {
        let messages = split_session_text(
            &[-1, -1_073_741_824, 1, 2, -12, -13, 3, -2],
            token_text,
            find_role,
        );
        let session = SessionText {
            messages,
            ..SessionText::default()
        };
        assert_eq!(
            session.write_raw_text(),
            "[Media]<user>Read the note [Media]and list the jobs.[Media]"
        );
        assert_eq!(session.messages[1].role, "user");
        assert_eq!(session.messages[1].start, 2);
        assert_eq!(session.messages[1].end, 8);
        assert!(
            session.messages[1]
                .parts
                .iter()
                .all(|part| matches!(part, Part::Text(_)))
        );
    }

    #[test]
    fn a_sessions_tokens_split_into_messages_with_their_tags() {
        let ids: Vec<i32> = (0..TOKENS.len() as i32).collect();
        let messages = split_session_text(&ids, token_text, find_role);
        let text = |text: &str| Part::Text(text.into());
        let tag = |tag: &str| Part::Tag(tag.into());
        assert_eq!(
            messages,
            [
                Message {
                    role: String::new(),
                    role_token: String::new(),
                    start: 0,
                    end: 1,
                    parts: vec![tag("<bos>")],
                },
                Message {
                    role: "user".into(),
                    role_token: "<user>".into(),
                    start: 1,
                    end: 4,
                    parts: vec![text("Read the note and list the jobs.")],
                },
                Message {
                    role: "assistant".into(),
                    role_token: "<assistant>".into(),
                    start: 4,
                    end: 11,
                    parts: vec![
                        tag("<think>"),
                        text("Two jobs."),
                        tag("</think>"),
                        text("1. Stake the tomatoes.\n2. Fix the tap."),
                        tag("<end>"),
                    ],
                },
            ]
        );
        // the raw text is every token's text, in order
        let session = SessionText {
            messages,
            ..SessionText::default()
        };
        let every_token: String = TOKENS.iter().map(|&(text, _)| text).collect();
        assert_eq!(session.write_raw_text(), every_token);
        // a character split over two tokens stays whole
        let bytes = "é".as_bytes();
        let halves = |id: i32| (&bytes[id as usize..id as usize + 1], false);
        let messages = split_session_text(&[0, 1], halves, find_role);
        assert_eq!(messages[0].parts, [text("é")]);
        assert_eq!(split_session_text(&[], token_text, find_role), []);
    }

    #[test]
    fn a_session_text_reads_as_the_server_writes_it() {
        let text = SessionText {
            session: 3,
            tokens: 4,
            context_length: 65536,
            messages: vec![Message {
                role: "user".into(),
                role_token: "<user>".into(),
                start: 0,
                end: 4,
                parts: vec![Part::Tag("<think>".into()), Part::Text("Hi".into())],
            }],
        };
        let json = serde_json::to_string(&text).expect("a session's text");
        assert!(
            json.contains(r#""role_token":"<user>""#)
                && json.contains(r#""parts":[{"tag":"<think>"},{"text":"Hi"}]"#),
            "{json}"
        );
        let read: SessionText = serde_json::from_str(&json).expect("the server's form");
        assert_eq!(read, text);
    }
}
