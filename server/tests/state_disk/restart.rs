//! Private restart fixture for real checkpoint tests. Keep session text in memory.
use super::{Folder, Server, Setup, prompt_tokens, start_server_with};
use eremite_core::{decoding::Vocabulary, saved::tag::Variant, view::session::SessionText};
use serde_json::{Value, json};
use std::path::Path;

/// One isolated server, its effective model settings and the state folder shared by the run.
pub(super) struct Restart<'a> {
    /// Server owned by this test.
    pub server: Server,
    /// Shared disk fixture across launches.
    folder: &'a Folder,
    /// Expected checkpoint directory.
    checkpoint: &'a str,
    /// Per-launch cache and decoding options.
    options: Value,
    /// Phase name included in diagnostics.
    label: &'a str,
}

impl<'a> Restart<'a> {
    /// Start with the same memory guard and disk allowance for every weight variant.
    pub fn start(
        setup: &'a Setup,
        folder: &'a Folder,
        label: &'a str,
        tag: Option<&str>,
        mut options: Value,
    ) -> Self {
        if let Some(name) = tag {
            options["state_tag"] = name.into();
        }
        eprintln!("Starting {label}");
        let server = start_server_with(
            setup,
            Some(folder),
            json!({"memory":64,"reserve":2,"state_disk":2}),
            options.clone(),
        );
        Self {
            server,
            folder,
            checkpoint: &setup.checkpoint,
            options,
            label,
        }
    }

    /// Every test extends its last conversation, so the longest active sequence is its final turn.
    fn current_text(&self, status: &Value) -> SessionText {
        let id = self.options["id"].as_str().unwrap_or("deepseek-v4.1-flash");
        let number = status["sessions"]
            .as_array()
            .expect("session list")
            .iter()
            .filter(|s| s["place"] == "memory")
            .max_by_key(|s| s["tokens"].as_u64())
            .and_then(|s| s["session"].as_u64())
            .expect("completed session in memory");
        let (code, body) = self
            .server
            .get(&format!("/v1/models/{id}/sessions/{number}"));
        assert_eq!(code, 200, "{}: live transcript", self.label);
        serde_json::from_slice(&body).expect("session response")
    }

    /// Check the index after a clean shutdown, then use the desktop decoder on those exact rows.
    /// Compare messages in memory so an assertion cannot print the transcript.
    pub fn verify(self, status: &Value, reply: &Value) {
        let live = self.current_text(status);
        let label = self.label;
        assert!(
            live.tokens as i64 >= prompt_tokens(reply) && !live.messages.is_empty(),
            "{label}: incomplete live transcript"
        );
        let exit = self.server.stop_and_report_saves();
        assert!(exit.success(), "{label}: private server shutdown {exit}");
        let experts = self.options["experts"].as_str();
        let source = Variant {
            checkpoint: self.checkpoint,
            native_format: None,
            experts,
        };
        let tag = source.resolve(self.options["state_tag"].as_str());
        let fp8 = self.options["fp8_kv"].as_bool().unwrap_or(false);
        let mut found = false;
        for file in self.folder.files(".state") {
            let bytes = std::fs::read(file).expect("read private index");
            let (owner, entry) =
                eremite_server::disk::decode_index(&bytes).expect("decode private index");
            let origin = owner.checkpoint == self.checkpoint && owner.experts.as_deref() == experts;
            let named = owner.tag == tag;
            let layout = owner.layout.fp8 == fp8;
            let length = entry.tokens.len() as u64 == live.tokens;
            if !(origin && named && layout && length) {
                eprintln!(
                    "Storage: {label} other index source={origin} tag={named} format={layout} tokens={} expected={}",
                    entry.tokens.len(),
                    live.tokens
                );
                continue;
            }
            let vocab = Vocabulary::open(Path::new(self.checkpoint)).expect("offline tokenizer");
            assert!(
                vocab.mapping() == owner.token_map,
                "{label}: tokenizer map mismatch"
            );
            let offline = vocab
                .read(live.session, &entry.tokens, &owner.layout.family)
                .expect("offline transcript");
            if offline.messages == live.messages
                && offline.write_raw_text() == live.write_raw_text()
            {
                found = true;
                break;
            }
        }
        assert!(
            found,
            "{label}: no saved conversation matched live text and token ranges"
        );
    }
}
