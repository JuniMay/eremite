//! The session routes: GET /v1/models/{id}/sessions/{session} answers with a
//! session's text, split into messages with their tags, and DELETE asks to
//! delete the session's state. The test asks a server of the checkpoint over
//! HTTP, and is skipped without EREMITE_CHECKPOINT. EREMITE_EXPERTS optionally
//! selects GGUF experts, and EREMITE_SERVER picks the server binary (default
//! build/eremite-server):
//!
//!     EREMITE_CHECKPOINT=DIR cargo test --release \
//!       --manifest-path server/Cargo.toml --test sessions -- --nocapture

use std::net::TcpListener;
use std::path::PathBuf;

use serde_json::{Value, json};

mod common;
use common::{Server, build_config, http, one_model, root};

/// The prompt of the test's chat request.
const PROMPT: &str = "Name one color.";
/// The tokens that the test's reply may take: enough for a short answer.
const MAX_TOKENS: u64 = 8;

#[test]
fn a_sessions_text_holds_its_messages_and_its_state_can_go() {
    let Ok(checkpoint) = std::env::var("EREMITE_CHECKPOINT") else {
        eprintln!("skipped: set EREMITE_CHECKPOINT (and EREMITE_EXPERTS)");
        return;
    };
    let _model = one_model();
    let program = std::env::var("EREMITE_SERVER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root().join("build/eremite-server"));
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("a free port")
        .port();
    let key = format!("sessions-test-{}-{port}-key", std::process::id());
    // No saved states: the test writes nothing to the SSD.
    let experts = std::env::var("EREMITE_EXPERTS").ok();
    let config = build_config(
        port,
        json!({"memory": 56, "state_disk": 0}),
        &checkpoint,
        experts.as_deref(),
        json!({}),
    );
    let server = Server::start(&program, &config, &key, port);
    let models: Value = serde_json::from_slice(&server.get("/v1/models").1).unwrap_or(Value::Null);
    let id = models["data"][0]["id"]
        .as_str()
        .expect("a model")
        .to_string();
    // A short chat leaves a session in the state cache.
    let chat = json!({"model": id, "messages": [{"role": "user", "content": PROMPT}],
                      "max_tokens": MAX_TOKENS, "temperature": 0, "stream": false});
    let (code, answer) = http(port, &key, "POST", "/v1/chat/completions", Some(&chat));
    assert_eq!(code, 200, "{}", String::from_utf8_lossy(&answer));
    let status = server.settled(1);
    let session = status["sessions"][0]["session"]
        .as_u64()
        .expect("a session");
    let path = format!("/v1/models/{id}/sessions/{session}");
    let (code, answer) = server.get(&path);
    let text: Value = serde_json::from_slice(&answer).unwrap_or(Value::Null);
    assert_eq!(code, 200, "{text}");
    assert_eq!(text["session"], session, "{text}");
    assert!(text["tokens"].as_u64().is_some_and(|tokens| tokens > 0));
    assert!(text["context_length"].as_u64().is_some_and(|ctx| ctx > 0));
    let messages = text["messages"].as_array().expect("messages");
    let roles: Vec<&str> = messages
        .iter()
        .filter_map(|message| message["role"].as_str())
        .collect();
    assert!(roles.contains(&"user"), "{text}");
    assert!(roles.contains(&"assistant"), "{text}");
    // The user's message holds the prompt as text; tags stay apart.
    let user = messages
        .iter()
        .find(|message| message["role"] == "user")
        .expect("the user's message");
    let words: String = user["parts"]
        .as_array()
        .expect("parts")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect();
    assert!(words.contains(PROMPT), "{user}");
    // The message keeps the token that starts its role, as it reads.
    assert!(
        user["role_token"]
            .as_str()
            .is_some_and(|token| !token.is_empty()),
        "{user}"
    );
    // The spans follow each other through the session.
    let ends: Vec<(u64, u64)> = messages
        .iter()
        .map(|message| {
            (
                message["start"].as_u64().unwrap_or(0),
                message["end"].as_u64().unwrap_or(0),
            )
        })
        .collect();
    assert!(
        ends.windows(2).all(|pair| pair[0].1 == pair[1].0),
        "{ends:?}"
    );
    // Its state goes once the worker deletes it: each status read waits for
    // the worker's next publish.
    let (code, _) = http(port, &key, "DELETE", &path, None);
    assert_eq!(code, 202);
    while server.status()["sessions"]
        .as_array()
        .is_some_and(|sessions| sessions.iter().any(|s| s["session"] == session))
    {}
    let (code, _) = server.get(&path);
    assert_eq!(code, 404, "a deleted session has no text");
    let (code, _) = http(port, &key, "POST", &path, Some(&json!({})));
    assert_eq!(code, 405, "only GET and DELETE answer");
    println!("the session's text: {text}");
}
