//! GET /v1/status: the desktop app's view of the server. It answers with every
//! served model's object, its kind and its live status, the control's status,
//! and the windows of the app's figures and charts. The test asks a server of
//! the checkpoint over HTTP, and is skipped without EREMITE_CHECKPOINT.
//! EREMITE_EXPERTS optionally selects GGUF experts, and EREMITE_SERVER picks
//! the server binary (default build/eremite-server):
//!
//!     EREMITE_CHECKPOINT=DIR cargo test --release \
//!       --manifest-path server/Cargo.toml --test status -- --nocapture

use std::net::TcpListener;
use std::path::PathBuf;

use serde_json::{Value, json};

mod common;
use common::{Server, build_config, http, one_model, root};

#[test]
fn the_status_route_answers_over_http() {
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
    let key = format!("status-test-{}-{port}-key", std::process::id());
    // No saved states: the test writes nothing to the SSD. The history window
    // is not the default, so the answer shows that it follows the setting.
    let experts = std::env::var("EREMITE_EXPERTS").ok();
    let config = build_config(
        port,
        json!({"memory": 56, "state_disk": 0, "tui_history_window": 90}),
        &checkpoint,
        experts.as_deref(),
        json!({}),
    );
    let _server = Server::start(&program, &config, &key, port);
    let (code, answer) = http(port, &key, "GET", "/v1/status", None);
    let status: Value = serde_json::from_slice(&answer).unwrap_or(Value::Null);
    assert_eq!(code, 200, "{status}");
    assert_eq!(status["object"], "server.status", "{status}");
    assert!(
        status["started"]
            .as_u64()
            .is_some_and(|started| started > 0)
    );
    assert_eq!(status["windows"]["history"], 90.0, "{status}");
    assert!(status["sample_seconds"].as_f64().is_some_and(|s| s > 0.0));
    assert_eq!(status["control"]["state"], "running", "{status}");
    let models = status["models"].as_array().expect("a list of models");
    assert_eq!(models.len(), 1, "{status}");
    assert_eq!(models[0]["kind"], "chat", "{status}");
    assert!(models[0]["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert!(models[0]["status"]["phase"].is_string(), "{status}");
    let (code, _) = http(port, &key, "POST", "/v1/status", Some(&json!({})));
    assert_eq!(code, 405, "only GET answers");
    let (code, _) = http(port, "not-the-key", "GET", "/v1/status", None);
    assert_eq!(code, 401, "the route needs the API key");
    println!("the status route answered: {status}");
}
