//! Startup settings without model loading. A missing port, an empty key, an
//! occupied listener or a search ranking model that is not a served decision
//! model stops startup before the engine opens a checkpoint.
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{Value, json};

/// Returns the repository's folder: the folder above server/.
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_owned()
}

/// A home folder for one test, with a default settings file in it and a
/// models file beside it. The folder is removed when the test ends.
struct Home(PathBuf);

impl Home {
    /// Makes the home folder of the test `test`, with its default settings
    /// and models files.
    fn new(test: &str) -> Home {
        let dir = std::env::temp_dir().join(format!("eremite-home-{test}-{}", std::process::id()));
        let settings = json!({"port": 8008, "host": "127.0.0.1", "api_key_file": "/dev/null",
                              "reserve": 10});
        write_config(&dir.join(".eremite"), (settings, unused_model()));
        Home(dir)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes into `folder` a settings file of `settings` and, beside it, a
/// models file of `models`. Returns the settings file's path.
fn write_config(folder: &std::path::Path, (settings, models): (Value, Value)) -> PathBuf {
    std::fs::create_dir_all(folder).unwrap();
    let path = folder.join("server.json");
    std::fs::write(&path, settings.to_string()).unwrap();
    std::fs::write(folder.join("models.json"), models.to_string()).unwrap();
    path
}

/// Returns a models file that lists one model, never loaded.
fn unused_model() -> Value {
    json!({"models": [{"model": "unused-model"}]})
}

/// Runs the server with `args` in the home folder of the test `test`, or,
/// with `config`, with --config naming a settings file of its settings and,
/// beside it, a models file of its models. Returns its log, once it exited
/// before loading a model.
fn run(test: &str, args: &[String], config: Option<(Value, Value)>) -> String {
    let home = Home::new(test);
    let mut args = args.to_vec();
    if let Some(config) = config {
        let path = write_config(&home.0.join("given"), config);
        args = vec!["--config".into(), path.display().to_string()];
    }
    let child = Command::new(env!("CARGO_BIN_EXE_eremite-server"))
        .args(&args)
        .current_dir(root().join("server"))
        .env("HOME", &home.0)
        .env_remove("XDG_CONFIG_HOME")
        .env("EREMITE_API_KEY", "startup-check-key-not-a-secret")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("server starts");
    let output = child.wait_with_output().unwrap();
    assert!(
        !output.status.success(),
        "the server must stop before it loads a model"
    );
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn a_config_file_supplies_the_listener_and_key_file() {
    let config = (
        json!({"port": 8008, "api_key_file": "/dev/null"}),
        json!({"models": [{"model": "unused-model"}]}),
    );
    let error = run("config-file", &[], Some(config));
    assert!(error.contains("must have 16 to 256 characters"), "{error}");
}

#[test]
fn no_arguments_loads_the_default_home_config() {
    let error = run("no-arguments", &[], None);
    assert!(error.contains("must have 16 to 256 characters"), "{error}");
}

#[test]
fn a_config_file_s_port_must_be_free() {
    let guard = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = guard.local_addr().unwrap().port();
    let config = (
        json!({"port": port, "host": "127.0.0.1"}),
        json!({"models": [{"model": "unused-model"}]}),
    );
    let error = run("occupied-port", &[], Some(config));
    assert!(
        error.contains(&format!("cannot listen on 127.0.0.1:{port}")),
        "{error}"
    );
}

#[test]
fn a_config_file_without_a_port_is_refused() {
    let config = (json!({}), json!({"models": [{"model": "unused-model"}]}));
    let error = run("no-port", &[], Some(config));
    assert!(error.contains("no port"), "{error}");
}

#[test]
fn the_command_line_takes_only_the_config_file() {
    let error = run(
        "other-argument",
        &["-m".into(), "unused-model".into()],
        None,
    );
    assert!(error.contains("unexpected argument '-m'"), "{error}");
    assert!(error.contains("Usage: eremite-server"), "{error}");
}

#[test]
fn the_search_ranking_model_must_be_a_served_decision_model() {
    // A checkpoint folder that holds only DeepSeek's model type: the server
    // reads its family before it loads a model.
    let checkpoint =
        std::env::temp_dir().join(format!("eremite-ranking-model-{}", std::process::id()));
    std::fs::create_dir_all(&checkpoint).unwrap();
    std::fs::write(
        checkpoint.join("config.json"),
        json!({"model_type": "deepseek_v41"}).to_string(),
    )
    .unwrap();
    for (ranking_model, refusal) in [
        ("d1-2b", "search_ranking_model: no model is named d1-2b"),
        (
            "deepseek-v4.1-flash",
            "search_ranking_model: deepseek-v4.1-flash generates text: it makes no decisions",
        ),
    ] {
        let config = (
            json!({"port": 0, "host": "127.0.0.1",
                            "search_ranking_model": ranking_model}),
            json!({"models": [{"model": checkpoint}]}),
        );
        let error = run("ranking-model", &[], Some(config));
        assert!(error.contains(refusal), "{error}");
    }
    std::fs::remove_dir_all(&checkpoint).unwrap();

    // Inkling-2-Mini also generates text and cannot rank search results.
    let inkling =
        std::env::temp_dir().join(format!("eremite-ranking-inkling2-{}", std::process::id()));
    std::fs::create_dir_all(&inkling).unwrap();
    std::fs::write(
        inkling.join("config.json"),
        json!({"model_type": "inkling2_loop"}).to_string(),
    )
    .unwrap();
    let config = (
        json!({"port": 0, "host": "127.0.0.1",
                        "search_ranking_model": "inkling-2-mini"}),
        json!({"models": [{"model": inkling}]}),
    );
    let error = run("ranking-inkling2", &[], Some(config));
    assert!(
        error
            .contains("search_ranking_model: inkling-2-mini generates text: it makes no decisions"),
        "{error}"
    );
    std::fs::remove_dir_all(&inkling).unwrap();

    // Qwen4-35B-A3B also generates text and cannot rank search results.
    let qwen4 = std::env::temp_dir().join(format!("eremite-ranking-qwen4-{}", std::process::id()));
    std::fs::create_dir_all(&qwen4).unwrap();
    std::fs::write(
        qwen4.join("config.json"),
        json!({"model_type": "qwen4_moe"}).to_string(),
    )
    .unwrap();
    let config = (
        json!({"port": 0, "host": "127.0.0.1",
                        "search_ranking_model": "qwen4-35b-a3b"}),
        json!({"models": [{"model": qwen4}]}),
    );
    let error = run("ranking-qwen4", &[], Some(config));
    assert!(
        error.contains("search_ranking_model: qwen4-35b-a3b generates text: it makes no decisions"),
        "{error}"
    );
    std::fs::remove_dir_all(&qwen4).unwrap();

    // Nemotron-3.5-Transcribe is an audio transcription model and cannot rank
    // search results.
    let nemotron =
        std::env::temp_dir().join(format!("eremite-ranking-nemotron-{}", std::process::id()));
    std::fs::create_dir_all(&nemotron).unwrap();
    std::fs::write(
        nemotron.join("config.json"),
        json!({"model_type": "nemo_speechlm"}).to_string(),
    )
    .unwrap();
    let config = (
        json!({"port": 0, "host": "127.0.0.1",
                        "search_ranking_model": "nemotron-3.5-transcribe"}),
        json!({"models": [{"model": nemotron}]}),
    );
    let error = run("ranking-nemotron", &[], Some(config));
    assert!(
        error.contains(
            "search_ranking_model: nemotron-3.5-transcribe is an audio transcription model: it makes no decisions"
        ),
        "{error}"
    );
    std::fs::remove_dir_all(&nemotron).unwrap();
}
