//! The server's settings that the app needs, read from the server's own
//! settings file: where the server listens, its API key, how long a request
//! may take, and the history window that sets how often the app reads the
//! server's status.

use std::io::{Read, Write};
use std::ops::RangeInclusive;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::settings_window::MODELS_FILE;

/// The address that the server listens on when its settings name none: the
/// server's own default for host.
const DEFAULT_HOST: &str = "127.0.0.1";
/// The address that reaches a server that listens on every address.
const ANY_HOST: &str = "0.0.0.0";
/// The seconds that a request may take when the settings name none: the
/// server's own default for http_timeout.
const DEFAULT_HTTP_TIMEOUT_SECONDS: f64 = 60.0;
/// The seconds that the history charts span when the settings name none: the
/// server's own default for tui_history_window.
const DEFAULT_HISTORY_WINDOW_SECONDS: f64 = 60.0;
/// The environment variable that holds the API key when the settings name no
/// key file, as the server reads it.
pub const KEY_VARIABLE: &str = "EREMITE_API_KEY";
/// The characters that the server takes in an API key: its own bounds, below
/// which it does not start.
pub const KEY_CHARS: RangeInclusive<usize> = 16..=256;
/// The settings file that the server reads without --config, under the home
/// folder: in eremite's own folder.
const DEFAULT_SETTINGS_FILE: &str = ".eremite/server.json";
/// The argument that names the settings file, before its path.
const CONFIG_ARGUMENT: &str = "--config";
/// The port that a settings file of a first start names: the one that the
/// docs' examples use.
const FIRST_PORT: u16 = 8000;
/// The name of the key file that a first start makes, beside the settings
/// file.
const KEY_FILE: &str = "api-key";
/// The random bytes of a key that a first start makes: 128 bits, written as
/// 32 hex characters, within the server's bounds.
const KEY_BYTES: usize = 16;
/// Where a new key's random bytes come from.
const RANDOM_SOURCE: &str = "/dev/urandom";
/// The permissions of a new key file: its owner reads and writes it, and
/// nobody else.
const KEY_FILE_MODE: u32 = 0o600;
/// The models file of a first start: a list under `models`, with no models.
const NO_MODELS: &str = "{\n  \"models\": []\n}\n";

/// The parts of the settings file that the app reads. The rest is the
/// server's alone.
#[derive(Deserialize)]
struct SettingsFile {
    /// The port that the server listens on.
    port: u16,
    /// The IPv4 address that the server listens on, or localhost.
    host: Option<String>,
    /// The file that holds the API key.
    api_key_file: Option<String>,
    /// The seconds that a request's head, each part of its body and a stalled
    /// write may take.
    http_timeout: Option<f64>,
    /// The seconds that the history charts span.
    tui_history_window: Option<f64>,
}

/// What the app needs to read the server's status.
#[derive(Clone, Debug, PartialEq)]
pub struct ServerSettings {
    /// The server's base URL, such as http://127.0.0.1:8000.
    pub base_url: String,
    /// The host and the port, as the footer shows them.
    pub address: String,
    /// The API key that each request sends, or None when neither the key file
    /// nor the environment holds one.
    pub key: Option<String>,
    /// How long one request may take before the app counts the server as
    /// unreachable: the server's own http_timeout.
    pub request_timeout: Duration,
    /// The seconds that the history charts span, until the server answers
    /// with its own.
    pub history_window: f64,
}

/// Returns the settings file that the app reads: the one that `arguments`
/// name after --config, else the server's default under the home folder.
pub fn find_settings_path(arguments: &[String]) -> Option<PathBuf> {
    if let Some(at) = arguments
        .iter()
        .position(|argument| argument == CONFIG_ARGUMENT)
    {
        return arguments.get(at + 1).map(PathBuf::from);
    }
    std::env::var_os("HOME").map(|home| Path::new(&home).join(DEFAULT_SETTINGS_FILE))
}

/// Returns whether `arguments` name the settings file, after --config.
pub fn names_settings_file(arguments: &[String]) -> bool {
    arguments.iter().any(|argument| argument == CONFIG_ARGUMENT)
}

/// Makes what a first start needs at the settings file `path`, while it is
/// missing: its folder; the settings file, which names the port and a key
/// file beside it; that key file, with a new random key, when it is missing
/// too; and the models file beside it, with no models, while that one is
/// missing. A file that is there stays as it is. Returns the files that it
/// made.
pub fn make_first_settings(path: &Path) -> Result<Vec<PathBuf>, String> {
    let folder = path.parent().ok_or("the settings file has no folder")?;
    std::fs::create_dir_all(folder)
        .map_err(|error| format!("cannot make {}: {error}", folder.display()))?;
    let mut made = Vec::new();
    if !path.exists() {
        let key_file = folder.join(KEY_FILE);
        if !key_file.exists() {
            write_new_key(&key_file)?;
            made.push(key_file.clone());
        }
        // The server reads the key file's path as it is, so it is whole.
        let settings = serde_json::json!({"port": FIRST_PORT, "api_key_file": key_file});
        let text = serde_json::to_string_pretty(&settings)
            .map_err(|error| format!("cannot write the settings: {error}"))?;
        write_new_file(path, &(text + "\n"))?;
        made.push(path.to_path_buf());
    }
    let models = path.with_file_name(MODELS_FILE);
    if !models.exists() {
        write_new_file(&models, NO_MODELS)?;
        made.push(models);
    }
    Ok(made)
}

/// Writes `text` into a new file at `path`; refuses a file that is there.
fn write_new_file(path: &Path, text: &str) -> Result<(), String> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("cannot make {}: {error}", path.display()))?;
    file.write_all(text.as_bytes())
        .map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// Writes a new API key, KEY_BYTES random bytes in hex, into a new file at
/// `path` that only its owner reads; refuses a file that is there.
fn write_new_key(path: &Path) -> Result<(), String> {
    let mut bytes = [0u8; KEY_BYTES];
    std::fs::File::open(RANDOM_SOURCE)
        .and_then(|mut source| source.read_exact(&mut bytes))
        .map_err(|error| format!("cannot read {RANDOM_SOURCE}: {error}"))?;
    let key: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(KEY_FILE_MODE)
        .open(path)
        .map_err(|error| format!("cannot make {}: {error}", path.display()))?;
    writeln!(file, "{key}").map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// Returns `path` with a leading ~/ replaced by the home folder.
pub fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest),
        _ => PathBuf::from(path),
    }
}

/// Reads the server's settings from the settings file at `path`.
pub fn read_server_settings(path: &Path) -> Result<ServerSettings, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let file: SettingsFile = serde_json::from_str(&text)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let host = match file.host.as_deref() {
        None | Some(ANY_HOST) => DEFAULT_HOST,
        Some(host) => host,
    };
    let key = match &file.api_key_file {
        Some(key_file) => {
            let key_path = expand_home(key_file);
            let key = std::fs::read_to_string(&key_path)
                .map_err(|error| format!("cannot read {}: {error}", key_path.display()))?;
            Some(key.trim().to_string())
        }
        None => std::env::var(KEY_VARIABLE).ok(),
    };
    Ok(ServerSettings {
        base_url: format!("http://{host}:{}", file.port),
        address: format!("{host}:{}", file.port),
        key,
        request_timeout: Duration::from_secs_f64(
            file.http_timeout.unwrap_or(DEFAULT_HTTP_TIMEOUT_SECONDS),
        ),
        history_window: file
            .tui_history_window
            .unwrap_or(DEFAULT_HISTORY_WINDOW_SECONDS),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A first start makes the settings file with its port and a key file,
    /// the key file with a new key that only its owner reads, and a models
    /// file with no models. A second start makes nothing; a settings file of
    /// its own takes only the missing models file.
    #[test]
    fn a_first_start_makes_the_settings_and_a_key() {
        use std::os::unix::fs::PermissionsExt;
        let folder =
            std::env::temp_dir().join(format!("eremite-first-start-test-{}", std::process::id()));
        let path = folder.join("eremite").join("server.json");
        let made = make_first_settings(&path).unwrap();
        let settings = read_server_settings(&path).unwrap();
        let key_file = folder.join("eremite").join("api-key");
        let key = std::fs::read_to_string(&key_file).unwrap();
        let mode = std::fs::metadata(&key_file).unwrap().permissions().mode();
        let models = std::fs::read_to_string(path.with_file_name("models.json")).unwrap();
        let again = make_first_settings(&path).unwrap();
        let key_again = std::fs::read_to_string(&key_file).unwrap();
        let own = folder.join("own");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::write(own.join("server.json"), r#"{"port": 9000}"#).unwrap();
        let made_own = make_first_settings(&own.join("server.json")).unwrap();
        let own_key = own.join("api-key").exists();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(made.len(), 3);
        assert_eq!(settings.address, "127.0.0.1:8000");
        assert_eq!(settings.key.as_deref().map(str::len), Some(2 * KEY_BYTES));
        assert!(
            key.trim()
                .chars()
                .all(|character| character.is_ascii_hexdigit())
        );
        assert_eq!(mode & 0o777, KEY_FILE_MODE);
        assert_eq!(models, NO_MODELS);
        assert!(again.is_empty());
        assert_eq!(key, key_again);
        assert_eq!(made_own, [own.join("models.json")]);
        assert!(!own_key);
    }

    /// --config names the settings file; without it, the server's default
    /// under the home folder.
    #[test]
    fn the_settings_path_follows_config() {
        let arguments = [
            "eremite-app".to_string(),
            "--config".into(),
            "a.json".into(),
        ];
        assert_eq!(
            find_settings_path(&arguments),
            Some(PathBuf::from("a.json"))
        );
        let home = std::env::var_os("HOME").map(PathBuf::from);
        assert_eq!(
            find_settings_path(&["eremite-app".to_string()]),
            home.map(|home| home.join(DEFAULT_SETTINGS_FILE))
        );
    }

    /// The settings give the address, the key from its file, and the server's
    /// own defaults for what they leave out; a server on every address is
    /// reached on the loopback address.
    #[test]
    fn the_settings_give_the_address_key_and_defaults() {
        let folder = std::env::temp_dir().join(format!("eremite-app-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let key_file = folder.join("key");
        std::fs::write(&key_file, "the-key-of-this-test\n").unwrap();
        let settings_file = folder.join("server.json");
        let text = format!(
            r#"{{"port": 8123, "host": "0.0.0.0", "api_key_file": "{}"}}"#,
            key_file.display()
        );
        std::fs::write(&settings_file, text).unwrap();
        let settings = read_server_settings(&settings_file).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(settings.base_url, "http://127.0.0.1:8123");
        assert_eq!(settings.address, "127.0.0.1:8123");
        assert_eq!(settings.key.as_deref(), Some("the-key-of-this-test"));
        assert_eq!(
            settings.request_timeout,
            Duration::from_secs_f64(DEFAULT_HTTP_TIMEOUT_SECONDS)
        );
        assert_eq!(settings.history_window, DEFAULT_HISTORY_WINDOW_SECONDS);
    }
}
