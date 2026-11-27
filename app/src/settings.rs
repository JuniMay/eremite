//! The server's settings that the app needs, read from the server's own
//! settings file: where the server listens.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// The address that the server listens on when its settings name none: the
/// server's own default for host.
const DEFAULT_HOST: &str = "127.0.0.1";
/// The address that reaches a server that listens on every address.
const ANY_HOST: &str = "0.0.0.0";
/// The settings file that the server reads without --config, under the home
/// folder.
const DEFAULT_SETTINGS_FILE: &str = ".config/eremite/server.json";

/// The parts of the settings file that the app reads. The rest is the
/// server's alone.
#[derive(Deserialize)]
struct SettingsFile {
    /// The port that the server listens on.
    port: u16,
    /// The IPv4 address that the server listens on, or localhost.
    host: Option<String>,
}

/// What the app needs to reach the server.
#[derive(Clone)]
pub struct ServerSettings {
    /// The host and the port, as the footer shows them.
    pub address: String,
}

/// Returns the settings file that the app reads: the one that `arguments`
/// name after --config, else the server's default under the home folder.
pub fn find_settings_path(arguments: &[String]) -> Option<PathBuf> {
    if let Some(at) = arguments.iter().position(|argument| argument == "--config") {
        return arguments.get(at + 1).map(PathBuf::from);
    }
    std::env::var_os("HOME").map(|home| Path::new(&home).join(DEFAULT_SETTINGS_FILE))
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
    Ok(ServerSettings {
        address: format!("{host}:{}", file.port),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The settings give the address; a server on every address is reached on
    /// the loopback address.
    #[test]
    fn the_settings_give_the_address() {
        let folder = std::env::temp_dir().join(format!("eremite-app-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let settings_file = folder.join("server.json");
        std::fs::write(
            &settings_file,
            r#"{"port": 8123, "host": "0.0.0.0", "models": []}"#,
        )
        .unwrap();
        let settings = read_server_settings(&settings_file).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(settings.address, "127.0.0.1:8123");
    }
}
