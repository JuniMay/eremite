//! Check that the local server has enough information to start.
use crate::config::read_settings_file;
use crate::connection::{KEY_CHARS, KEY_VARIABLE, expand_home, read_server_settings};
use serde_json::Value;
use std::path::Path;
/// A check of what a start of the server needs.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    /// Whether the start has it.
    pub passed: bool,
    /// What it checks.
    pub title: String,
    /// What it found.
    pub detail: String,
}

/// Lists the checks of what a start needs: the server's program at `program`,
/// the settings file at `settings_path`, the API key, and each model's
/// folder that the models file names.
pub fn list_checks(program: Option<&Path>, settings_path: Option<&Path>) -> Vec<Check> {
    let mut checks = Vec::new();
    checks.push(match program {
        Some(program) if program.exists() => Check {
            passed: true,
            title: "Server program".into(),
            detail: program.display().to_string(),
        },
        _ => Check {
            passed: false,
            title: "Server program".into(),
            detail: "missing next to the app: make server builds it".into(),
        },
    });
    let Some(path) = settings_path else {
        checks.push(Check {
            passed: false,
            title: "Settings file".into(),
            detail: "none: HOME is not set".into(),
        });
        return checks;
    };
    let file = read_settings_file(path);
    let settings = read_server_settings(path);
    let has_port = file.as_ref().is_ok_and(|file| {
        let port = file.get("port").and_then(Value::as_u64);
        port.is_some_and(|port| u16::try_from(port).is_ok())
    });
    let file_check = |passed, detail| Check {
        passed,
        title: "Settings file".into(),
        detail,
    };
    checks.push(match (&file, &settings) {
        (Err(why), _) => file_check(false, why.clone()),
        (Ok(_), _) if !has_port => file_check(false, format!("{} has no port", path.display())),
        (Ok(_), Ok(settings)) => {
            file_check(true, format!("{} · {}", path.display(), settings.address))
        }
        // The file reads, with its port: the key's check says what fails.
        (Ok(_), Err(_)) => file_check(true, path.display().to_string()),
    });
    let key_check = |passed, detail| Check {
        passed,
        title: "API key".into(),
        detail,
    };
    let (fewest, most) = (KEY_CHARS.start(), KEY_CHARS.end());
    checks.push(match &settings {
        Ok(settings) => match &settings.key {
            Some(key) if KEY_CHARS.contains(&key.chars().count()) => {
                key_check(true, "found; it never shows".into())
            }
            Some(_) => key_check(
                false,
                format!("the server takes {fewest} to {most} characters"),
            ),
            None => key_check(
                false,
                format!(
                    "none: the settings file names no api_key_file, and {KEY_VARIABLE} is not set"
                ),
            ),
        },
        // The settings file reads, with its port: its key file does not.
        Err(why) if has_port => key_check(false, why.clone()),
        Err(_) => key_check(false, "none: the settings file gives none".into()),
    });
    if let Ok(file) = file {
        let models: Vec<(String, bool)> = file
            .get("models")
            .and_then(|models| models.as_array())
            .into_iter()
            .flatten()
            .filter_map(|model| {
                let folder = model.get("model")?.as_str()?;
                let name = model
                    .get("id")
                    .and_then(|id| id.as_str())
                    .map(str::to_string)
                    .or_else(|| {
                        Path::new(folder)
                            .file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                    })
                    .unwrap_or_else(|| folder.to_string());
                Some((name, expand_home(folder).exists()))
            })
            .collect();
        let missing: Vec<&str> = models
            .iter()
            .filter(|(_, found)| !found)
            .map(|(name, _)| name.as_str())
            .collect();
        checks.push(Check {
            passed: !models.is_empty() && missing.is_empty(),
            title: format!(
                "{} model{}",
                models.len(),
                if models.len() == 1 { "" } else { "s" }
            ),
            detail: match (models.is_empty(), missing.as_slice()) {
                (true, _) => "none in the models file".into(),
                (false, []) => "every model's folder is there".into(),
                (false, missing) => format!("no folder for {}", missing.join(", ")),
            },
        });
    }
    checks
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_checks_name_what_a_start_lacks() {
        let folder = std::env::temp_dir().join(format!("eremite-card-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        std::fs::write(&path, r#"{"port": 8010}"#).unwrap();
        let models = format!(
            r#"{{"models": [{{"model": "{}", "id": "here"}},
                {{"model": "/no/such/folder", "id": "gone"}}]}}"#,
            folder.display()
        );
        std::fs::write(folder.join("models.json"), models).unwrap();
        let settings = crate::connection::read_server_settings(&path).ok();
        let checks = list_checks(Some(&folder.join("no-program")), Some(&path));
        // the server takes a key of 16 to 256 characters, and a key file that
        // it cannot read fails the key, not the settings file
        let key_file = folder.join("api-key");
        let with_key = format!(
            r#"{{"port": 8010, "api_key_file": "{}"}}"#,
            key_file.display()
        );
        std::fs::write(&path, &with_key).unwrap();
        std::fs::write(&key_file, "short\n").unwrap();
        let short = list_checks(None, Some(&path));
        std::fs::write(&key_file, "a-key-of-twenty-chars\n").unwrap();
        let whole = list_checks(None, Some(&path));
        std::fs::remove_file(&key_file).unwrap();
        let missing = list_checks(None, Some(&path));
        std::fs::remove_dir_all(&folder).unwrap();
        let read = |checks: &[Check], at: usize| {
            let check = &checks[at];
            (check.title.clone(), check.passed)
        };
        let settings_file = ("Settings file".to_string(), true);
        assert_eq!(read(&short, 1), settings_file);
        assert_eq!(read(&short, 2), ("API key".into(), false));
        assert!(short[2].detail.contains("16 to 256"), "{}", short[2].detail);
        assert_eq!(read(&whole, 2), ("API key".into(), true));
        assert_eq!(read(&missing, 1), settings_file);
        assert_eq!(read(&missing, 2), ("API key".into(), false));
        assert!(
            missing[2].detail.contains("cannot read"),
            "{}",
            missing[2].detail
        );
        let passed: Vec<(&str, bool)> = checks
            .iter()
            .map(|check| (check.title.as_str(), check.passed))
            .collect();
        assert_eq!(
            passed,
            [
                ("Server program", false),
                ("Settings file", true),
                (
                    "API key",
                    settings.as_ref().is_some_and(|s| s.key.is_some())
                ),
                ("2 models", false)
            ]
        );
        assert_eq!(checks[3].detail, "no folder for gone");
    }
}
