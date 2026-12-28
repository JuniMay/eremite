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

impl Check {
    /// Mark paths and the listening address separately from ordinary status text.
    pub fn is_literal(&self) -> bool {
        self.passed
            && matches!(
                self.title.as_str(),
                "Server program" | "Settings file" | "Address"
            )
    }
}

/// Lists the checks of what a start needs: the server's program at `program`,
/// the settings file at `settings_path`, the API key, and each model's
/// folder that the models file names.
pub fn list_checks(program: Option<&Path>, settings_path: Option<&Path>) -> Vec<Check> {
    let mut checks = Vec::new();
    checks.push(match program {
        Some(program) if program.is_file() => Check {
            passed: true,
            title: "Server program".into(),
            detail: program.display().to_string(),
        },
        _ => Check {
            passed: false,
            title: "Server program".into(),
            detail: "Server executable missing".into(),
        },
    });
    let Some(path) = settings_path else {
        checks.push(Check {
            passed: false,
            title: "Settings file".into(),
            detail: "Home folder unavailable".into(),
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
        (Ok(_), _) if !has_port => file_check(false, "Missing or invalid port".into()),
        (Ok(_), _) => file_check(true, path.display().to_string()),
    });
    if let Ok(active) = &settings {
        checks.push(Check {
            passed: true,
            title: "Address".into(),
            detail: active.address.clone(),
        });
    }
    let key_check = |passed, detail| Check {
        passed,
        title: "API key".into(),
        detail,
    };
    let (fewest, most) = (KEY_CHARS.start(), KEY_CHARS.end());
    checks.push(match &settings {
        Ok(settings) => match &settings.key {
            Some(key) if KEY_CHARS.contains(&key.chars().count()) => {
                key_check(true, "Configured".into())
            }
            Some(_) => key_check(false, format!("Use {fewest} to {most} characters")),
            None => key_check(false, format!("Set an API key file or {KEY_VARIABLE}")),
        },
        // The settings file reads, with its port: its key file does not.
        Err(why) if has_port => key_check(false, why.clone()),
        Err(_) => key_check(false, "Check the settings file".into()),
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
                Some((name, expand_home(folder).is_dir()))
            })
            .collect();
        let missing: Vec<&str> = models
            .iter()
            .filter(|(_, found)| !found)
            .map(|(name, _)| name.as_str())
            .collect();
        checks.push(Check {
            passed: !models.is_empty() && missing.is_empty(),
            title: "Model folders".into(),
            detail: match (models.len(), missing.as_slice()) {
                (0, _) => "No models configured".into(),
                (count, []) => format!("{count} of {count} found"),
                (_, names) => format!("Missing {}", names.join(", ")),
            },
        });
    }
    checks
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The address and configuration have independent rows, even with a long path.
    #[test]
    fn startup_reports_separate_values() {
        let folder =
            std::env::temp_dir().join(format!("eremite-startup-values-{}", std::process::id()));
        std::fs::create_dir(&folder).unwrap();
        let path = folder.join("server.json");
        let key = folder.join("test-key");
        std::fs::write(&key, "synthetic-key-for-check").unwrap();
        std::fs::write(
            &path,
            serde_json::json!({"host":"127.0.0.1","port":8010,"api_key_file":key}).to_string(),
        )
        .unwrap();
        std::fs::write(
            folder.join("models.json"),
            serde_json::json!({"models":[{"model":folder}]}).to_string(),
        )
        .unwrap();
        let all = list_checks(None, Some(&path));
        std::fs::write(
            folder.join("models.json"),
            serde_json::json!({"models":[{"model":path,"id":"file"}]}).to_string(),
        )
        .unwrap();
        let bad = list_checks(None, Some(&path));
        std::fs::remove_dir_all(&folder).unwrap();
        let value = |name: &str| {
            all.iter()
                .find(|c| c.title == name)
                .map(|c| c.detail.as_str())
        };
        assert_eq!(value("Settings file"), path.to_str());
        assert_eq!(value("Address"), Some("127.0.0.1:8010"));
        assert_eq!(value("API key"), Some("Configured"));
        assert_eq!(value("Model folders"), Some("1 of 1 found"));
        assert!(
            bad.iter()
                .any(|c| c.title == "Model folders" && !c.passed && c.detail.contains("file"))
        );
    }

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
        let find =
            |checks: &[Check], name: &str| checks.iter().find(|c| c.title == name).unwrap().clone();
        assert!(find(&short, "Settings file").passed);
        let invalid = find(&short, "API key");
        assert!(!invalid.passed && invalid.detail.contains("16 to 256"));
        assert!(find(&whole, "API key").passed);
        assert!(find(&missing, "Settings file").passed);
        let err = find(&missing, "API key");
        assert!(!err.passed && err.detail.contains("cannot read"));
        assert!(!find(&checks, "Server program").passed);
        assert!(find(&checks, "Settings file").passed);
        assert_eq!(
            find(&checks, "API key").passed,
            settings.as_ref().is_some_and(|s| s.key.is_some())
        );
        let folders = find(&checks, "Model folders");
        assert!(!folders.passed);
        assert_eq!(folders.detail, "Missing gone");
    }
}
