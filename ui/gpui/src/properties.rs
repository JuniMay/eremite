//! Read partial visual settings without retaining the source or changing live state.
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fmt;

/// A rejected property, including its location in the settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    /// Dotted path, or the root for invalid JSON.
    pub path: String,
    /// Reason for rejecting the value.
    pub message: String,
}
impl ConfigError {
    /// Attach the diagnostic to the property being decoded.
    pub(crate) fn new(path: &str, message: impl fmt::Display) -> Self {
        Self {
            path: path.into(),
            message: message.to_string(),
        }
    }
}
impl fmt::Display for ConfigError {
    /// Include the property path in command-line diagnostics.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}
impl std::error::Error for ConfigError {}

/// Properties are consumed once. Anything remaining is a misspelled or unsupported key.
pub(crate) struct Properties(BTreeMap<String, Value>);
impl Properties {
    /// A document consists of named groups, each holding visual values.
    pub fn parse(source: &str, groups: &[&str]) -> Result<Self, ConfigError> {
        let root: Map<String, Value> =
            serde_json::from_str(source).map_err(|e| ConfigError::new("$", e))?;
        let mut fields = BTreeMap::new();
        for (group, content) in root {
            if !groups.contains(&group.as_str()) {
                return Err(ConfigError::new(&group, "unknown group"));
            }
            let Value::Object(object) = content else {
                return Err(ConfigError::new(&group, "expected an object"));
            };
            for (key, value) in object {
                fields.insert(format!("{group}.{key}"), value);
            }
        }
        Ok(Self(fields))
    }

    /// Convert only explicit values. Inherited values already use the control's units.
    pub fn decode<T: DeserializeOwned, U>(
        &mut self,
        path: &str,
        inherited: Option<U>,
        convert: impl FnOnce(T) -> Result<U, ConfigError>,
    ) -> Result<U, ConfigError> {
        let Some(value) = self.0.remove(path) else {
            return inherited.ok_or_else(|| ConfigError::new(path, "missing built-in default"));
        };
        convert(serde_json::from_value(value).map_err(|e| ConfigError::new(path, e))?)
    }

    /// Read a property whose stored and runtime representations match.
    pub fn read<T: DeserializeOwned>(
        &mut self,
        path: &str,
        inherited: Option<T>,
    ) -> Result<T, ConfigError> {
        self.decode(path, inherited, Ok)
    }

    /// Read a bounded continuous measure.
    pub fn number(
        &mut self,
        path: &str,
        inherited: Option<f32>,
        min: f32,
        max: f32,
    ) -> Result<f32, ConfigError> {
        bounded(path, self.read(path, inherited)?, min, max)
    }

    /// Check for unknown properties after reading all the recognized ones.
    pub fn finish(self) -> Result<(), ConfigError> {
        if let Some((path, _)) = self.0.first_key_value() {
            return Err(ConfigError::new(path, "unknown property"));
        }
        Ok(())
    }
}
/// Reject invalid values before they can enter layout or animation calculations.
pub(crate) fn bounded(path: &str, value: f32, min: f32, max: f32) -> Result<f32, ConfigError> {
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(ConfigError::new(
            path,
            format!("expected a number in {min}..={max}"),
        ))
    }
}
