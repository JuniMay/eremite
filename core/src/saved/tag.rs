//! Visible cache names derived from the checkpoint and optional expert file.
//! The desktop and server use the same rules without opening the weights.
use std::path::Path;

/// Native expert storage for the Flash checkpoints supported by the engine.
pub const FLASH_NATIVE: &str = "mxfp4";

/// A checkpoint can supply its own experts or take them from another file.
#[derive(Clone, Copy)]
pub struct Variant<'a> {
    /// Configured directory. Only its last component appears in an automatic tag.
    pub checkpoint: &'a str,
    /// Optional name of the native expert format when absent from the directory name.
    pub native_format: Option<&'a str>,
    /// The chosen external file or the first shard.
    pub experts: Option<&'a str>,
}

/// Authoritative validation for a name supplied in the editor or JSON.
pub fn valid(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= super::MAX_TAG
        && name.trim() == name
        && !name.chars().any(char::is_control)
}

/// Paths can contain whitespace and punctuation. Keep dots and quantization underscores.
fn component(path: &str) -> String {
    let leaf = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let mut name = String::new();
    for c in leaf.chars().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() || matches!(c, '.' | '_') {
            name.push(c)
        } else if !name.is_empty() && !name.ends_with('-') {
            name.push('-')
        }
    }
    if name.ends_with('-') {
        name.pop();
    }
    if name.is_empty() {
        "model".into()
    } else {
        name
    }
}

/// Canonical stem and one-based position of a GGUF shard.
pub fn shard(file: &str) -> Option<(&str, usize, usize)> {
    let stem = file.strip_suffix(".gguf")?;
    if let Some((prefix, total)) = stem.rsplit_once("-of-")
        && let Some((base, index)) = prefix.rsplit_once('-')
        && index.len() == 5
        && total.len() == 5
    {
        let index = index.parse::<usize>().ok()?;
        let total = total.parse::<usize>().ok()?;
        return (index > 0 && index <= total).then_some((base, index, total));
    }
    Some((stem, 1, 1))
}

impl Variant<'_> {
    /// Separate the checkpoint and its expert label for automatic naming and the Library.
    pub fn components(self) -> (String, String) {
        let mut base = component(self.checkpoint);
        let native = self.native_format.unwrap_or_default();
        let suffix = if let Some(path) = self.experts {
            let stem = shard(path).map_or(path, |(stem, _, _)| stem);
            let name = component(stem);
            if !native.is_empty() && base.ends_with(&format!("-{native}")) {
                base.truncate(base.len() - native.len() - 1);
            }
            let tail = name
                .strip_prefix(&base)
                .and_then(|s| s.strip_prefix('-'))
                .unwrap_or(&name);
            tail.rsplit_once("-ud-")
                .map(|(_, suffix)| suffix)
                .or_else(|| tail.strip_prefix("ud-"))
                .unwrap_or(tail)
                .to_owned()
        } else {
            native.to_owned()
        };
        (base, suffix)
    }

    /// Explicit names are literal and independent of model IDs, directories and proposal limits.
    pub fn resolve(self, configured: Option<&str>) -> String {
        if let Some(tag) = configured {
            return tag.to_owned();
        }
        let (mut base, suffix) = self.components();
        if !suffix.is_empty() && base != suffix && !base.ends_with(&format!("-{suffix}")) {
            base.push('-');
            base.push_str(&suffix);
        }
        // A long path cannot produce an invalid index. Keep the distinguishing suffix.
        if base.len() > super::MAX_TAG {
            let start = base.ceil_char_boundary(base.len() - super::MAX_TAG);
            base.drain(..start);
        }
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Renaming a serving alias or moving a directory cannot rewrite a chosen tag.
    #[test]
    fn single_tag_native_and_external_variants() {
        let native = Variant {
            checkpoint: "vendor/DeepSeek-V4.1-Flash-1214/",
            native_format: Some("mxfp4"),
            experts: None,
        };
        assert_eq!(native.resolve(None), "deepseek-v4.1-flash-1214-mxfp4");
        for (file, expected) in [
            (
                "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf",
                "iq1_m",
            ),
            (
                "other/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf",
                "q2_k_xl",
            ),
            ("other/IQ1_M.gguf", "iq1_m"),
            ("other/custom-weights.gguf", "custom-weights"),
        ] {
            let alt = Variant {
                experts: Some(file),
                ..native
            };
            assert_eq!(
                alt.resolve(None),
                format!("deepseek-v4.1-flash-1214-{expected}")
            );
            assert_eq!(alt.resolve(Some("My group")), "My group");
        }
        for kind in ["FP8", "NVFP4"] {
            let folder = format!("new/root/Qwen4-35B-A3B-{kind}");
            let source = Variant {
                checkpoint: &folder,
                native_format: None,
                experts: None,
            };
            assert_eq!(
                source.resolve(None),
                format!("qwen4-35b-a3b-{}", kind.to_ascii_lowercase())
            );
        }
        let long = "漢".repeat(crate::saved::MAX_TAG);
        let tag = Variant {
            checkpoint: &long,
            ..native
        }
        .resolve(None);
        assert!(valid(&tag) && tag.ends_with("-mxfp4"));
    }
}
