//! A local consumer of the public controls. It never connects to a server.
mod gallery;
/// Inspector state and layout for this example.
mod panel;
use eremite_gpui::{Design, field, meter, motion, navigation, place, surface, track, widgets};
use gpui::{
    App, Bounds, Context, FocusHandle, FontWeight, KeyBinding, KeyDownEvent, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, QuitMode, Role, TitlebarOptions, Window,
    WindowBounds, WindowOptions, actions, div, prelude::*, px, rgb, rgba, size,
};
use std::time::Instant;
actions!(gallery, [Exit, Next, Previous]);

/// Replay and window options that accompany an optional style and theme.
type Flags = std::collections::BTreeSet<String>;

/// Open the interactive component sheet.
fn main() {
    match load_options(std::env::args_os().skip(1), |path| {
        std::fs::read_to_string(path)
    }) {
        Ok((design, flags)) => gallery::launch(design, flags),
        Err(reason) => {
            eprintln!("gallery: {reason}");
            std::process::exit(2);
        }
    }
}

/// Load explicit overrides once before opening a window. The host owns all file access.
fn load_options(
    args: impl Iterator<Item = std::ffi::OsString>,
    read: impl Fn(&std::path::Path) -> std::io::Result<String>,
) -> Result<(Design, Flags), String> {
    let mut flags = Flags::new();
    let mut args = args.peekable();
    let mut design = Design::default();
    while let Some(arg) = args.next() {
        let style = arg == "--style";
        if !style && arg != "--theme" {
            if let Ok(flag) = arg.into_string() {
                flags.insert(flag);
            }
            continue;
        }
        let file = args
            .next_if(|s| !s.to_string_lossy().starts_with("--"))
            .ok_or_else(|| format!("{} needs a JSON file path", arg.to_string_lossy()))?;
        let path = std::path::Path::new(&file);
        let source = read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        design = if style {
            design
                .style()
                .overlay(&source)
                .map(|style| design.with_style(style))
        } else {
            design
                .theme
                .overlay(&source)
                .map(|theme| design.with_theme(theme))
        }
        .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok((design, flags))
}
/// Regression checks.
#[cfg(test)]
mod tests {
    use super::*;
    /// Both override flags work together in any order and later files inherit earlier values.
    #[test]
    fn gallery_overrides_share_the_library_parser() {
        let args = [
            "--theme",
            "ink",
            "--style",
            "compact",
            "--theme",
            "dark",
            "--gallery-smoke",
        ];
        let (d, flags) = load_options(args.into_iter().map(Into::into), |path| {
            Ok(match path.to_str().unwrap() {
                "ink" => r##"{"light":{"text":"#662244"}}"##,
                "compact" => {
                    r#"{"geometry":{"clearance":0.18,"shape":"rounded"},"lighting":{"bevel":0.8}}"#
                }
                "dark" => r##"{"dark":{"accent":"#ABABAB"}}"##,
                _ => panic!("unexpected input file"),
            }
            .into())
        })
        .unwrap();
        assert_eq!(flags, Flags::from(["--gallery-smoke".to_owned()]));
        assert_eq!(d.ink(), 0x662244);
        assert_eq!(d.theme.dark.accent, 0xababab);
        assert_eq!(d[panel::Param::Clearance], 18.);
        assert!(d.rounded);
        let initial = panel::Settings::new(d);
        assert_eq!(initial.design[panel::Param::Bevel], 80.);
        assert_eq!(
            initial.layout,
            panel::Settings::new(Design::default()).layout
        );
    }
    /// Invalid settings identify the flag or file and the invalid field before opening a window.
    #[test]
    fn invalid_gallery_files_have_context() {
        let error = load_options(
            ["--style", "--theme"].into_iter().map(Into::into),
            |_| unreachable!(),
        )
        .unwrap_err();
        assert!(error.contains("--style"));
        let error = load_options(["--theme", "bad.json"].into_iter().map(Into::into), |_| {
            Ok(r#"{"dark":{"text":123}}"#.into())
        })
        .unwrap_err();
        assert!(error.contains("bad.json") && error.contains("dark.text"));
        let error = load_options(
            ["--style", "absent.json"].into_iter().map(Into::into),
            |_| Err(std::io::ErrorKind::NotFound.into()),
        )
        .unwrap_err();
        assert!(error.contains("absent.json"));
    }

    /// Scene controls stay in range.
    #[test]
    fn scene_controls_stay_in_range() {
        let settings = panel::Settings::new(Design::default());
        for spec in &panel::config().knobs {
            let v = settings[spec.key];
            let spec = spec.range();
            assert!((spec.min..=spec.max).contains(&v));
            assert!((spec.quantize(v) - v).abs() < 0.001);
            assert_eq!(spec.quantize(spec.min - 10.), spec.min);
            assert_eq!(spec.quantize(spec.max + 10.), spec.max);
        }
    }
}
