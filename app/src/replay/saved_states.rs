//! One saved-state scenario shared by the native and headless GPUI tests.
use super::*;
use std::cell::{Cell, RefCell};

/// Every hit area is measured during painting, including the animated model strip.
type Targets = HashMap<Id, (SharedString, Bounds<gpui::Pixels>)>;
thread_local! {
    /// Only enabled while measuring the private test window.
    static PAINTED: RefCell<Option<Targets>> = const { RefCell::new(None) };
    /// A missing frame, failed opening or early close must not count as success.
    static COMPLETE: Cell<bool> = const { Cell::new(false) };
}

/// Restrict the one index replacement to a disposable home created by the launcher.
pub(crate) fn isolated(args: &[String]) -> bool {
    let Ok(home) = std::env::current_dir() else {
        return false;
    };
    let Some(root) = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent() else {
        return false;
    };
    let Ok(base) = root.join("build/wired-states").canonicalize() else {
        return false;
    };
    let direct = |name: &str| home.join(name).symlink_metadata().is_ok_and(|m| m.is_dir());
    let [_, config, settings, models, folder, log, file, mode] = args else {
        return false;
    };
    home.parent() == Some(base.as_path())
        && home
            .file_name()
            .is_some_and(|s| s.to_string_lossy().starts_with("picker-"))
        && std::env::var_os("HOME").as_deref() == Some(home.as_os_str())
        && direct("states")
        && direct("replacement")
        && config == "--config"
        && std::path::Path::new(settings) == home.join("server.json")
        && models == "--models"
        && std::path::Path::new(folder) == home.join("models")
        && log == "--log"
        && std::path::Path::new(file) == home.join("server.log")
        && mode == "--saved-states-check"
        && eremite_app::connection::read_server_settings(std::path::Path::new(settings)).is_err()
}

/// Record only while a saved-state test needs the painted targets.
pub(super) fn recording() -> bool {
    PAINTED.with_borrow(Option::is_some)
}

/// The same hit area and label drive both native and headless clicks.
pub(crate) fn observe(key: Id, label: SharedString) -> Option<impl IntoElement> {
    recording().then(|| {
        gpui::canvas(
            |_, _, _| (),
            move |bounds, _, _, _| record(key, label, bounds),
        )
        .absolute()
        .inset_0()
    })
}

/// Find the center of a control in a freshly painted test frame.
#[cfg(test)]
pub(crate) fn center(
    cx: &mut gpui::VisualTestContext,
    key: Id,
    label: &str,
) -> gpui::Point<gpui::Pixels> {
    PAINTED.with_borrow_mut(|v| *v = Some(Targets::new()));
    mock_positions(cx);
    let frame = PAINTED.with_borrow_mut(Option::take).unwrap();
    target(&frame, key, label).unwrap().center()
}

/// Associate the visible label with the exact hit area drawn by the window.
pub(super) fn record(id: Id, label: SharedString, bounds: Bounds<gpui::Pixels>) {
    PAINTED.with_borrow_mut(|frame| {
        if let Some(targets) = frame {
            targets.insert(id, (label, bounds));
        }
    });
}

/// Whether the last assertion was reached.
pub(crate) fn completed() -> bool {
    COMPLETE.get()
}

/// Each instruction dispatches an event or inspects the stable frame it produced.
#[derive(Clone, Copy)]
pub(crate) enum Step {
    /// Press a control at the center of its actual painted rectangle.
    Click(Id, &'static str),
    /// Select from the open model list using its normal keyboard controls.
    Pick(&'static str, &'static str),
    /// Check the highlighted choice and close without changing it.
    Dismiss(&'static str),
    /// Expected tab, picker and either rendered text or an error.
    Read(
        &'static str,
        Option<&'static str>,
        Result<&'static str, &'static str>,
    ),
    /// Replace the test index and press its visible refresh button.
    Refresh,
}

use Step::{Click, Dismiss, Pick, Read, Refresh};
/// Legacy index with no model identity.
const LEGACY: &str = "Unidentified 1";
/// Named index with a mismatched vocabulary.
const MISMATCH: &str = "Beta (mismatch)";
/// Named index with a verified vocabulary.
const NAMED: &str = "Alpha (fixture)";
/// Prompt before choosing a local tokenizer.
const CHOOSE: &str = "Choose tokenizer…";
/// Reply shared by all three initial indexes.
const ORIGINAL: &str = "Saved text is visible.";
/// Reply available only after refreshing the legacy index.
const CHANGED: &str = "Saved text is updated.";
/// The raw view keeps both the original role tag and the media marker.
const RAW: &str = "<｜User｜>Legacy text.[Media]";
/// Bound each transition and disk read within the overall launcher timeout.
const STEP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// One cold launch covers both error paths, recovery, switching and disk refresh.
pub(crate) const STEPS: &[Step] = &[
    Click(("offline", 3), "Saved states"),
    Click(("session", 0), "Saved state 2"),
    Read(LEGACY, Some(CHOOSE), Err("Choose an installed tokenizer")),
    Click(("read-with", 0), CHOOSE),
    Pick("Beta", "down"),
    Read(LEGACY, Some("Beta"), Err("text token is missing")),
    Click(("read-with", 0), "Beta"),
    Dismiss("Beta"),
    Click(("read-with", 0), "Beta"),
    Pick("Alpha", "up"),
    Read(LEGACY, Some("Alpha"), Ok(ORIGINAL)),
    Read(LEGACY, Some("Alpha"), Ok("Legacy text.[Media]")),
    Click(("raw", 1), "Raw"),
    Read(LEGACY, Some("Alpha"), Ok(RAW)),
    Click(("raw", 0), "Formatted"),
    Read(LEGACY, Some("Alpha"), Ok(ORIGINAL)),
    Click(("model-tab", 1), MISMATCH),
    Click(("session", 0), "Saved state 4"),
    Read(MISMATCH, Some(CHOOSE), Err("Token mapping differs")),
    Click(("read-with", 1), CHOOSE),
    Pick("Alpha", "up"),
    Read(MISMATCH, Some("Alpha"), Ok(ORIGINAL)),
    Click(("model-tab", 2), NAMED),
    Click(("session", 0), "Saved state 3"),
    Read(NAMED, None, Ok("Named text.")),
    Click(("model-tab", 0), LEGACY),
    Click(("session", 0), "Saved state 2"),
    Read(LEGACY, Some("Alpha"), Ok(ORIGINAL)),
    Refresh,
    Read(LEGACY, Some("Alpha"), Ok(CHANGED)),
];

/// Replace only the synthetic index before clicking Refresh.
pub(crate) fn replace_index(home: &std::path::Path) -> std::io::Result<()> {
    std::fs::rename(
        home.join("replacement/2.state"),
        home.join("states/2.state"),
    )
}

impl Step {
    /// A completed disk read can precede the first frame containing the new text.
    fn ready(self, s: &Desktop, frame: &Targets) -> bool {
        if !s.saved_available() || s.saved.busy || s.motion.moving() || frame.is_empty() {
            return false;
        }
        if s.canvas.reader_open && !(s.text_ready() || s.session_data.failed()) {
            return false;
        }
        match self {
            Read(_, _, Ok(_)) => s.text_ready() && frame.contains_key(&("transcript", 0)),
            Read(_, _, Err(_)) => s.canvas.reader_open && s.session_data.failed(),
            Click(id, _) => frame.contains_key(&id),
            Pick(..) | Dismiss(_) => s.tabs.open,
            Refresh => frame.contains_key(&("saved-refresh", 0)),
        }
    }
}

/// Keep just two cropped images of the synthetic data in memory.
#[derive(Default)]
struct Replay {
    /// Next action after the visible controls settle.
    step: usize,
    /// First frame waiting for this step, for bounded failure diagnostics.
    waiting: Option<Instant>,
    /// Button pixels before the first explicit selection.
    initial: Option<image::RgbaImage>,
    /// Formatted document pixels before replacing the index.
    original: Option<image::RgbaImage>,
}

/// Reject absent controls and stale labels before dispatching events.
fn target(frame: &Targets, id: Id, expected: &str) -> Result<Bounds<gpui::Pixels>, String> {
    let (label, rect) = frame
        .get(&id)
        .ok_or_else(|| format!("{id:?} did not paint"))?;
    if label.as_ref() != expected {
        return Err(format!("{id:?} expected {expected:?}, got {label:?}"));
    }
    Ok(*rect)
}

/// Read GPUI's own rendered frame. No screen capture or image files.
fn pixels(w: &Window, rect: Bounds<gpui::Pixels>) -> Result<image::RgbaImage, String> {
    let image = w.render_to_image().map_err(|e| e.to_string())?;
    let scale = |p: gpui::Pixels| (p.as_f32() * w.scale_factor()).round() as u32;
    let (x, y) = (scale(rect.left()), scale(rect.top()));
    let (right, bottom) = (scale(rect.right()), scale(rect.bottom()));
    if right <= x || bottom <= y || right > image.width() || bottom > image.height() {
        return Err(format!("Control outside the native frame: {rect:?}"));
    }
    let crop = image::imageops::crop_imm(&image, x, y, right - x, bottom - y).to_image();
    if crop.pixels().all(|p| p == crop.get_pixel(0, 0)) {
        return Err("The captured control or document is blank".into());
    }
    Ok(crop)
}

/// Both a missing reference and an unchanged region fail a visual transition.
fn changed(
    before: Option<&image::RgbaImage>,
    after: &image::RgbaImage,
    label: &str,
) -> Result<(), String> {
    if before.is_none_or(|image| image == after) {
        return Err(format!("The painted {label} did not change"));
    }
    Ok(())
}

impl Replay {
    /// Check the rendered document as well as its unwrapped text.
    fn check_document(
        &mut self,
        s: &Desktop,
        frame: &Targets,
        w: &Window,
        tab: &str,
        expected: &str,
    ) -> Result<(), String> {
        let text = s.reader.copy(s.raw, true).ok_or("No decoded text")?;
        if s.raw != (expected == RAW)
            || !text.contains(expected)
            || (tab == LEGACY && text.matches("[Media]").count() != 1)
        {
            return Err("Unexpected decoded text or media count".into());
        }
        let image = pixels(w, target(frame, ("transcript", 0), "")?)?;
        match (tab, expected) {
            (LEGACY, ORIGINAL) => self.original = Some(image),
            (LEGACY, CHANGED) => changed(self.original.as_ref(), &image, "reply after refresh")?,
            _ => {}
        }
        Ok(())
    }

    /// Observe data and pixels without assigning selections or transcript content.
    fn advance(
        &mut self,
        view: &Entity<Desktop>,
        frame: &Targets,
        w: &mut Window,
        cx: &mut App,
    ) -> Result<(), String> {
        let s = view.read(cx);
        let press = |key, label, w: &mut Window, cx: &mut App| {
            let center = target(frame, key, label)?.center();
            click(center.x.as_f32(), center.y.as_f32(), w, cx);
            Ok::<_, String>(())
        };
        match STEPS[self.step] {
            Click(key, label) => press(key, label, w, cx)?,
            Pick(name, direction) => {
                if !s.saved.choosing
                    || s.result_count() != 2
                    || !s.library.installed().any(|(_, m)| m.name == name)
                {
                    return Err("Expected both installed tokenizers".into());
                }
                key_down(direction, w, cx);
                key_down("enter", w, cx);
            }
            Dismiss(label) => {
                target(frame, ("read-with", s.model), label)?;
                escape(w, cx);
            }
            Read(tab, button, reply) => {
                target(frame, ("model-tab", s.model), tab)?;
                let control = ("read-with", s.model);
                match button {
                    Some(label) => {
                        let rect = target(frame, control, label)?;
                        if tab == LEGACY && label == CHOOSE {
                            self.initial = Some(pixels(w, rect)?);
                        } else if tab == LEGACY && label == "Beta" {
                            changed(self.initial.as_ref(), &pixels(w, rect)?, "tokenizer button")?;
                        }
                    }
                    None if frame.contains_key(&control) => {
                        return Err("Named state requested a tokenizer".into());
                    }
                    None => {}
                }
                match reply {
                    Ok(expected) => self.check_document(s, frame, w, tab, expected)?,
                    Err(_) if frame.contains_key(&("transcript", 0)) => {
                        return Err("The decoder error left stale text visible".into());
                    }
                    Err(_) => {}
                }
                let mode = match (reply, s.raw) {
                    (Err(_), _) => "decoder unavailable",
                    (Ok(CHANGED), _) => "changed text after refresh",
                    (_, true) => "raw text",
                    _ => "formatted text",
                };
                println!("{tab} / {} / {mode}", button.unwrap_or("automatic"));
            }
            Refresh => {
                replace_index(std::path::Path::new(".")).map_err(|e| e.to_string())?;
                press(("saved-refresh", 0), "Refresh", w, cx)?;
            }
        }
        self.step += 1;
        Ok(())
    }

    /// Wait for real inventory, motion, and background reads. The launcher caps runtime.
    fn tick(mut self, view: Entity<Desktop>, w: &mut Window, cx: &mut App) {
        let frame = PAINTED.with_borrow_mut(|v| v.replace(Targets::new()).unwrap());
        let s = view.read(cx);
        let since = self.waiting.get_or_insert_with(Instant::now);
        if since.elapsed() > STEP_TIMEOUT {
            eprintln!(
                "Saved states stalled at step {} on page {} (service {}, motion {}, scan {}, text ready {})",
                self.step,
                s.page,
                s.live.as_ref().map_or("-", |l| l.label()),
                s.motion.moving(),
                s.saved.busy,
                s.text_ready()
            );
            w.remove_window();
            return;
        }
        if s.running {
            eprintln!("Unexpected running server in the private fixture");
            w.remove_window();
            return;
        }
        if STEPS[self.step].ready(s, &frame) {
            self.waiting = None;
            if let Err(reason) = self.advance(&view, &frame, w, cx) {
                eprintln!("Saved states step {} failed: {reason}", self.step);
                w.remove_window();
                return;
            }
            if self.step == STEPS.len() {
                COMPLETE.set(true);
                println!("Native Saved states replay passed");
                w.remove_window();
                return;
            }
        }
        w.refresh();
        w.on_next_frame(move |w, cx| self.tick(view, w, cx));
    }
}

/// Observe only the window opened for this replay.
pub(crate) fn start(view: Entity<Desktop>, w: &mut Window) {
    eprintln!("Starting saved states replay");
    PAINTED.with_borrow_mut(|v| *v = Some(Targets::new()));
    w.on_next_frame(move |w, cx| Replay::default().tick(view, w, cx));
}
