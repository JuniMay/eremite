//! Bounded history of engine and per-model messages for GET /v1/log.
//! Messages are also written to stderr as they arrive.

use serde_json::{Value, json};
use std::collections::VecDeque;
use std::ffi::{CStr, c_char};
use std::io::Write;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum backlog retained for a disconnected desktop client.
const KEPT_LINES: usize = 2000;
/// Both callbacks feed the same monotonically numbered stream.
static KEPT: Mutex<Kept> = Mutex::new(Kept {
    lines: VecDeque::new(),
    logged: 0,
});
/// A line of the log.
#[derive(Clone, Debug, PartialEq)]
pub struct LogLine {
    /// The time of day when it was logged, such as 19:19:22.784.
    pub time: String,
    /// The index of the model that it is about. None for a line about no
    /// model.
    pub model: Option<usize>,
    /// The line's text.
    pub text: String,
}

/// Sequence position and the entries still available to readers.
struct Kept {
    /// Oldest entry first.
    lines: VecDeque<LogLine>,
    /// Total entries since startup, including evicted lines.
    logged: u64,
}
/// Locks the kept lines. It also takes them after a thread panicked with the
/// lock held.
fn lock_kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Keeps `line`. The oldest line goes when the log is full.
fn keep(line: LogLine) {
    let mut kept = lock_kept();
    // A closed stderr must not unwind through the engine's log callback.
    let _ = writeln!(std::io::stderr().lock(), "{} {}", line.time, line.text);
    kept.logged += 1;
    if kept.lines.len() == KEPT_LINES {
        kept.lines.pop_front();
    }
    kept.lines.push_back(line);
}

/// The engine's log hook: it keeps each line of the engine's log.
pub const ENGINE_LOG_HOOK: extern "C" fn(*const c_char) = keep_engine_line;

/// Keeps a line of the engine's log. The line starts with its time of day.
/// The engine passes a NUL-terminated line that stays valid during the call.
extern "C" fn keep_engine_line(line: *const c_char) {
    // Safety: the engine passes a NUL-terminated line, valid during the call.
    let line = unsafe { CStr::from_ptr(line) }.to_string_lossy();
    let (time, text) = line.split_once(' ').unwrap_or(("", &line));
    keep(LogLine {
        time: time.to_string(),
        model: None,
        text: text.to_string(),
    });
}

/// Keeps `line`, a line about the model at `model_index`: the worker's hook
/// for model lines.
pub fn keep_model_line(model_index: usize, line: &str) {
    keep(LogLine {
        time: format_time_of_day(SystemTime::now()),
        model: Some(model_index),
        text: line.to_string(),
    });
}

/// Returns the kept lines that came after the first `seen` lines logged since
/// the start, the oldest first, and how many lines were logged since the
/// start.
pub fn copy_lines_after(seen: u64) -> (Vec<LogLine>, u64) {
    let kept = lock_kept();
    (
        select_lines_after(&kept.lines, kept.logged, seen),
        kept.logged,
    )
}

/// Returns the lines of `lines`, the newest of the `logged` lines since the
/// start, that came after the first `seen` of those. A reader that saw more
/// lines than were logged read an earlier run of the server: it gets every
/// kept line.
fn select_lines_after(lines: &VecDeque<LogLine>, logged: u64, seen: u64) -> Vec<LogLine> {
    let seen = if seen > logged { 0 } else { seen };
    let first = logged - lines.len() as u64;
    let skipped = seen.saturating_sub(first) as usize;
    lines.iter().skip(skipped).cloned().collect()
}

/// Returns the answer of GET /v1/log: `lines`, each with its time of day, the
/// id from `ids` of the model that it is about or null, and its text; how
/// many lines were `logged` since the start; and how many the log keeps.
pub fn build_log_json(lines: &[LogLine], logged: u64, ids: &[&str]) -> Value {
    let lines: Vec<Value> = lines
        .iter()
        .map(|line| {
            json!({
                "time": line.time,
                "model": line.model.and_then(|index| ids.get(index)),
                "text": line.text,
            })
        })
        .collect();
    json!({"object": "server.log", "logged": logged, "kept": KEPT_LINES, "lines": lines})
}

/// Formats the local time of day at `now` as the engine's log does, such as
/// 19:19:22.784.
fn format_time_of_day(now: SystemTime) -> String {
    let since = now.duration_since(UNIX_EPOCH).unwrap_or_default();
    let seconds = since.as_secs() as libc::time_t;
    // Safety: localtime_r fills the zeroed struct, and keeps no pointer to it.
    let mut local: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&seconds, &mut local) };
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        local.tm_hour,
        local.tm_min,
        local.tm_sec,
        since.subsec_millis()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    /// `count` lines: request lines of the two models in turn, and every
    /// fifth one about no model.
    fn lines(count: usize) -> Vec<LogLine> {
        (0..count)
            .map(|i| LogLine {
                time: format!("19:19:{:02}.000", i % 60),
                model: (i % 5 != 4).then_some(i % 2),
                text: format!("line {i}"),
            })
            .collect()
    }

    /// Incremental reads skip expired lines and recover after a restart.
    #[test]
    fn a_reader_gets_the_lines_after_those_it_saw() {
        // the kept lines are the 8th to the 10th of 10 logged
        let kept: VecDeque<LogLine> = lines(3).into();
        let texts = |seen| -> Vec<String> {
            select_lines_after(&kept, 10, seen)
                .into_iter()
                .map(|line| line.text)
                .collect()
        };
        assert_eq!(texts(0), ["line 0", "line 1", "line 2"]);
        assert_eq!(texts(8), ["line 1", "line 2"]);
        assert!(texts(10).is_empty());
        // a reader of an earlier run saw more than this run logged
        assert_eq!(texts(500).len(), 3);
        let answer = build_log_json(&lines(2), 10, &["deepseek-v4.1-flash"]);
        assert_eq!(answer["logged"], 10);
        assert_eq!(answer["kept"], KEPT_LINES);
        assert_eq!(answer["lines"][1]["text"], "line 1");
        let models: Vec<&Value> = (0..2).map(|i| &answer["lines"][i]["model"]).collect();
        assert!(models.contains(&&Value::Null));
        assert!(models.contains(&&json!("deepseek-v4.1-flash")));
    }

    /// Preserve the timestamps and model association on both logging paths.
    #[test]
    fn the_hooks_keep_the_lines_with_their_time_and_model() {
        let line = CString::new("19:19:22.784 http 4: arrived from 127.0.0.1").unwrap();
        ENGINE_LOG_HOOK(line.as_ptr());
        keep_model_line(1, "req 6: queued for qwen3.8-27b");
        let (kept, _) = copy_lines_after(0);
        assert!(kept.contains(&LogLine {
            time: "19:19:22.784".into(),
            model: None,
            text: "http 4: arrived from 127.0.0.1".into(),
        }));
        let model_line = kept
            .iter()
            .find(|line| line.text == "req 6: queued for qwen3.8-27b")
            .expect("the model's line");
        assert_eq!(model_line.model, Some(1));
        assert_eq!(model_line.time.len(), "19:19:22.784".len());

        // the seconds and the milliseconds do not depend on the time zone
        let at = UNIX_EPOCH + std::time::Duration::from_millis(3_723_456);
        assert!(format_time_of_day(at).ends_with(":03.456"));
    }
}
